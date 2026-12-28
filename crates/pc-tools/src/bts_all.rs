//! Every bootstrap route in one process: the route x K x {eager, batched, graph} table and the MemPlan assert per
//! (route, K).
//!
//!   pc-bench bts --all [--k 1,2,4,8] [--reps 10] [--routes dense,stcf,512,256,1] [--pair-members cf:amp,... --k 2]
//!
//! `plain<d>` (not in the default list): the prefill's shipped-order dense refreshes on their own `DenseRoute`
//! at raise drop d (complex payload; five CtS stages at drops >= 1), then the K inputs once more
//! with a correction factor each (`run_members`) against their single refreshes. `PC_BENCH_HALF=1` with route stcf, K > 1: the
//! refresh from the split on K singles one by one and as one batch in place (`run_view`: `PC_CCMM_BATCH`).
//!
//! `stcf<d>` (not in the default list): `stcf` at raise drop d, CF 9, every such drop a variant of the one route;
//! PC_BENCH_CTS_ALT=5: the plans' five CtS stages at drops >= 1; PC_EM_LOW (`EmLow::parse`): the second EvalMod series
//! of the cut variants. `--grid` reports slot-domain sine error only on StC-first routes; PC_BENCH_GRID_TOO=1: the grid,
//! then the timing.
//!
//! One setup per K; every route's tables and `BtsWork` are carved between aligned arena offsets and must equal the
//! MemPlan prediction. Per route and K, on K fresh inputs: `ref` (each alone), `eager` (one K-batch `Ct`), `batched`
//! (`BtsBatch`), `graph` (`BtsGraphs`); device ms median of `reps` after 2 warm-ups; every output must equal its input's
//! reference words. Keys fresh, generated on the device. `--pair-members` (route stcf or stcf<d>, K = 2): every ordered pair of
//! the members as one complex refresh (`run_pair`, `StcFirstSetup::pair_cf_max` = their largest CF) against each
//! member's single real refresh on the same input, over `--seeds` seeds: max-error and rms bits.
use pc_core::encode::{Complex, Encoder, Payload};
use pc_core::keys::SecretKey;
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Arena, Compute, Device, Event};
use pc_gpu::bts::batch::{run_batch, BtsBatch};
use pc_gpu::bts::cts::LtGeom;
use pc_gpu::bts::finish::Pow2;
use pc_gpu::bts::raise::EncapsKeys;
use pc_gpu::bts::sparse::{chain_deg, SparseBRoute, SpruRoute};
use pc_gpu::bts::sparse_b::{SparseBCfg, SparseBPrecomp};
use pc_gpu::bts::spru::{Spru, SpruCfg, SpruKey};
use pc_gpu::bts::stc_first::{StcFirstPlan, StcFirstSetup};
use pc_gpu::bts::{BtsCx, BtsKeyRing, BtsRoute, BtsSetup, BtsWork, BtsWorkShape};
use pc_gpu::decrypt::{Decryptor, Which};
use pc_gpu::encrypt::Encryptor;
use pc_gpu::graph::{BtsGraphs, CaptureLock, Served};
use pc_gpu::keygen::{test_prng, KeyGen};
use pc_gpu::keys::{DevSecret, ExtraKeySpec, KeySet, KeySetSpec, KskLayout, KskShape, RotSpec};
use pc_gpu::ks::{KsPlans, KsWork, KskSource};
use pc_gpu::ops::{Ops, OpsCfg};
use pc_gpu::poly::CtBuf;
use pc_gpu::{Context, Ct, Executor, MemCfg, MemPlan, PoolClass};
use pc_shadow::{BtsConfig, CtMeta, Quirks, Route, Shadow, ShadowConfig};
use std::collections::BTreeSet;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Reference K = 1 ms of the FIDESlib stack (perseus night: shipped dense = StC-first + real 28.8, SparseB 512 18.6, classic s1 16.1).
fn old_ms(name: &str) -> Option<f64> {
    match name {
        "dense" | "stcf" => Some(28.8),
        "512" => Some(18.6),
        "1" => Some(16.1),
        _ => None,
    }
}

struct Opts {
    ks: Vec<usize>,
    reps: usize,
    routes: Vec<String>,
    memdiag: bool,
    /// key storage (`--keys dense|packed`): sessions run packed keys (no resident `a`: every key switch and every
    /// CtS baby regenerates it); default dense
    packed: bool,
    /// `--grid cfs:amps`: decrypted bits of one refresh per route x CF x amplitude (no timing), over `--seeds` inputs;
    /// an amplitude `r<f>` (kept as -f) is f x 2^CF
    grid: Option<(Vec<u32>, Vec<f64>)>,
    seeds: usize,
    /// `--pair-members`: (CF, amplitude) of refresh-pair members (route stcf)
    pair_members: Vec<(u32, f64)>,
}

fn parse(a: &[String]) -> Res<Opts> {
    let mut o = Opts { ks: vec![1, 2, 4, 8], reps: 10, routes: ["dense", "stcf", "512", "256", "1"].iter().map(|s| s.to_string()).collect(), memdiag: false, packed: false, grid: None, seeds: 1, pair_members: vec![] };
    let mut i = 0;
    while i < a.len() {
        let v = a.get(i + 1).cloned().unwrap_or_default();
        match a[i].as_str() {
            "--memdiag" => {
                o.memdiag = true;
                i += 1;
                continue;
            }
            "--all" | "bts" => {
                i += 1;
                continue;
            }
            "--k" => o.ks = v.split(',').map(|x| x.parse()).collect::<std::result::Result<_, _>>()?,
            "--reps" => o.reps = v.parse()?,
            "--routes" => o.routes = v.split(',').map(|s| s.to_string()).collect(),
            "--seeds" => o.seeds = v.parse()?,
            "--pair-members" => {
                o.pair_members = v
                    .split(',')
                    .map(|m| -> Res<(u32, f64)> {
                        let (c, a) = m.split_once(':').ok_or("--pair-members cf:amp,...")?;
                        Ok((c.parse()?, a.parse()?))
                    })
                    .collect::<Res<_>>()?
            }
            "--grid" => {
                let (c, a) = v.split_once(':').ok_or("--grid cfs:amps")?;
                let cfs = c.split(',').map(|x| x.parse()).collect::<std::result::Result<_, _>>()?;
                let amps = a.split(',').map(|x| x.strip_prefix('r').map_or_else(|| x.parse(), |r| r.parse().map(|v: f64| -v))).collect::<std::result::Result<_, _>>()?;
                o.grid = Some((cfs, amps));
            }
            "--keys" => {
                o.packed = match v.as_str() {
                    "packed" => true,
                    "dense" => false,
                    _ => return Err(format!("--keys {v}: dense | packed").into()),
                }
            }
            f => return Err(format!("unknown flag {f}").into()),
        }
        i += 2;
    }
    Ok(o)
}

pub fn cmd(args: &[String]) -> ExitCode {
    match parse(args).and_then(|o| run(&o)) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("[bts-all] error: {e}");
            ExitCode::from(2)
        }
    }
}

fn rot_steps(geoms: &[LtGeom], n: usize) -> BTreeSet<i64> {
    let mut steps = BTreeSet::new();
    for g in geoms {
        for i in 1..g.b {
            steps.insert(((i * g.stride) % (n / 2)) as i64);
        }
        if g.g > 1 {
            steps.insert(((g.b * g.stride) % (n / 2)) as i64);
        }
        steps.insert(g.offset.rem_euclid((n / 2) as i64));
    }
    steps.remove(&0);
    steps
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn rand_vals(seed: u64, n: usize, period: usize) -> Vec<Complex> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let base: Vec<f64> = (0..period)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect();
    (0..n).map(|j| Complex::new(base[j % period], 0.0)).collect()
}

/// One route of the table.
struct RouteCase {
    route: Route,
    /// Entry level (primes dropped) of the fresh inputs, and their slot count / data period.
    level: u32,
    slots: u32,
    period: usize,
}

/// A bench knob from the environment (`default` when unset).
fn env_u32(knob: &str, default: u32) -> Res<u32> {
    match std::env::var(knob) {
        Ok(v) => Ok(v.parse().map_err(|_| format!("{knob}={v}: not a number"))?),
        Err(_) => Ok(default),
    }
}

/// `stcf<d>`: the raise drop d of an StC-first route name (`stcf` itself: None).
fn stcf_drop(name: &str) -> Option<u32> {
    name.strip_prefix("stcf").and_then(|d| d.parse().ok())
}

fn case(name: &str, n: usize, nq: usize, lean: bool, shape: pc_shadow::ChainShape) -> Res<RouteCase> {
    let n2 = (n / 2) as u32;
    // input levels: the dense ones two levels above the StC-first entry, SparseB at its deepest (the g0 inputs' top 5
    // on n32; the level above the single prime on a lean chain, at the same limbs on its alternating user region's
    // level grid)
    let (dense_lv, sparse_lv) = if shape.singles != 0 {
        let l = |top| shape.level_at(top).ok_or("no level at that top");
        (l(5)?, l(2)?)
    } else if lean {
        (44, 48)
    } else {
        (nq as u32 - 10, nq as u32 - 6)
    };
    Ok(match name {
        // shipped-order dense, real payload, CF 6 (the dense timing case), input at the reactive ceiling (44 on n32)
        "dense" => RouteCase { route: Route { cf: Some(6), real: true, ..Route::dense() }, level: dense_lv, slots: n2, period: n / 2 },
        // StC-first, real payload, CF 13 (the shipped dense route and timing case)
        "stcf" => RouteCase { route: Route { cf: Some(13), real: true, stc_first: true, ..Route::dense() }, level: dense_lv, slots: n2, period: n / 2 },
        s if stcf_drop(s).is_some() => RouteCase { route: Route { cf: Some(9), real: true, stc_first: true, raise_drop: stcf_drop(s).unwrap_or(0), ..Route::dense() }, level: dense_lv, slots: n2, period: n / 2 },
        // SparseB, raise drop 1 (PC_BENCH_DROP_SPARSE: another total drop), CF 6, input at top 5 (the g0 bootstrap
        // inputs' top)
        "512" | "256" => {
            let s: u32 = name.parse()?;
            let drop = env_u32("PC_BENCH_DROP_SPARSE", 1)?;
            RouteCase { route: Route { slots: s, raise_drop: drop, sparse_b: true, cf: Some(6), ..Route::dense() }, level: sparse_lv, slots: s, period: s as usize }
        }
        // SPRU h = 64, raise drop 0 (PC_BENCH_DROP_SPRU: another), CF 6, fresh level-26 input
        "1" => {
            let drop = env_u32("PC_BENCH_DROP_SPRU", 0)?;
            RouteCase { route: Route { slots: 1, spru_h: 64, raise_drop: drop, cf: Some(6), ..Route::dense() }, level: 26, slots: 1, period: 1 }
        }
        o if o.starts_with("plain") => RouteCase { route: Route { cf: Some(2), raise_drop: o[5..].parse()?, ..Route::dense() }, level: dense_lv, slots: n2, period: n / 2 },
        o => return Err(format!("unknown route {o}").into()),
    })
}

/// The chain: a preset (`PC_BENCH_CHAIN`, default n32), or a timing proxy of another shape: `PC_BENCH_LEVELS` (CKKS
/// levels incl. q0) and `PC_BENCH_DNUM` (the HE-standard check off: timing only, never keys anyone uses).
fn bench_spec() -> Res<ChainSpec> {
    let mut spec = ChainSpec::preset(&std::env::var("PC_BENCH_CHAIN").unwrap_or_else(|_| "n32".into()))?;
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u32>().ok());
    if let Some(l) = env("PC_BENCH_LEVELS") {
        spec.num_levels = l;
        spec.security = pc_core::params::Security::NotSet;
    }
    if let Some(d) = env("PC_BENCH_DNUM") {
        spec.dnum = d;
        spec.security = pc_core::params::Security::NotSet;
    }
    // PC_BENCH_LEAN_DNUM: a lean chain's own digit count (its P re-sized by p_margin; the HE-standard check kept)
    if let Some(d) = env("PC_BENCH_LEAN_DNUM") {
        if let Some(l) = spec.lean.as_mut() {
            l.dnum = d;
        }
    }
    Ok(spec)
}

/// One table row.
struct Row {
    route: String,
    k: usize,
    eager: f64,
    batched: f64,
    graph: f64,
    gs: f64,
    cap_ms: f64,
    bad: usize,
    words: usize,
}

fn run(o: &Opts) -> Res<bool> {
    let mut rows = Vec::new();
    let mut mem_rows: Vec<(String, usize, &'static str, usize, usize)> = Vec::new();
    for &kb in &o.ks {
        bench_k(o, kb, &mut rows, &mut mem_rows)?;
    }
    println!("\n[bts-all] MemPlan prediction vs carved (bytes), per (route, K):");
    println!("| route | K | section | predicted | carved | |");
    println!("|---|---|---|---|---|---|");
    let mut mem_bad = 0;
    for (r, k, sec, p, c) in &mem_rows {
        mem_bad += (p != c) as usize;
        println!("| {r} | {k} | {sec} | {p} | {c} | {} |", if p == c { "==" } else { "DIFFER" });
    }
    println!("\n[bts-all] route x K (device ms per ciphertext; median of {} after 2 warm-ups):", o.reps);
    println!("| route | K | eager | batched (gather) | graph replay | gather+scatter ms/call | capture+instantiate host ms | mismatches | old K=1 |");
    println!("|---|---|---|---|---|---|---|---|---|");
    let mut bad = 0;
    for r in &rows {
        bad += r.bad;
        println!(
            "| {} | {} | {:.2} | {:.2} | {:.2} | {:.3} | {:.1} | {} of {} | {} |",
            r.route,
            r.k,
            r.eager,
            r.batched,
            r.graph,
            r.gs,
            r.cap_ms,
            r.bad,
            r.words,
            old_ms(&r.route).map(|x| format!("{x}")).unwrap_or_else(|| "-".into())
        );
    }
    if pc_gpu::bts::evalmod::em_group() > 1 {
        println!("[bts-all] PC_EM_GROUP={}: {} EvalMod products ran in batches", pc_gpu::bts::evalmod::em_group(), pc_gpu::bts::evalmod::em_grouped());
    }
    if pc_gpu::bts::evalmod::em_rs_group() > 1 {
        println!("[bts-all] PC_EM_RS_GROUP={}: {} EvalMod rescales ran in batches", pc_gpu::bts::evalmod::em_rs_group(), pc_gpu::bts::evalmod::em_rs_grouped());
    }
    println!("[bts-all] verdict: mismatches {bad}, MemPlan differences {mem_bad}");
    for (k, secs, n) in pc_host::profile() {
        println!("[bts-all] host kernel {k}: {secs:.3} s over {n} launches");
    }
    Ok(bad == 0 && mem_bad == 0)
}

#[allow(clippy::too_many_lines)]
/// Bytes the level relinearization keys add to the dense + StC-first tables (every variant's EvalMod plans).
fn stcf_level_bytes(plan: &StcFirstPlan, setup: &BtsSetup, st: &pc_core::scale::ScaleTables, levels: &[pc_gpu::keys::LevelRelinSpec]) -> pc_gpu::Result<usize> {
    let mut b = 0;
    for v in &plan.dense.variants {
        let one = pc_gpu::bts::evalmod::EvalModPlan::<W>::level_table_bytes(&plan.dense.chain, st, v.em_in, plan.dense.em_of(v).0, plan.dense.em_of(v).1, setup.k_max, levels, setup.em_relin == KskSource::Cached)?;
        b += (1 + setup.real as usize) * one;
    }
    Ok(b)
}

/// Per-seed metrics for matched off/on runs. Hash only the input's live rows, never the unused arena tail.
fn grid_sample(cell: &str, seed: usize, cf: Option<u32>, input: &[Complex], output: &[Complex], meta: CtMeta, words: u64, imag: bool) {
    let component = |z: &Complex| if imag { z.im } else { z.re };
    // SparseB applies the sine in the coefficient domain. No slotwise reference there.
    let p = cf.map(|c| (c as f64).exp2() / std::f64::consts::TAU);
    let (mut peak, mut sq, mut bend_peak, mut bend_sq, mut bias) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (x, y) in input.iter().zip(output) {
        let (x, y) = (component(x), component(y));
        let e = y - x;
        let f = p.map_or(e, |p| y - p * (x / p).sin());
        peak = peak.max(e.abs());
        sq += e * e;
        bend_peak = bend_peak.max(f.abs());
        bend_sq += f * f;
        bias += f;
    }
    let n = input.len() as f64;
    let slot0 = component(&output[0]) - component(&input[0]);
    let imax = output.iter().map(|z| z.im.abs()).fold(0f64, f64::max);
    let bend = if p.is_some() { format!("{bend_peak:e} {:e}", (bend_sq / n).sqrt()) } else { "- -".into() };
    println!("[grid-sample] {cell} {seed} {words:016x} {} {} {} {peak:e} {:e} {bend} {:e} {slot0:e} {imax:e}",
        meta.level, meta.deg, meta.nf, (sq / n).sqrt(), bias / n);
}

fn bench_k(o: &Opts, kb: usize, out_rows: &mut Vec<Row>, mem_rows: &mut Vec<(String, usize, &'static str, usize, usize)>) -> Res<()> {
    let t0 = Instant::now();
    let chain = Chain::generate(&bench_spec()?)?;
    let n = chain.n;
    let nq = chain.q.len();
    let st_tab = pc_core::scale::ScaleTables::precompute(&chain)?;
    let want = |r: &str| o.routes.iter().any(|x| x == r);
    // dense + StC-first: one StcFirstRoute (its shipped order == DenseRoute word for word)
    // PC_EM_FUSE_RESCALE=1: the EvalMod relinearization-rescale fusion on every route (default off, as BtsSetup)
    let em_fuse = std::env::var("PC_EM_FUSE_RESCALE").is_ok_and(|v| v == "1");
    // PC_BENCH_MERGE=1: the raise's sparse -> dense switch folded into StC-first's CtS stage 0 and SparseB's first fold
    // round (`SparseRot` keys); PC_BENCH_STC_PS=1: the StC-first input stages over P' (`KskShape::stc_ps` keys)
    let merge = std::env::var("PC_BENCH_MERGE").is_ok_and(|v| v == "1");
    let stc_ps: usize = std::env::var("PC_BENCH_STC_PS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut setup = BtsSetup::n32_shipped();
    setup.k_max = kb;
    setup.real = true;
    setup.em_fuse_rescale = em_fuse;
    setup.merge_s2d = merge;
    setup.stc_ps = stc_ps;
    if let Err(e) = crate::bts_stc_first::em_table_env(&mut setup) {
        return Err(e.to_string().into());
    }
    let drops: BTreeSet<u32> = o.routes.iter().filter_map(|r| stcf_drop(r)).collect();
    if !drops.is_empty() {
        setup.raise_drops = drops.into_iter().chain((want("dense") || want("stcf")).then_some(0)).collect::<BTreeSet<u32>>().into_iter().collect();
    }
    setup.cts_alt_budget = env_u32("PC_BENCH_CTS_ALT", 0)?;
    if let Ok(v) = std::env::var("PC_EM_LOW") {
        if !v.is_empty() {
            setup.em_low = Some(pc_gpu::bts::EmLow::parse(&v).ok_or("PC_EM_LOW=<w14|frozen|deg:da>[@drops]")?);
        }
    }
    let mut sf = StcFirstSetup::n32_shipped();
    sf.cache_slots = if setup.raise_drops.len() > 1 { 8 * setup.raise_drops.len() } else { 4 };
    // --pair-members: pairs up to the members' largest CF (above the reference CF: the pair's last stage at CF + 1)
    sf.pair_cf_max = o.pair_members.iter().map(|m| m.0).max();
    // Sparse-only benchmarks need neither dense rotation keys nor any dense transform tables.
    let sparse_only = o.routes.iter().all(|r| matches!(r.as_str(), "1" | "256" | "512"));
    let plan = if sparse_only { None } else { Some(StcFirstPlan::new(&chain, &setup, &sf)?) };
    if let Some(plan) = &plan {
        for v in &plan.dense.variants {
            let (ps, da) = plan.dense.em_of(v);
            let even = pc_shadow::evalmod::even3::table(ps, da as i32);
            let da = if even.is_some() { 3 } else { da };
            let table = if let Some(c) = even { if c[15] != 0.0 { "E30" } else { "E28" } } else if v.low { "em_low" } else { "main" };
            println!("[bts-all] variant drop {}: raise top {}, {} CtS stages, EvalMod {} ({da} double angles) top {} -> {} deg {}, nf 2^{:.9}", v.drop, v.raise_top, v.cts.len(), table, v.em_in.top, v.em_out.top, v.em_out.nl, v.em_out.nf.log2());
        }
    }
    let plain = if o.routes.iter().any(|r| r.starts_with("plain")) {
        let mut ps = BtsSetup { merge_s2d: false, stc_ps: 0, cts_alt_budget: 5, ..setup.clone() };
        ps.raise_drops = o.routes.iter().filter_map(|r| r.strip_prefix("plain")).map(|d| d.parse()).collect::<std::result::Result<_, _>>()?;
        Some(pc_gpu::bts::dense::DensePlan::new(&chain, &ps)?)
    } else {
        None
    };
    let mut geoms: Vec<LtGeom> = Vec::new();
    for v in plain.iter().flat_map(|p| &p.variants) {
        geoms.extend(v.cts.iter().chain(&v.stc).chain(v.stc_real0.iter()).map(|h| h.geom));
    }
    if let Some(plan) = &plan {
        for v in &plan.dense.variants {
            geoms.extend(v.cts.iter().chain(&v.stc).map(|h| h.geom));
        }
        geoms.extend(plan.input.iter().map(|h| h.geom));
        geoms.extend(plan.sources.iter().flatten().map(|s| s.geom));
    }
    let mut steps = rot_steps(&geoms, n);
    let sbs: Vec<u32> = [512u32, 256].into_iter().filter(|s| want(&s.to_string())).collect();
    // PC_BENCH_DROP_SPARSE / PC_BENCH_DROP_SPRU: the routes' raise drops (default 1 / 0); PC_BENCH_SPARSE_B_K:
    // SparseB's EvalMod K (default 24; 16 = the dense route's series, the served Decode-8's)
    let sparse_drop = env_u32("PC_BENCH_DROP_SPARSE", 1)?;
    let sparse_k = env_u32("PC_BENCH_SPARSE_B_K", pc_core::bts_setup::SPARSE_B_K as u32)? as f64;
    let sb_cfgs: Vec<SparseBCfg> = sbs
        .iter()
        .map(|&s| {
            let mut c = SparseBCfg::n32(s, sparse_drop);
            c.k_max = kb;
            c.evalmod_k = sparse_k;
            c.em_fuse_rescale = em_fuse;
            c.merge_s2d = merge;
            crate::bts_sparse::sb_em_env(&mut c);
            c
        })
        .collect();
    for c in &sb_cfgs {
        steps.extend(pc_gpu::bts::sparse_b::rot_steps(n, c)?);
    }
    let mut scfg = SpruCfg::new(64);
    scfg.k_max = kb;
    scfg.drops = 1 << env_u32("PC_BENCH_DROP_SPRU", 0)?;
    if want("1") {
        steps.extend(scfg.rot_steps(n));
    }
    steps.remove(&0);
    let spec = KeySetSpec { relin: true, conj: true, rots: steps.iter().map(|&s| RotSpec { step: s, q_top: None }).collect(), encaps: true, lean: None };
    let mut extra = ExtraKeySpec::default();
    let full = KskShape::full(&chain);
    if merge {
        if let Some(plan) = &plan {
            extra.sparse_rots.extend(plan.dense.s0_steps().into_iter().map(|st| (st, full)));
        }
        for c in &sb_cfgs {
            extra.sparse_rots.extend(pc_gpu::bts::sparse_b::sparse_rot_steps(n, c)?.into_iter().map(|st| (st, full)));
        }
    }
    if let Some(plan) = &plan {
        extra.ps_kp = plan.input_kp();
        if stc_ps != 0 {
            extra.rots_ps.extend(plan.input_steps().into_iter().map(|st| (st, plan.entry_top)));
        }
    }

    let nextra = extra.keys(&chain)?.len();

    let dev = Device::open()?;
    let mcfg = MemCfg { k_max: 8.max(kb), pool: vec![PoolClass { k: 1, count: 1 }], events: 64, scratch_cts: 2 };
    let mut mp = MemPlan::build::<W, M>(&chain, mcfg)?;
    let lay = mp.lay;
    let mut shapes: Vec<KskShape> = spec.keys(&chain)?.into_iter().map(|(_, s)| s).collect();
    shapes.extend(extra.keys(&chain)?.into_iter().map(|(_, s)| s));
    shapes.push(KskShape::bottom(&chain)?);
    // PC_BENCH_LEVEL_KEYS=1: the session's level relinearization keys (PC_EM_LEVEL_KEYS; read by the fused EvalMod
    // relinearization-rescales, PC_EM_FUSE_RESCALE=1; 14: pc-client LEVEL_RELIN_CAP)
    let levels: Vec<pc_gpu::keys::LevelRelinSpec> = if std::env::var("PC_BENCH_LEVEL_KEYS").is_ok_and(|v| v == "1") {
        (16..=46).step_by(2).filter_map(|t| pc_gpu::keys::level_relin_spec(&chain, t, 14)).collect()
    } else {
        Vec::new()
    };
    shapes.extend(levels.iter().map(|l| l.shape));
    shapes.sort();
    shapes.dedup();
    let layout = if o.packed { KskLayout::packed_for::<W>(&chain)? } else { KskLayout::Dense };
    mp.reserve("keys", spec.bytes::<W>(&chain, layout)? + extra.bytes::<W>(&chain, layout)?);
    mp.reserve("keygen", KeyGen::<W>::bytes(&lay, &shapes));
    if !levels.is_empty() {
        mp.reserve("keys.level", KeySet::<W>::relin_levels_bytes(&levels, layout, n));
        mp.reserve("keygen.level", KeyGen::<W>::levels_bytes(&lay, levels.len()));
    }
    mp.reserve("secret", 2 * DevSecret::<W>::bytes(&lay));
    mp.reserve("encrypt", Encryptor::<W>::bytes(&lay, false));
    mp.reserve("decrypt", Decryptor::<W>::bytes(&lay, chain.level_unit, 1));
    mp.reserve("ks.plans", KsPlans::bytes::<W>(&chain, mp.cfg.k_max)?);
    mp.reserve("ks.regen_a", KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    let ocfg = OpsCfg::default();
    Ops::<W>::reserve(&mut mp, &ocfg);
    // the session's fused relinearization-rescale tables (pc-py session.rs), which SPRU's product uses
    mp.reserve("relin.rr", pc_gpu::relin::RelinRescaler::<W>::bytes(&chain, &lay, mp.cfg.k_max)?);
    // predictions: route tables and each route's own work shape
    let sf_mem = plan.as_ref().map(|p| p.mem::<W>()).transpose()?;
    let mut pred: Vec<(String, &'static str, usize)> = Vec::new();
    if let (Some(plan), Some((req, shape))) = (&plan, &sf_mem) {
        pred.push(("dense+stcf".into(), "tables", req.total() + stcf_level_bytes(plan, &setup, &st_tab, &levels)?));
        pred.push(("dense+stcf".into(), "bts.work", BtsWork::<W>::bytes(&lay, *shape)));
        if o.memdiag {
            mp.reserve("bench.memdiag", 2 * req.total());
        }
    }
    let mut sb_shapes = Vec::new();
    pred.push(("sparse".into(), "tails", SparseBPrecomp::<W>::tails_bytes(&chain, &st_tab, &lay, &sb_cfgs)?));
    for c in &sb_cfgs {
        let (b, ws) = SparseBPrecomp::<W>::bytes(&chain, &st_tab, &lay, c)?;
        pred.push((c.slots.to_string(), "tables", b + EncapsKeys::bytes() + Pow2::<W>::bytes(lay.rows()) + SparseBPrecomp::<W>::level_table_bytes(&chain, &st_tab, c, &levels)?));
        pred.push((c.slots.to_string(), "bts.work", BtsWork::<W>::bytes(&lay, ws)));
        sb_shapes.push(ws);
    }
    let spru_shape = BtsWorkShape { k_max: 1, g_max: 1, em_slots: 0, em_kk: 1, spare: 0 };
    if want("1") {
        pred.push(("1".into(), "tables", Spru::<W>::bytes(&lay, &scfg, &chain)? + Spru::<W>::bind_bytes(&scfg, n)));
        pred.push(("1".into(), "bts.work", BtsWork::<W>::bytes(&lay, spru_shape)));
    }
    let plain_mem = plain.as_ref().map(|p| p.mem::<W>()).transpose()?;
    if let Some((r, w)) = &plain_mem {
        pred.push(("plain".into(), "tables", r.total()));
        pred.push(("plain".into(), "bts.work", BtsWork::<W>::bytes(&lay, *w)));
    }
    pred.push(("all".into(), "bts.batch", BtsGraphs::<W>::bytes(&lay, kb)));
    for (_, sec, b) in &pred {
        mp.reserve(sec, *b);
    }
    // inputs: pristine (k = 1 each), separate working cts, one contiguous K-batch
    let ctb = Arena::bytes_for::<W>(CtBuf::<Compute, W>::words(&lay, 1));
    mp.reserve("bench.cts", (2 * kb + 1) * ctb);
    println!("[bts-all] K={kb}: {} rotation keys, {nextra} extra (merge {merge}, stc_ps {stc_ps}); MemPlan {}", steps.len(), mp.report());
    let arena = mp.allocate(&dev)?;
    let mut ex = Executor::<W>::new(&dev, &arena, &mp)?;
    ex.ks.carve_regen(&arena, &lay)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &mp)?;
    let kplans = KsPlans::new(&arena, &ex.compute, &ctx, mp.cfg.k_max)?;
    let mut ops = Ops::new(&arena, &dev, &ex.compute, &ctx, ocfg)?;
    // PC_BENCH_NO_RR=1: without them (SPRU's product relinearized and rescaled apart)
    if std::env::var("PC_BENCH_NO_RR").map_or(true, |v| v != "1") {
        ops.rr = Some(pc_gpu::relin::RelinRescaler::new(&arena, &ex.compute, &ctx, mp.cfg.k_max)?);
    }
    let mut keys = KeySet::<W>::carve(&arena, &chain, &spec, layout)?;
    keys.carve_extra(&arena, &chain, &extra)?;
    keys.carve_relin_levels(&arena, &levels)?;
    let mut prng = test_prng(0x6d);
    let sk = SecretKey::sample(&mut prng, n)?;
    let mut sec = DevSecret::<W>::carve(&arena, lay)?;
    sec.load(&ctx, &ex.compute, &sk)?;
    let mut spru_sec = DevSecret::<W>::carve(&arena, lay)?;
    let mut kg = KeyGen::<W>::new(&arena, &ex.compute, &chain, &shapes)?;
    // the extra keys from their own DRBG after the rest: the base keys, secret and inputs stay the baseline's
    let (xps, xsp) = (std::mem::take(&mut keys.rots_ps), std::mem::take(&mut keys.sparse_rots));
    let tk = kg.generate_set(&ctx, &mut ex, &sec, &mut keys, &mut prng)?;
    keys.rots_ps = xps;
    keys.sparse_rots = xsp;
    let mut prng_x = test_prng(0x6e);
    for k in keys.rots_ps.values_mut().chain(keys.sparse_rots.values_mut()) {
        kg.generate(&ctx, &mut ex, &sec, k, &mut prng_x)?;
    }
    if !levels.is_empty() {
        let mut prng_l = test_prng(0x6f);
        kg.add_levels(&arena, &ex.compute, &chain, &levels)?;
        for l in &levels {
            let k = &mut keys.relin_levels.get_mut(&l.top).ok_or("level key not carved")?.1;
            kg.generate_level(&ctx, &mut ex, &sec, k, l.top, &mut prng_l)?;
        }
    }
    ex.sync_compute()?;
    println!("[bts-all] keygen {} keys in {:.1} s (+{nextra} extra)", tk.keys, tk.total);
    let mut encr = Encryptor::<W>::new(&arena, &ex.compute, lay, false, &mut prng)?;
    let mut dec = Decryptor::<W>::new(&arena, &ex.compute, lay, chain.level_unit, 1)?;
    dec.load_secret(&ex.compute, &sec)?;
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let align = Arena::bytes_for::<u8>(1);
    let mark = |a: &Arena| a.used_bytes().div_ceil(align) * align;
    let mut carved: Vec<usize> = Vec::new();
    let stage = ex.ks.stage_ptrs();
    // carve in prediction order
    let mut dense = if let (Some(plan), Some((_, shape))) = (&plan, sf_mem) {
        let u = mark(&arena);
        let sfr = plan.build(&arena, &dev, &ex.compute, &ctx, &keys, stage)?;
        carved.push(mark(&arena) - u);
        if o.memdiag {
            // where the dense/StC-first prediction is off: every LT stage carved again on its own, measured vs predicted
            use pc_gpu::bts::cts::{LtPts, LtStage, PtSource};
            let hosts: Vec<_> = plan.dense.variants.iter().flat_map(|v| v.cts.iter().chain(&v.stc).chain(v.stc_real0.iter())).chain(plan.input.iter()).collect();
            for h in hosts {
                let u = mark(&arena);
                let pts = LtPts::new(&arena, &ex.compute, &ctx, h.top, PtSource::Coeffs(&h.coeffs))?;
                let _st = LtStage::new(&arena, &ex.compute, &ctx, h.geom, h.top, h.end, h.nf, pts, &keys, stage, kb)?;
                let c = mark(&arena) - u;
                let p = LtPts::<W>::coeffs_bytes(h.coeffs.len(), h.top + 1 + lay.kp, h.width, n) + LtStage::<W>::plan_bytes(&lay, &chain.primes(), &h.geom, h.top, h.end, kb)?;
                println!("[bts-all]   LT top {} width {} geom {:?}: carved {c} predicted {p} {}", h.top, h.width, h.geom, if c == p { "" } else { "<-" });
            }
            for (v, h) in sfr.variants.iter().zip(&plan.dense.variants) {
                let em_p = pc_gpu::bts::evalmod::EvalModPlan::<W>::table_bytes(&st_tab, &lay, h.em_in, plan.dense.em_of(h).0, plan.dense.em_of(h).1, kb)?;
                println!("[bts-all]   drop {}: EvalMod carved {} / real {:?} vs predicted {em_p}", h.drop, v.em.bytes(), v.em_real.as_ref().map(|e| e.bytes()));
            }
        }
        let u = mark(&arena);
        let work = BtsWork::<W>::new(&arena, lay, shape)?;
        carved.push(mark(&arena) - u);
        Some((sfr, work))
    } else {
        None
    };
    let mut sb_routes = Vec::new();
    let mut sb_works = Vec::new();
    let u = mark(&arena);
    let sb_tails = SparseBPrecomp::<W>::tails(&arena, &ex.compute, &ctx, &keys, &sb_cfgs)?;
    carved.push(mark(&arena) - u);
    for (c, ws) in sb_cfgs.iter().zip(&sb_shapes) {
        let u = mark(&arena);
        let pre = SparseBPrecomp::new(&arena, &ex.compute, &ctx, c.clone(), &keys, &sb_tails, stage)?;
        let encaps = EncapsKeys::new(&arena, &ex.compute, n, keys.dense_to_sparse()?, keys.sparse_to_dense()?, stage)?;
        let pow2 = Pow2::new(&arena, &ex.compute, &ctx)?;
        carved.push(mark(&arena) - u);
        sb_routes.push(SparseBRoute { slots: c.slots, ring_n: n, variants: vec![pre], encaps, pow2, cf_default: 6, cf_window: (2, 20), deg: chain_deg(&ctx)?, ks_source: if o.packed { KskSource::Regen } else { KskSource::Cached } });
        let u = mark(&arena);
        sb_works.push(BtsWork::<W>::new(&arena, lay, *ws)?);
        carved.push(mark(&arena) - u);
    }
    let mut spru_route = None;
    let mut spru_work = None;
    if want("1") {
        let u = mark(&arena);
        let skey = SpruKey::sample(&mut prng, n, &scfg)?;
        let mut sp = Spru::<W>::new(&arena, &ctx, &mut ex, &mut kg, &mut encr, &sec, &mut spru_sec, &sk, &skey, scfg, &sh, &mut prng)?;
        sp.bind(&arena, &ex.compute, &keys, ex.ks.stage_ptrs())?;
        let c = mark(&arena) - u;
        carved.push(c);
        spru_route = Some(SpruRoute { spru: std::cell::RefCell::new(sp), ring_n: n, cf_default: 6, deg: chain_deg(&ctx)?, carved: c });
        let u = mark(&arena);
        spru_work = Some(BtsWork::<W>::new(&arena, lay, spru_shape)?);
        carved.push(mark(&arena) - u);
    }
    let mut plain_route = None;
    if let (Some(p), Some((_, w))) = (&plain, &plain_mem) {
        let u = mark(&arena);
        let r = p.build(&arena, &ex.compute, &ctx, &keys, stage)?;
        carved.push(mark(&arena) - u);
        let u = mark(&arena);
        plain_route = Some((r, BtsWork::<W>::new(&arena, lay, *w)?));
        carved.push(mark(&arena) - u);
    }
    let u = mark(&arena);
    let mut graphs = BtsGraphs::<W>::new(&arena, lay, kb, 64)?;
    carved.push(mark(&arena) - u);
    for ((r, s, p), c) in pred.iter().zip(&carved) {
        mem_rows.push((r.clone(), kb, s, *p, *c));
    }
    let mut src: Vec<Ct<'_, W>> = (0..kb).map(|_| CtBuf::new(&arena, "bench.cts", lay, 1).map(|b| Ct::new(CtMeta::new(0, 1), b))).collect::<pc_gpu::Result<_>>()?;
    let mut sep: Vec<Ct<'_, W>> = (0..kb).map(|_| CtBuf::new(&arena, "bench.cts", lay, 1).map(|b| Ct::new(CtMeta::new(0, 1), b))).collect::<pc_gpu::Result<_>>()?;
    let mut probe = Ct::new(CtMeta::new(0, 1), CtBuf::new(&arena, "bench.cts", lay, 1)?);
    ex.compute.sync()?;
    println!("[bts-all] K={kb} setup {:.1} s; arena used {:.2} of {:.2} GB", t0.elapsed().as_secs_f64(), arena.used_bytes() as f64 / 1e9, arena.capacity() as f64 / 1e9);
    arena.freeze();
    let enc = Encoder::new(&chain);
    let (ev0, ev1) = (Event::timing(&dev)?, Event::timing(&dev)?);
    let ctw = lay.ct_words();
    let (sfr, mut sf_work) = match &mut dense {
        Some((r, w)) => (Some(&*r), Some(w)),
        None => (None, None),
    };
    for name in &o.routes {
        let c = case(name, n, nq, chain.lone_top().is_some(), ctx.shape)?;
        let (route, work, locks): (&dyn BtsRoute<'_, W, M>, &mut BtsWork<'_, W>, Vec<&dyn CaptureLock>) = match name.as_str() {
            r if matches!(r, "dense" | "stcf") || stcf_drop(r).is_some() => {
                let sfr = sfr.ok_or("StC-first plan not built")?;
                (sfr, sf_work.as_deref_mut().ok_or("StC-first workspace not built")?, sfr.last.iter().map(|l| l as &dyn CaptureLock).collect())
            }
            "512" | "256" => {
                let i = sbs.iter().position(|&s| s.to_string() == *name).ok_or("route not built")?;
                (&sb_routes[i], &mut sb_works[i], vec![])
            }
            p if p.starts_with("plain") => {
                let (r, w) = plain_route.as_mut().ok_or("plain route not built")?;
                (&*r, w, vec![])
            }
            "1" => (spru_route.as_ref().ok_or("spru not built")?, spru_work.as_mut().ok_or("spru work")?, vec![]),
            o => return Err(format!("route {o}").into()),
        };
        let top = ctx.top_of(c.level)?;
        let sf_ = ctx.scale.sf(top as i32)?;
        let detail = std::env::var("PC_BENCH_GRID_DETAIL").is_ok_and(|v| v == "1");
        let fingerprint = |i: usize, src: &[Ct<'_, W>], ex: &Executor<'_, W>| -> Res<u64> {
            use std::hash::{DefaultHasher, Hash, Hasher};
            let mut h = DefaultHasher::new();
            let rows: Vec<_> = (0..=top).collect();
            for part in 0..2 {
                src[i].buf.download_rows(&ex.compute, 0, part, &rows)?.hash(&mut h);
            }
            Ok(h.finish())
        };
        if let Some((cfs, amps)) = &o.grid {
            let complex = std::env::var("PC_BENCH_GRID_COMPLEX").is_ok_and(|v| v == "1");
            // precision grid: one refresh per amplitude, CF and seed; bits = -log2 of the worst real-part error
            // relative to the input's max; rms: of the real-part error; min and mean over the seeds
            for &amp in amps {
                for &cf in cfs {
                    let amp = if amp < 0.0 { -amp * (cf as f64).exp2() } else { amp };
                    let (mut bits, mut bits_r) = (vec![], vec![]);
                    // over every seed: the largest and the mean square absolute error beside the exact sine of the input
                    let (mut fmax, mut fsq, mut fbad) = (0f64, 0f64, 0f64);
                    let mut lv = 0;
                    for seed in 0..o.seeds {
                        let mut meta = CtMeta::new(c.level, 1).with_nf(sf_);
                        meta.slots = c.slots;
                        let mut v: Vec<Complex> = rand_vals(31 + seed as u64, n / 2, c.period).into_iter().map(|z| Complex::new(amp * z.re, 0.0)).collect();
                        if complex {
                            for (z, w) in v.iter_mut().zip(rand_vals(931 + seed as u64, n / 2, c.period)) {
                                z.im = amp * w.re;
                            }
                        }
                        let msg = enc.encode_slots(&v, n / 2, top, Payload::Complex, sf_)?;
                        encr.encrypt_sk(&ctx, &ex.compute, &sec, &[msg], meta, &mut src[0], &mut prng)?;
                        let a = v.iter().map(|z| z.re.abs()).fold(0.0, f64::max);
                        let r = Route { cf: Some(cf), real: c.route.real && !complex, ..c.route };
                        sep[0].buf.buf.copy_from(&ex.compute, &src[0].buf.buf, ctw)?;
                        sep[0].meta = src[0].meta;
                        let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work };
                        route.run(&mut cx, std::slice::from_mut(&mut sep[0]), &r)?;
                        lv = sep[0].meta.level;
                        probe.buf.buf.copy_from(&ex.compute, &sep[0].buf.buf, ctw)?;
                        probe.meta = CtMeta { slots: 0, ..sep[0].meta };
                        ops.realize(&ctx, &mut ex, &sh, std::slice::from_mut(&mut probe))?;
                        let out = dec.decrypt_slots(&ctx, &ex.compute, &enc, &probe, Payload::Complex, Which::Dense)?.remove(0);
                        if detail {
                            let words = fingerprint(0, &src, &ex)?;
                            grid_sample(&format!("{name}/{cf}/{amp}/re"), seed, r.stc_first.then_some(cf), &v, &out, sep[0].meta, words, false);
                            if complex {
                                grid_sample(&format!("{name}/{cf}/{amp}/im"), seed, r.stc_first.then_some(cf), &v, &out, sep[0].meta, words, true);
                            }
                        }
                        let e = out.iter().zip(&v).map(|(x, y)| (x.re - y.re).abs()).fold(0.0, f64::max) / a;
                        let er = (out.iter().zip(&v).map(|(x, y)| (x.re - y.re).powi(2)).sum::<f64>() / v.len() as f64).sqrt() / a;
                        bits.push(-e.log2());
                        bits_r.push(-er.log2());
                        if r.stc_first {
                            let p = (cf as f64).exp2() / std::f64::consts::TAU;
                            for (x, y) in out.iter().zip(&v) {
                                let d = x.re - p * (y.re / p).sin();
                                (fmax, fsq, fbad) = (fmax.max(d.abs()), fsq + d * d, fbad + d);
                            }
                        }
                    }
                    if c.route.stc_first {
                        let nv = (o.seeds * n / 2) as f64;
                        println!("[bts-all] free {name} cf {cf} A {amp}: beside the exact sine, over {nv} values: max {:.3e} rms {:.3e} mean {:+.2e} (relative to A: max 2^{:.2} rms 2^{:.2})", fmax, (fsq / nv).sqrt(), fbad / nv, (fmax / amp).log2(), ((fsq / nv).sqrt() / amp).log2());
                    }
                    let stat = |b: &[f64]| (b.iter().copied().fold(f64::INFINITY, f64::min), b.iter().sum::<f64>() / b.len() as f64);
                    let ((mn, me), (_, mer)) = (stat(&bits), stat(&bits_r));
                    println!("[bts-all] grid {name} cf {cf} A {amp}: bits min {mn:.2} mean {me:.2}; rms {mer:.2} ({} seeds), out level {lv}", o.seeds);
                }
            }
            if !std::env::var("PC_BENCH_GRID_TOO").is_ok_and(|v| v == "1") {
                continue;
            }
        }
        if !o.pair_members.is_empty() && (name == "stcf" || stcf_drop(name).is_some()) {
            if kb < 2 {
                return Err("--pair-members takes --k 2".into());
            }
            // refresh pairs: every ordered pair of members, each against its own single on the same input
            let real_vals = |seed: u64, amp: f64| -> Vec<Complex> { rand_vals(seed, n / 2, c.period).into_iter().map(|z| Complex::new(amp * z.re, 0.0)).collect() };
            let bits = |out: &[Complex], v: &[Complex]| -> (f64, f64) {
                let a = v.iter().map(|z| z.re.abs()).fold(0.0, f64::max);
                let e = out.iter().zip(v).map(|(x, y)| (x.re - y.re).abs()).fold(0.0, f64::max) / a;
                let er = (out.iter().zip(v).map(|(x, y)| (x.re - y.re).powi(2)).sum::<f64>() / v.len() as f64).sqrt() / a;
                (-e.log2(), -er.log2())
            };
            let mut gate = 0;
            for (mi, &(cfx, ax)) in o.pair_members.iter().enumerate() {
                for (mj, &(cfy, ay)) in o.pair_members.iter().enumerate() {
                    let (rx, ry) = (Route { cf: Some(cfx), ..c.route }, Route { cf: Some(cfy), ..c.route });
                    let (mut dx, mut dy) = (vec![], vec![]);
                    for seed in 0..o.seeds {
                        let vs = [real_vals(1000 * mi as u64 + 10 * seed as u64 + 1, ax), real_vals(1000 * mj as u64 + 10 * seed as u64 + 2, ay)];
                        for (i, v) in vs.iter().enumerate() {
                            let mut meta = CtMeta::new(c.level, 1).with_nf(sf_);
                            meta.slots = c.slots;
                            let msg = enc.encode_slots(v, n / 2, top, Payload::Complex, sf_)?;
                            encr.encrypt_sk(&ctx, &ex.compute, &sec, &[msg], meta, &mut src[i], &mut prng)?;
                        }
                        let mut out = |x: &Ct<'_, W>, ex: &mut Executor<'_, W>, ops: &mut Ops<'_, W>, probe: &mut Ct<'_, W>| -> Res<Vec<Complex>> {
                            probe.buf.buf.copy_from(&ex.compute, &x.buf.buf, ctw)?;
                            probe.meta = CtMeta { slots: 0, ..x.meta };
                            ops.realize(&ctx, ex, &sh, std::slice::from_mut(probe))?;
                            Ok(dec.decrypt_slots(&ctx, &ex.compute, &enc, probe, Payload::Complex, Which::Dense)?.remove(0))
                        };
                        // singles
                        let mut single = vec![];
                        for (i, r) in [(0, &rx), (1, &ry)] {
                            sep[i].buf.buf.copy_from(&ex.compute, &src[i].buf.buf, ctw)?;
                            sep[i].meta = src[i].meta;
                            let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work };
                            route.run(&mut cx, std::slice::from_mut(&mut sep[i]), r)?;
                            let o_ = out(&sep[i], &mut ex, &mut ops, &mut probe)?;
                            single.push(bits(&o_, &vs[i]));
                        }
                        // the pair
                        for i in 0..2 {
                            sep[i].buf.buf.copy_from(&ex.compute, &src[i].buf.buf, ctw)?;
                            sep[i].meta = src[i].meta;
                        }
                        {
                            let (a, b) = sep.split_at_mut(1);
                            let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work };
                            route.run_pair(&mut cx, &mut a[0], &mut b[0], &rx, &ry)?;
                        }
                        let ox = out(&sep[0], &mut ex, &mut ops, &mut probe)?;
                        let oy = out(&sep[1], &mut ex, &mut ops, &mut probe)?;
                        if detail {
                            let pair = format!("{name}/{cfx}:{ax}+{cfy}:{ay}");
                            grid_sample(&format!("{pair}/x"), seed, Some(cfx), &vs[0], &ox, sep[0].meta, fingerprint(0, &src, &ex)?, false);
                            grid_sample(&format!("{pair}/y"), seed, Some(cfy), &vs[1], &oy, sep[1].meta, fingerprint(1, &src, &ex)?, false);
                        }
                        let (bx, by) = (bits(&ox, &vs[0]), bits(&oy, &vs[1]));
                        println!(
                            "[bts-all] pair seed {seed} x {cfx}:{ax} y {cfy}:{ay}: x {:.2} (rms {:.2}) vs single {:.2} ({:.2}); y {:.2} ({:.2}) vs single {:.2} ({:.2})",
                            bx.0, bx.1, single[0].0, single[0].1, by.0, by.1, single[1].0, single[1].1
                        );
                        dx.push((bx.0 - single[0].0, bx.1 - single[0].1));
                        dy.push((by.0 - single[1].0, by.1 - single[1].1));
                    }
                    for (role, cf, amp, d) in [("x", cfx, ax, &dx), ("y", cfy, ay, &dy)] {
                        let k = d.len() as f64;
                        let (dm, dr) = (d.iter().map(|v| v.0).sum::<f64>() / k, d.iter().map(|v| v.1).sum::<f64>() / k);
                        let worst = d.iter().map(|v| v.0).fold(f64::INFINITY, f64::min);
                        let bad = dm < -0.15 || dr < -0.1;
                        gate += bad as usize;
                        println!("[bts-all] pair {cfx}:{ax} + {cfy}:{ay}, member {role} cf {cf} A {amp}: pair - single over {} seeds: max-error bits {dm:+.3} (worst {worst:+.3}), rms bits {dr:+.3}{}", d.len(), if bad { "  BELOW GATE" } else { "" });
                    }
                }
            }
            println!("[bts-all] pair gate (mean pair - single >= -0.15 bits max error, >= -0.1 rms): {gate} member cases below");
            continue;
        }
        // fresh inputs
        for (i, x) in src.iter_mut().enumerate() {
            let mut meta = CtMeta::new(c.level, 1).with_nf(sf_);
            meta.slots = c.slots;
            let v = rand_vals(31 + i as u64, n / 2, c.period);
            let msg = enc.encode_slots(&v, n / 2, top, Payload::Complex, sf_)?;
            encr.encrypt_sk(&ctx, &ex.compute, &sec, &[msg], meta, x, &mut prng)?;
        }
        let restore = |ex: &Executor<'_, W>, dst: &mut Ct<'_, W>, s: &Ct<'_, W>| -> Res<()> {
            dst.buf.buf.copy_from(&ex.compute, &s.buf.buf, ctw)?;
            dst.meta = s.meta;
            Ok(())
        };
        // reference: each input alone
        let mut refs: Vec<Vec<W>> = Vec::new();
        let mut ref_meta = None;
        for i in 0..kb {
            restore(&ex, &mut sep[i], &src[i])?;
            let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work };
            route.run(&mut cx, std::slice::from_mut(&mut sep[i]), &c.route)?;
            let t = sep[i].top(ctx.shape)?;
            let rows: Vec<usize> = (0..=t).collect();
            let mut w = sep[i].buf.download_rows(&ex.compute, 0, 0, &rows)?;
            w.extend(sep[i].buf.download_rows(&ex.compute, 0, 1, &rows)?);
            if let Some(d) = std::env::var_os("PC_XDEV_DUMP") {
                // cross-device check: the same seeded run on another device writes the same bytes
                // SAFETY: plain words viewed as bytes
                let b = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, std::mem::size_of_val(&w[..])) };
                std::fs::write(std::path::Path::new(&d).join(format!("bts_{name}_k{kb}_{i}.bin")), b)?;
            }
            refs.push(w);
            ref_meta = Some(sep[i].meta);
        }
        let ref_meta = ref_meta.ok_or("no reference")?;
        let mut bad = 0;
        let mut words = 0;
        let mut cmp = |ex: &Executor<'_, W>, x: &Ct<'_, W>, c0: usize, i: usize| -> Res<()> {
            let t = x.top(ctx.shape)?;
            let rows: Vec<usize> = (0..=t).collect();
            let mut w = x.buf.download_rows(&ex.compute, c0, 0, &rows)?;
            w.extend(x.buf.download_rows(&ex.compute, c0, 1, &rows)?);
            words += refs[i].len();
            bad += if w.len() != refs[i].len() { refs[i].len() } else { w.iter().zip(&refs[i]).filter(|(a, b)| a != b).count() };
            if x.meta != ref_meta {
                bad += 1;
                println!("[bts-all]   {name} K={kb} member {i}: meta {:?} vs reference {:?}", x.meta, ref_meta);
            }
            Ok(())
        };
        // PC_BENCH_EVERY=1: every eager repetition's words, not the last one's alone (the replays are always checked)
        let every = std::env::var("PC_BENCH_EVERY").is_ok_and(|v| v == "1");
        // eager: one contiguous K-batch (the inputs gathered into the batch slots, untimed)
        let mut em = Vec::new();
        for rep in 0..o.reps + 2 {
            let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work };
            {
                let b = BtsBatch::new(c.route, src.iter_mut().collect())?;
                graphs.slots.gather(&cx, &b)?;
            }
            ev0.record(&cx.ex.compute)?;
            route.run(&mut cx, std::slice::from_mut(&mut graphs.slots.x), &c.route)?;
            ev1.record(&cx.ex.compute)?;
            ev1.sync()?;
            if rep >= 2 {
                em.push(ev0.elapsed_ms(&ev1)? as f64);
            }
            if every {
                for i in 0..kb {
                    cmp(&ex, &graphs.slots.x, i, i)?;
                }
            }
        }
        for i in 0..kb {
            cmp(&ex, &graphs.slots.x, i, i)?;
        }
        // batched: K separate cts, gather -> run -> scatter
        let mut bm = Vec::new();
        for rep in 0..o.reps + 2 {
            for i in 0..kb {
                restore(&ex, &mut sep[i], &src[i])?;
            }
            ev0.record(&ex.compute)?;
            {
                let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work };
                let mut b = BtsBatch::new(c.route, sep.iter_mut().collect())?;
                run_batch(route, &mut cx, &mut graphs.slots, &mut b)?;
            }
            ev1.record(&ex.compute)?;
            ev1.sync()?;
            if rep >= 2 {
                bm.push(ev0.elapsed_ms(&ev1)? as f64);
            }
            if every {
                for i in 0..kb {
                    cmp(&ex, &sep[i], 0, i)?;
                }
            }
        }
        for i in 0..kb {
            cmp(&ex, &sep[i], 0, i)?;
        }
        // gather + scatter alone (the address-stability cost)
        let mut gsm = Vec::new();
        for _ in 0..o.reps {
            let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work };
            let mut b = BtsBatch::new(c.route, sep.iter_mut().collect())?;
            ev0.record(&cx.ex.compute)?;
            graphs.slots.gather(&cx, &b)?;
            graphs.slots.x.meta = ref_meta;
            graphs.slots.scatter(&mut cx, &mut b)?;
            ev1.record(&cx.ex.compute)?;
            ev1.sync()?;
            gsm.push(ev0.elapsed_ms(&ev1)? as f64);
        }
        // graph: first call captures, the rest replay
        let caps0 = graphs.stats;
        let mut gm = Vec::new();
        for rep in 0..o.reps + 3 {
            for i in 0..kb {
                restore(&ex, &mut sep[i], &src[i])?;
            }
            ev0.record(&ex.compute)?;
            let served = {
                let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work };
                let mut b = BtsBatch::new(c.route, sep.iter_mut().collect())?;
                graphs.run_route(route, &mut cx, &mut b, &locks)?
            };
            ev1.record(&ex.compute)?;
            ev1.sync()?;
            if rep == 0 && served != Served::Captured || rep > 0 && served != Served::Replayed {
                return Err(format!("{name} K={kb} rep {rep}: served {served:?}").into());
            }
            if rep == 0 || rep >= 3 {
                // the eager first call and the replays are both outputs: check them
                for i in 0..kb {
                    cmp(&ex, &sep[i], 0, i)?;
                }
            }
            if rep >= 3 {
                gm.push(ev0.elapsed_ms(&ev1)? as f64);
            }
        }
        // PC_BTS_GRAPHS: the path of a decode program's single refreshes (`RefreshGraphs`: input -> slot -> output)
        if kb == 1 && pc_gpu::graph::refresh_graphs() > 0 {
            let mut rg = pc_gpu::graph::RefreshGraphs::new(pc_gpu::graph::refresh_graphs());
            let mut ms = Vec::new();
            for rep in 0..o.reps + 3 {
                // in place and from another ciphertext in turn
                let inplace = rep % 2 == 1;
                if inplace {
                    restore(&ex, &mut sep[0], &src[0])?;
                }
                ev0.record(&ex.compute)?;
                let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work };
                let served = rg.refresh(route, &mut cx, &mut graphs.slots.x, (!inplace).then_some(&src[0]), &mut sep[0], &c.route, &locks)?;
                ev1.record(&ex.compute)?;
                ev1.sync()?;
                if served {
                    cmp(&ex, &sep[0], 0, 0)?;
                } else if !matches!(route.kind(), pc_gpu::bts::RouteKind::Spru { .. }) {
                    return Err(format!("{name}: refresh graph not served").into());
                }
                if rep >= 3 {
                    ms.push(ev0.elapsed_ms(&ev1)? as f64);
                }
            }
            println!("[bts-all] route {name} refresh graphs: {:.2} ms, {} captured, {} replayed, {} eager", median(ms), rg.stats.captures, rg.stats.replays, rg.eager);
            // a cache that evicted an entry since the capture: the graphs go, the caller runs the refresh
            struct Moved;
            impl CaptureLock for Moved {
                fn set_locked(&self, _: bool) {}
                fn evictions(&self) -> u64 {
                    1
                }
            }
            if rg.len() > 0 {
                let mut l2 = locks.clone();
                l2.push(&Moved);
                let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work };
                if rg.refresh(route, &mut cx, &mut graphs.slots.x, Some(&src[0]), &mut sep[0], &c.route, &l2)? || rg.len() > 0 {
                    return Err(format!("{name}: a refresh graph outlived an eviction").into());
                }
            }
            rg.clear(&mut BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work })?;
        }
        // a correction factor per member (PC_DENSE_CF): the batch against each member's own refresh
        if name.starts_with("plain") && kb > 1 {
            let rs: Vec<Route> = (0..kb).map(|i| Route { cf: Some([2, 3, 5, 2][i % 4]), ..c.route }).collect();
            let mut ms = vec![];
            let mut out: [Vec<W>; 2] = [vec![], vec![]];
            let mut metas = vec![];
            for i in 0..kb {
                restore(&ex, &mut sep[i], &src[i])?;
                let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work };
                route.run(&mut cx, std::slice::from_mut(&mut sep[i]), &rs[i])?;
                metas.push(sep[i].meta);
                let rows: Vec<usize> = (0..=sep[i].top(ctx.shape)?).collect();
                for part in 0..2 {
                    out[0].extend(sep[i].buf.download_rows(&ex.compute, 0, part, &rows)?);
                }
            }
            for rep in 0..o.reps + 2 {
                let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work };
                let b = BtsBatch::new(c.route, src.iter_mut().collect())?;
                graphs.slots.gather(&cx, &b)?;
                ev0.record(&cx.ex.compute)?;
                route.run_members(&mut cx, &mut graphs.slots.x, &rs)?;
                ev1.record(&cx.ex.compute)?;
                ev1.sync()?;
                if rep >= 2 {
                    ms.push(ev0.elapsed_ms(&ev1)? as f64);
                }
            }
            let x = &graphs.slots.x;
            let rows: Vec<usize> = (0..=x.top(ctx.shape)?).collect();
            for i in 0..kb {
                for part in 0..2 {
                    out[1].extend(x.buf.download_rows(&ex.compute, i, part, &rows)?);
                }
                bad += (metas[i] != x.meta) as usize;
            }
            let d = if out[0].len() != out[1].len() { out[0].len() } else { out[0].iter().zip(&out[1]).filter(|(a, b)| a != b).count() };
            words += out[0].len();
            bad += d;
            println!("[bts-all] {name} K={kb} with a correction factor each: {:.2} ms/ct; {d} of {} words differ", median(ms) / kb as f64, out[0].len());
        }
        // the refresh from the split on (a matrix product's outputs): the K singles one by one, and one batch in place
        if name == "stcf" && kb > 1 && std::env::var("PC_BENCH_HALF").is_ok_and(|v| v == "1") {
            use pc_gpu::bts::staged::{BtsCall, CallOpts, Phase, StagedRef};
            let mut ms = [vec![], vec![]];
            let mut out: [Vec<W>; 2] = [vec![], vec![]];
            for rep in 0..o.reps + 2 {
                for way in 0..2 {
                    for i in 0..kb {
                        restore(&ex, &mut sep[i], &src[i])?;
                    }
                    let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work };
                    let mut call = BtsCall::begin(StagedRef::StcFirst(sfr.ok_or("StC-first plan not built")?), &cx, &sep[..kb], &c.route, CallOpts::default())?;
                    call.stc_first_input(&mut cx, &mut sep[..kb])?;
                    cx.ex.join_aux()?;
                    ev0.record(&cx.ex.compute)?;
                    if way == 0 {
                        call.run_to(&mut cx, &mut sep[..kb], Phase::Done)?;
                    } else {
                        // SAFETY: the members are used only through the view until it is dropped
                        let mut v = unsafe { pc_gpu::ct::run_view(lay, &sep[..kb].iter().collect::<Vec<_>>()) }.ok_or("the inputs do not lie back to back")?;
                        call.run_to(&mut cx, std::slice::from_mut(&mut v), Phase::Done)?;
                        let m = v.meta;
                        sep[..kb].iter_mut().for_each(|x| x.meta = m);
                    }
                    cx.ex.join_aux()?;
                    ev1.record(&cx.ex.compute)?;
                    ev1.sync()?;
                    if rep >= 2 {
                        ms[way].push(ev0.elapsed_ms(&ev1)? as f64);
                    }
                    if rep == 0 {
                        for x in &sep[..kb] {
                            let rows: Vec<usize> = (0..=x.top(ctx.shape)?).collect();
                            for part in 0..2 {
                                out[way].extend(x.buf.download_rows(&ex.compute, 0, part, &rows)?);
                            }
                        }
                    }
                }
            }
            let d = if out[0].len() != out[1].len() { out[0].len() } else { out[0].iter().zip(&out[1]).filter(|(a, b)| a != b).count() };
            words += out[0].len();
            bad += d;
            let [one, all] = ms.map(|v| median(v) / kb as f64);
            println!("[bts-all] from the split, K={kb}: one by one {one:.3}, one batch {all:.3} ms/ct; {d} of {} words differ", out[0].len());
        }
        // the StC-first input stages alone on the K singles: one call each against one call for all (PC_STC_BATCH: batches)
        if name == "stcf" && kb > 1 {
            use pc_gpu::bts::staged::{BtsCall, CallOpts, StagedRef};
            let mut ms = [vec![], vec![]];
            let mut out: [Vec<W>; 2] = [vec![], vec![]];
            let n0 = pc_gpu::bts::stc_first::stc_batched();
            for rep in 0..o.reps + 2 {
                for (way, step) in [(0, 1), (1, kb)] {
                    for i in 0..kb {
                        restore(&ex, &mut sep[i], &src[i])?;
                    }
                    ev0.record(&ex.compute)?;
                    for x in sep[..kb].chunks_mut(step) {
                        let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work: &mut *work };
                        BtsCall::begin(StagedRef::StcFirst(sfr.ok_or("StC-first plan not built")?), &cx, x, &c.route, CallOpts::default())?.stc_first_input(&mut cx, x)?;
                    }
                    ev1.record(&ex.compute)?;
                    ev1.sync()?;
                    if rep >= 2 {
                        ms[way].push(ev0.elapsed_ms(&ev1)? as f64);
                    }
                    if rep == 0 {
                        for x in &sep[..kb] {
                            let rows: Vec<usize> = (0..=x.top(ctx.shape)?).collect();
                            for part in 0..2 {
                                out[way].extend(x.buf.download_rows(&ex.compute, 0, part, &rows)?);
                            }
                        }
                    }
                }
            }
            let d = if out[0].len() != out[1].len() { out[0].len() } else { out[0].iter().zip(&out[1]).filter(|(a, b)| a != b).count() };
            words += out[0].len();
            bad += d;
            let [one, all] = ms.map(|v| median(v) / kb as f64);
            println!("[bts-all] StC input stages, K={kb}: one by one {one:.3}, one call {all:.3} ms/ct; {} stage inputs ran in batches; {d} of {} words differ", pc_gpu::bts::stc_first::stc_batched() - n0, out[0].len());
        }
        let cap_ms = graphs.stats.capture_ms - caps0.capture_ms;
        let row = Row { route: name.clone(), k: kb, eager: median(em) / kb as f64, batched: median(bm) / kb as f64, graph: median(gm) / kb as f64, gs: median(gsm), cap_ms, bad, words };
        println!(
            "[bts-all] route {name} K={kb}: eager {:.2} / batched {:.2} / graph {:.2} ms/ct; gather+scatter {:.3} ms/call; capture {:.1} ms host; out level {} deg {}; mismatches {} of {}",
            row.eager, row.batched, row.graph, row.gs, row.cap_ms, ref_meta.level, ref_meta.deg, row.bad, row.words
        );
        out_rows.push(row);
    }
    {
        let work = sf_work.or_else(|| sb_works.first_mut()).or(spru_work.as_mut()).ok_or("no route workspace")?;
        let mut cx = BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kplans, ops: &mut ops, work };
        println!("[bts-all] K={kb}: {} key dots rode beside a conversion", pc_gpu::ks::ridden());
        println!("[bts-all] K={kb}: {} graphs, {} constant slots leased; stats {:?}", graphs.len(), cx.ops.ring.leased(), graphs.stats);
        graphs.clear(&mut cx)?;
    }
    Ok(())
}

// ── bts-prec --all ───────────────────────────────────────────────────────────────────────────────────────────────

const OLD_N32: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../python/perseus/plan/data/bts_accuracy_n32.json");
const OLD_N32L: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../python/perseus/plan/data/bts_accuracy_n32l.json");
const CFS: &str = "2,4,6,8,10,12";
const AMPS: &str = "0.01,0.1,0.5,1,2,5,10";

/// Old table row (route, period, cf, A) -> rel_err.
fn old_rel(doc: &serde_json::Value, route: u64, period: u64, cf: u64, amp: f64) -> Option<f64> {
    doc["wall"].as_array()?.iter().find(|r| r["route"] == route && r["period"] == period && r["cf"] == cf && (r["amp"].as_f64().unwrap_or(-1.0) - amp).abs() < 1e-12).and_then(|r| r["rel_err"].as_f64())
}

/// `pc-bench bts-prec --all [--out docs/acc_n32.json]`: every route x CF through the routes' own precision harnesses
/// (same methodology as their cards), merged into one file, then the route x CF summary.
pub fn prec_all(args: &[String]) -> ExitCode {
    let out = args.iter().position(|a| a == "--out").and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| "docs/acc_n32.json".into());
    match prec_all_run(&out) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("[bts-prec-all] error: {e}");
            ExitCode::from(2)
        }
    }
}

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

fn prec_all_run(out: &str) -> Res<bool> {
    let mut ok = true;
    // dense, shipped order (complex and real payload routes)
    for real in [false, true] {
        let mut a = s(&["bts-prec", "--route", "dense", "--cf", CFS, "--amps", AMPS, "--out", out, "--old", OLD_N32]);
        if real {
            a.push("--real".into());
        }
        crate::run(crate::parse(&a)?)?;
    }
    // StC-first (the shipped dense route): own CF and reference CF 20, complex and real
    let a = s(&["stcf-prec", "--cf", "2,4,6,8,10,12,13", "--amps", "0.1,0.5,1,2", "--real", "--out", out]);
    ok &= crate::bts_stc_first::bench(&a)?;
    // sparse routes: rows written to a side file, merged here with the reference table's row of the same (cf, A)
    let tmp = format!("{out}.sparse.tmp");
    let old = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(OLD_N32)?)?;
    let oldl = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(OLD_N32L)?)?;
    for (route, name, period, table, tname) in [(512u32, "sparse512", 512u64, &old, "bts_accuracy_n32.json"), (256, "sparse256", 256, &oldl, "bts_accuracy_n32l.json"), (1, "spru_h64", 1, &old, "bts_accuracy_n32.json")] {
        let o = crate::bts_sparse::parse(crate::bts_sparse::Mode::Prec, &s(&["--route", &route.to_string(), "--cf", CFS, "--amps", AMPS, "--write", &tmp]))?;
        ok &= crate::bts_sparse::run(&o)?;
        let mut rows: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(&tmp)?)?;
        for r in rows.iter_mut() {
            let (cf, amp) = (r["cf"].as_u64().unwrap_or(0), r["amp"].as_f64().unwrap_or(0.0));
            r["old_rel_err"] = old_rel(table, route as u64, period, cf, amp).into();
            r["old_table"] = tname.into();
        }
        let mut doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(out)?)?;
        let arr = doc["rows"].as_array_mut().ok_or("rows")?;
        arr.retain(|r| r["route"] != name);
        arr.extend(rows);
        std::fs::write(out, serde_json::to_string_pretty(&doc)?)?;
        std::fs::remove_file(&tmp)?;
    }
    summary(out, &old)?;
    Ok(ok)
}

/// The route x CF table: bits at A = 1 and the worst cell over the amplitudes, each against the reference row.
fn summary(out: &str, old: &serde_json::Value) -> Res<()> {
    let mut doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(out)?)?;
    let rows = doc["rows"].as_array().ok_or("rows")?.clone();
    // (label, filter, old reference (route, period) when the row carries none)
    type F = fn(&serde_json::Value) -> bool;
    let groups: [(&str, F, Option<(u64, u64)>); 7] = [
        ("dense (shipped order, complex)", |r| r["route"] == "dense" && r["real"] == false && r["iterations"] == 1, None),
        ("dense (shipped order, real)", |r| r["route"] == "dense" && r["real"] == true && r["iterations"] == 1, None),
        ("stc_first (complex, ref CF 20)", |r| r["route"] == "stc_first" && r["real"] == false && r["own_cf"] == false && r.get("payload").is_none(), Some((0, 0))),
        ("stc_first (real, ref CF 20)", |r| r["route"] == "stc_first" && r["real"] == true && r["own_cf"] == false && r.get("payload").is_none(), Some((0, 0))),
        ("sparse512 (SparseB, drop 1)", |r| r["route"] == "sparse512", None),
        ("sparse256 (SparseB, drop 1)", |r| r["route"] == "sparse256", None),
        ("spru_h64 (s = 1)", |r| r["route"] == "spru_h64", None),
    ];
    let mut table = Vec::new();
    println!("\n[bts-prec-all] route x CF (bits = -log2 max|Re out - in| / A; old = the old table's row of the same cell):");
    println!("| route | CF | bits A=1 | old A=1 | delta A=1 | min bits over A | median delta over A | min delta over A | cells |");
    println!("|---|---|---|---|---|---|---|---|---|");
    for (label, f, oref) in groups {
        let sel: Vec<&serde_json::Value> = rows.iter().filter(|r| f(r)).collect();
        let mut cfs: Vec<u64> = sel.iter().filter_map(|r| r["cf"].as_u64()).collect();
        cfs.sort();
        cfs.dedup();
        for cf in cfs {
            let cell: Vec<&&serde_json::Value> = sel.iter().filter(|r| r["cf"] == cf).collect();
            let bits = |r: &serde_json::Value| r["bits"].as_f64();
            let oldb = |r: &serde_json::Value| -> Option<f64> {
                let o = r["old_rel_err"].as_f64().or_else(|| oref.and_then(|(rt, p)| old_rel(old, rt, p, cf, r["amp"].as_f64()?)));
                o.map(|x| -x.log2())
            };
            let a1 = cell.iter().find(|r| (r["amp"].as_f64().unwrap_or(0.0) - 1.0).abs() < 1e-12);
            let b1 = a1.and_then(|r| bits(r));
            let o1 = a1.and_then(|r| oldb(r));
            let minb = cell.iter().filter_map(|r| bits(r)).fold(f64::INFINITY, f64::min);
            let mut deltas: Vec<f64> = cell.iter().filter_map(|r| Some(bits(r)? - oldb(r)?)).collect();
            deltas.sort_by(|a, b| a.total_cmp(b));
            let med = deltas.get(deltas.len() / 2).copied();
            let mind = deltas.first().copied();
            let f2 = |x: Option<f64>| x.map(|v| format!("{v:.2}")).unwrap_or_else(|| "-".into());
            println!("| {label} | {cf} | {} | {} | {} | {minb:.2} | {} | {} | {} |", f2(b1), f2(o1), f2(b1.zip(o1).map(|(a, b)| a - b)), f2(med), f2(mind), cell.len());
            table.push(serde_json::json!({"route": label, "cf": cf, "bits_a1": b1, "old_bits_a1": o1, "min_bits": minb, "median_delta": med, "min_delta": mind, "cells": cell.len()}));
        }
    }
    doc["summary"] = table.into();
    doc["meta"]["summary"] = "route x CF; bits at A = 1 and over every amplitude of the cell, deltas against the FIDESlib accuracy table row of the same (route, period, cf, A) (n32 Aug table; 256: n32l; stc_first against the old dense period-0 row, the only old StC-first data being the sylph Gaussian gate)".into();
    std::fs::write(out, serde_json::to_string_pretty(&doc)?)?;
    println!("[bts-prec-all] wrote {out}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The level keys' tables of the served decode's EvalMod programs (n32a4, K = 1), against the carved bytes of a run
    /// (pc-bench bts --all, PC_BENCH_LEVEL_KEYS=1).
    #[test]
    fn level_table_bytes_as_carved() {
        let chain = Chain::generate(&pc_core::params::ChainSpec::preset("n32a4").expect("preset")).expect("chain");
        let st = pc_core::scale::ScaleTables::precompute(&chain).expect("scales");
        let levels: Vec<_> = (16..=46).step_by(2).filter_map(|t| pc_gpu::keys::level_relin_spec(&chain, t, 14)).collect();
        let mut setup = BtsSetup::n32_shipped();
        setup.k_max = 1;
        setup.real = true;
        setup.stc_ps = 6;
        setup.merge_s2d = true;
        setup.evalmod_coeffs = pc_shadow::evalmod::sine_base(16.0, 2, 47);
        setup.boot_k = 16.0;
        setup.evalmod_da_its = 2;
        let plan = StcFirstPlan::new(&chain, &setup, &StcFirstSetup::n32_shipped()).expect("plan");
        let mut c = SparseBCfg::n32(256, 1);
        c.k_max = 1;
        c.evalmod_k = 16.0;
        c.merge_s2d = true;
        c.em_coeffs = pc_core::bts_setup::SPARSE_B_K16_W14.to_vec();
        let on = pc_gpu::ks::em_fuse_cached() && setup.em_relin == KskSource::Cached;
        let want = if on { (65024, 32512) } else { (60416, 30208) };
        // the carved totals less `table_bytes` (which counts the switch's own CachedDot tables itself)
        let got = (stcf_level_bytes(&plan, &setup, &st, &levels).expect("stcf"), SparseBPrecomp::<W>::level_table_bytes(&chain, &st, &c, &levels).expect("256"));
        assert_eq!(got, want);
    }
}
