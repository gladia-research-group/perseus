//! Independent key switches in 1 to 4 lanes: what running them at the same time gives on this card.
//!
//!   pc-bench lanes [--jobs 12] [--reps 9] [--lanes 4]      (chain: PC_BENCH_CHAIN, default n32a4; PC_BENCH_DENSE_KEYS=1)
//!
//! At a few levels of the user region the same `jobs` operations, each on ciphertexts of its own, are dealt to L lanes in
//! turn, a lane being one executor (streams and key-switching workspaces of its own). Mixes: `rot` rotations, `mul` fused
//! relinearization-rescales, `ks` both in turn, `ks+add` key switches with element-wise adds between them on the next
//! lane, `ks+wide` key switches beside batches of 4 rotations (one lane for the batches). Time: from the first lane's
//! start to the last lane's end, median over the repetitions, whose lane counts alternate. Every output's words are
//! compared with the one-lane run's. PC_LANE_DOMAINS=1: a memory sync domain per lane. `issue`: the host's share of the time (near 1: the host, not the card, sets it).
use pc_core::encode::{Complex, Encoder, Payload};
use pc_core::keys::SecretKey;
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Device, Event};
use pc_gpu::encrypt::Encryptor;
use pc_gpu::keygen::{test_prng, KeyGen};
use pc_gpu::keys::{DevSecret, KeySet, KeySetSpec, KskLayout, KskShape, RotSpec};
use pc_gpu::ks::{KeyGroup, KsPlans, KsWork, KskSource};
use pc_gpu::ops::{Ops, OpsCfg};
use pc_gpu::poly::CtBuf;
use pc_gpu::rotate::{rotate, KsCfg};
use pc_gpu::{Context, Ct, Executor, MemCfg, MemPlan, PoolClass};
use pc_shadow::{BtsConfig, CtMeta, Quirks, Shadow, ShadowConfig};
use std::process::ExitCode;
use std::sync::Arc;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// Ciphertexts of a wide batch.
const WIDE: usize = 4;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Job {
    Rot,
    Mul,
    Add,
    Wide,
}

/// The jobs of mix `m` and the lane of each among `l` lanes.
fn deal(m: &str, jobs: usize, l: usize) -> Vec<(Job, usize)> {
    let ks = |j: usize| if j % 2 == 0 { Job::Rot } else { Job::Mul };
    (0..jobs)
        .map(|j| match m {
            "rot" => (Job::Rot, j % l),
            "mul" => (Job::Mul, j % l),
            // key switch, add: with lanes the adds run beside the key switch before them
            "ks+add" => (if j % 2 == 0 { ks(j / 2) } else { Job::Add }, j % l),
            // every fourth job a batch, on lane 0; the small ones share the others
            "ks+wide" if j % 4 == 0 => (Job::Wide, 0),
            "ks+wide" => (ks(j), if l == 1 { 0 } else { 1 + j % (l - 1) }),
            _ => (ks(j), j % l),
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn run(args: &[String]) -> Res<bool> {
    let (mut jobs, mut reps, mut lanes) = (12usize, 9usize, 4usize);
    for c in args.chunks(2) {
        let v: usize = c.get(1).ok_or("missing value")?.parse()?;
        match c[0].as_str() {
            "--jobs" => jobs = v.max(4),
            "--reps" => reps = v.max(1),
            "--lanes" => lanes = v.clamp(1, 8),
            o => return Err(format!("unknown argument {o}").into()),
        }
    }
    let name = std::env::var("PC_BENCH_CHAIN").unwrap_or_else(|_| "n32a4".into());
    let chain = Chain::generate(&ChainSpec::preset(&name)?)?;
    let n = chain.n;
    let spec = KeySetSpec { relin: true, conj: false, rots: vec![RotSpec { step: 1, q_top: None }], encaps: false, lean: None };
    let dev = Device::open()?;
    let mcfg = MemCfg { k_max: WIDE, pool: vec![PoolClass { k: 1, count: 1 }], events: 16, scratch_cts: 2 };
    let mut mp = MemPlan::build::<W, M>(&chain, mcfg)?;
    let lay = mp.lay;
    let mut shapes: Vec<KskShape> = spec.keys(&chain)?.into_iter().map(|(_, s)| s).collect();
    shapes.sort();
    shapes.dedup();
    let dense = std::env::var("PC_BENCH_DENSE_KEYS").is_ok_and(|v| v == "1");
    let layout = if dense { KskLayout::Dense } else { KskLayout::packed_for::<W>(&chain)? };
    let ocfg = OpsCfg::default();
    let regen = KsWork::<W>::regen_bytes(&lay, chain.dnum());
    let rr = pc_gpu::relin::RelinRescaler::<W>::bytes(&chain, &lay, 1)?;
    let ctb = pc_cuda::Arena::bytes_for::<W>(CtBuf::<pc_cuda::Compute, W>::words(&lay, 1));
    let wide = pc_cuda::Arena::bytes_for::<W>(CtBuf::<pc_cuda::Compute, W>::words(&lay, WIDE));
    mp.reserve("keys", spec.bytes::<W>(&chain, layout)?);
    mp.reserve("keygen", KeyGen::<W>::bytes(&lay, &shapes));
    mp.reserve("secret", DevSecret::<W>::bytes(&lay));
    mp.reserve("encrypt", Encryptor::<W>::bytes(&lay, false));
    mp.reserve("ks.plans", KsPlans::bytes::<W>(&chain, mp.cfg.k_max)?);
    mp.reserve("ks.groups", 2 * lanes * KeyGroup::bytes(1, true));
    let ex_bytes = mp.ks_work + mp.bconv_work + mp.scratch;
    for _ in 0..lanes {
        mp.reserve("lane", ex_bytes + regen + rr);
        Ops::<W>::reserve(&mut mp, &ocfg);
    }
    mp.reserve("bench.cts", (3 * jobs) * ctb + 2 * jobs.div_ceil(4) * wide);
    let arena = mp.allocate(&dev)?;
    let mut ex = Executor::<W>::new(&dev, &arena, &mp)?;
    ex.ks.carve_regen(&arena, &lay)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &mp)?;
    let kplans = KsPlans::new(&arena, &ex.compute, &ctx, mp.cfg.k_max)?;
    let mut keys = KeySet::<W>::carve(&arena, &chain, &spec, layout)?;
    let mut prng = test_prng(0x5b);
    let sk = SecretKey::sample(&mut prng, n)?;
    let mut sec = DevSecret::<W>::carve(&arena, lay)?;
    sec.load(&ctx, &ex.compute, &sk)?;
    let mut kg = KeyGen::<W>::new(&arena, &ex.compute, &chain, &shapes)?;
    kg.generate_set(&ctx, &mut ex, &sec, &mut keys, &mut prng)?;
    let mut encr = Encryptor::<W>::new(&arena, &ex.compute, lay, false, &mut prng)?;
    // a lane: executor, op layer with its own tables, key groups staged through its own buffers
    let mut lane = vec![];
    let mut first = Some(ex);
    for _ in 0..lanes {
        let mut ex = match first.take() {
            Some(x) => x,
            None => {
                let mut x = Executor::<W>::new_side(&dev, &arena, &mp)?;
                x.ks.carve_regen(&arena, &lay)?;
                x
            }
        };
        let mut ops = Ops::new(&arena, &dev, &ex.compute, &ctx, ocfg)?;
        ops.rr = Some(pc_gpu::relin::RelinRescaler::new(&arena, &ex.compute, &ctx, 1)?);
        let stage = ex.ks.stage_ptrs();
        let relin = KeyGroup::new(&arena, &ex.compute, n, &[keys.relin()?], stage)?;
        let rot = KeyGroup::new(&arena, &ex.compute, n, &[keys.rot(1)?], stage)?;
        ex.compute.sync()?;
        if pc_gpu::executor::lane_domains() {
            let d = ex.sync_domain(&dev, lane.len() as u32)?;
            println!("[lanes] lane {} in sync domain {d}", lane.len());
        }
        lane.push((ex, ops, relin, rot, Event::new(&dev)?));
    }
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let ct = |k: usize| -> Res<Ct<'_, W>> { Ok(Ct::new(CtMeta::new(0, 1), CtBuf::new(&arena, "bench.cts", lay, k)?)) };
    let mut x = (0..jobs).map(|_| ct(1)).collect::<Res<Vec<_>>>()?;
    let mut x2 = (0..jobs).map(|_| ct(1)).collect::<Res<Vec<_>>>()?;
    let mut y = (0..jobs).map(|_| ct(1)).collect::<Res<Vec<_>>>()?;
    let mut xw = (0..jobs.div_ceil(4)).map(|_| ct(WIDE)).collect::<Res<Vec<_>>>()?;
    let mut yw = (0..jobs.div_ceil(4)).map(|_| ct(WIDE)).collect::<Res<Vec<_>>>()?;
    arena.freeze();
    let enc = Encoder::new(&chain);
    let (ev0, ev1) = (Event::timing(&dev)?, Event::timing(&dev)?);
    let kc = KsCfg { plans: &kplans, source: if dense { KskSource::Cached } else { KskSource::Regen } };
    let shape = ctx.shape;
    let entry = shape.level_at(chain.lone_top().map_or(7, |t| t + 2) as u32).ok_or("no entry level")?;
    let levels: Vec<u32> = (28..=entry + shape.unit).step_by(shape.unit as usize).filter(|&l| ctx.top_of(l).is_ok()).collect();
    // up to four of them, the widest and the narrowest among them
    let pick: Vec<u32> = if levels.len() <= 4 { levels } else { (0..4).map(|i| levels[i * (levels.len() - 1) / 3]).collect() };
    println!("[lanes] chain {name}, {} keys, {jobs} independent jobs, {reps} rounds; x = times faster than one lane", if dense { "stored" } else { "packed" });
    println!("| rows | mix | lanes | ms | x | issue | words |");
    println!("|---|---|---|---|---|---|---|");
    let mut ok = true;
    for lv in pick {
        let top = ctx.top_of(lv)?;
        let sf = ctx.scale.sf(top as i32)?;
        let mut fresh = |c: &mut Ct<'_, W>, seed: u64| -> Res<()> {
            let k = c.k();
            let msgs = (0..k)
                .map(|i| {
                    let v: Vec<Complex> = (0..n / 2).map(|j| Complex::new((((j as u64 + 1) * (seed * 8 + i as u64 + 3)) % 1021) as f64 / 1021.0 - 0.5, 0.0)).collect();
                    enc.encode_slots(&v, n / 2, top, Payload::Complex, sf)
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            encr.encrypt_sk(&ctx, &lane[0].0.compute, &sec, &msgs, CtMeta::new(lv, 1).with_nf(sf), c, &mut prng)?;
            Ok(())
        };
        for j in 0..jobs {
            fresh(&mut x[j], j as u64)?;
            fresh(&mut x2[j], (100 + j) as u64)?;
        }
        for (j, c) in xw.iter_mut().enumerate() {
            // one ciphertext at a time would need views: the encryptor takes the batch
            fresh(c, (200 + j) as u64)?;
        }
        lane[0].0.compute.sync()?;
        for mix in ["rot", "mul", "ks", "ks+add", "ks+wide"] {
            let served = lane[0].1.rr.as_ref().is_some_and(|rr| rr.serves(top, 1));
            if !served && mix != "rot" {
                continue;
            }
            let mut ms = vec![vec![]; lanes + 1];
            let mut issue = vec![vec![]; lanes + 1];
            let mut words: Vec<Option<Vec<u64>>> = vec![None; lanes + 1];
            for r in 0..reps + 1 {
                let order: Vec<usize> = if r % 2 == 0 { (1..=lanes).collect() } else { (1..=lanes).rev().collect() };
                for l in order {
                    let js = deal(mix, jobs, l);
                    ev0.record(&lane[0].0.compute)?;
                    for t in &lane[1..l] {
                        t.0.compute.wait(&ev0)?;
                    }
                    let t0 = std::time::Instant::now();
                    for (j, &(job, at)) in js.iter().enumerate() {
                        let (ex, ops, relin, rot, _) = &mut lane[at];
                        match job {
                            Job::Rot => rotate(&ctx, ex, kc, &sh, rot, &x[j], 1, &mut y[j])?,
                            Job::Mul => ops.mult_rescale(&ctx, ex, kc, &sh, relin, &mut y[j], Some(&x[j]), Some(&x2[j]), false)?,
                            Job::Add => ops.add(&ctx, ex, &sh, std::slice::from_mut(&mut y[j]), &[&x[j]], &[&x2[j]])?,
                            Job::Wide => rotate(&ctx, ex, kc, &sh, rot, &xw[j / 4], 1, &mut yw[j / 4])?,
                        };
                    }
                    for i in 1..l {
                        lane[i].4.record(&lane[i].0.compute)?;
                        lane[0].0.compute.wait(&lane[i].4)?;
                    }
                    ev1.record(&lane[0].0.compute)?;
                    let host = t0.elapsed().as_secs_f64() * 1e3;
                    ev1.sync()?;
                    let t = ev0.elapsed_ms(&ev1)? as f64;
                    if r > 0 {
                        ms[l].push(t);
                        issue[l].push(host / t);
                    }
                    if r == reps {
                        // FNV-1a of every output's live rows
                        let mut h = vec![];
                        for (j, &(job, _)) in js.iter().enumerate() {
                            let c = if job == Job::Wide { &yw[j / 4] } else { &y[j] };
                            let (t, rows) = (ctx.top_of(c.meta.level)?, lay.rows());
                            let d = c.buf.buf.download(&lane[0].0.compute)?;
                            let mut f = 0xcbf29ce484222325u64;
                            for k in 0..c.k() {
                                for part in 0..2 {
                                    let o = k * lay.ct_words() + part * rows * n;
                                    d[o..o + (t + 1) * n].iter().for_each(|&w| f = (f ^ w as u64).wrapping_mul(0x100000001b3));
                                }
                            }
                            h.push(f);
                        }
                        words[l] = Some(h);
                    }
                }
            }
            let base = median(ms[1].clone());
            for l in 1..=lanes {
                let m = median(ms[l].clone());
                let same = words[l].is_some() && words[l] == words[1];
                ok &= same;
                println!("| {} | {mix} | {l} | {m:.3} | {:.2} | {:.2} | {} |", top + 1, base / m, median(issue[l].clone()), if same { "same" } else { "DIFFER" });
            }
        }
    }
    println!("[lanes] {}", if ok { "every output word equal to the one-lane run's" } else { "WORDS DIFFER" });
    Ok(ok)
}

pub fn cmd(args: &[String]) -> ExitCode {
    match run(args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(2),
        Err(e) => {
            eprintln!("[lanes] error: {e}");
            ExitCode::FAILURE
        }
    }
}
