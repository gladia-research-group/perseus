//! A hoisted rotation grid against its grouped form (`PC_GRID_GROUP`) and against as many single rotations.
//!
//!   pc-bench grid [--reps 20]          (chain: PC_BENCH_CHAIN, default n32sph; PC_BENCH_DENSE_KEYS=1: resident dense keys)
//!
//! First table: one input rotated by 31 steps, as the decode's plaintext products take their baby steps, outputs in scattered slots: device
//! `--stress R` adds: each table's outputs from R more runs, each compared on the device with the first (whose words agree with the single
//! rotations'; `--hashes 1` prints and `--ref FILE` checks their hash against a run with plain settings), every second run on an idle card.
//!
//! ms (median of 9), and whether the outputs' words agree. Second table: 2 and 4 independent inputs at one level rotated by one step (what PC_PULL_KS
//! joins: conjugations cost the same), one by one and together.
use pc_core::keys::SecretKey;
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Device, Event};
use pc_gpu::keygen::{test_prng, KeyGen};
use pc_gpu::keys::{DevSecret, KeySet, KeySetSpec, KskLayout, RotSpec};
use pc_gpu::ks::{KeyGroup, KsKeyRef, KsPlans, KsWork, KskSource};
use pc_gpu::rotate::{self, KsCfg};
use pc_gpu::{Context, Ct, CtPool, Executor, MemCfg, MemPlan, PoolClass};
use pc_shadow::{BtsConfig, CtMeta, Quirks, Shadow, ShadowConfig};
use std::process::ExitCode;
use std::sync::Arc;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// Steps of a giant-step product's hoisted baby rotations.
const STEPS: usize = 31;

fn uniform(primes: &[u64], n: usize, seed: u64) -> Vec<W> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..2 * primes.len() * n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x as u128 * primes[(i / n) % primes.len()] as u128) >> 64) as W
        })
        .collect()
}

fn rows(ex: &Executor<'_, W>, x: &Ct<'_, W>, top: usize) -> Res<Vec<W>> {
    let lay = x.buf.lay;
    let mut out = vec![];
    for part in 0..2 {
        out.extend(x.buf.buf.download_range(&ex.compute, part * lay.poly_words(), (top + 1) * lay.n)?);
    }
    Ok(out)
}

fn run(args: &[String]) -> Res<()> {
    let (mut reps, mut stress, mut hashes, mut refhash) = (20usize, 0usize, false, None);
    for a in args.chunks(2) {
        match a {
            [a, v] if a == "--reps" => reps = v.parse()?,
            [a, v] if a == "--stress" => stress = v.parse()?,
            [a, v] if a == "--hashes" => hashes = v == "1",
            [a, v] if a == "--ref" => refhash = Some(crate::stress::read_ref(v)?),
            _ => return Err("usage: pc-bench grid [--reps 20] [--stress 0] [--hashes 1] [--ref file]".into()),
        }
    }
    let mut bad = 0usize;
    let name = std::env::var("PC_BENCH_CHAIN").unwrap_or_else(|_| "n32sph".into());
    let (name, dense) = (name.as_str(), std::env::var("PC_BENCH_DENSE_KEYS").is_ok_and(|v| v == "1"));
    let dev = Device::open()?;
    let chain = Chain::generate(&ChainSpec::preset(name)?)?;
    let (n, primes, kmax) = (chain.n, chain.primes(), 8);
    let steps: Vec<i64> = (1..=STEPS as i64).map(|j| 64 * j).collect();
    let spec = KeySetSpec { relin: false, conj: false, rots: steps.iter().map(|&s| RotSpec { step: s, q_top: None }).collect(), encaps: false, lean: None };
    let layout = if dense { KskLayout::Dense } else { KskLayout::packed_for::<W>(&chain)? };
    let shapes: Vec<_> = spec.keys(&chain)?.into_iter().map(|(_, s)| s).collect();
    let cfg = MemCfg { k_max: kmax, pool: vec![PoolClass { k: 1, count: 2 * STEPS + 8 }, PoolClass { k: 4, count: 2 }], events: 16, scratch_cts: 2 };
    let mut plan = MemPlan::build::<W, M>(&chain, cfg)?;
    let lay = plan.lay;
    plan.reserve("ks.plans", KsPlans::bytes::<W>(&chain, kmax)?);
    plan.reserve("keys", spec.bytes::<W>(&chain, layout)?);
    plan.reserve("keygen", KeyGen::<W>::bytes(&lay, &shapes));
    plan.reserve("secret", DevSecret::<W>::bytes(&lay));
    plan.reserve("ks.regen_a", KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    plan.reserve("ks.groups", 2 * KeyGroup::bytes(STEPS, true));
    plan.reserve("diff.count", pc_gpu::ops::DiffCount::bytes(lay.rows(), 2 * crate::stress::SLOTS));
    let arena = plan.allocate(&dev)?;
    let mut ex = Executor::<W>::new(&dev, &arena, &plan)?;
    ex.ks.carve_regen(&arena, &lay)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &plan)?;
    let pool = CtPool::<W>::new(&arena, &plan)?;
    let kp = KsPlans::new(&arena, &ex.compute, &ctx, kmax)?;
    let mut keys = KeySet::<W>::carve(&arena, &chain, &spec, layout)?;
    let mut prng = test_prng(0x6e1d);
    let sk = SecretKey::sample(&mut prng, n)?;
    let mut sec = DevSecret::<W>::carve(&arena, lay)?;
    sec.load(&ctx, &ex.compute, &sk)?;
    KeyGen::<W>::new(&arena, &ex.compute, &chain, &shapes)?.generate_set(&ctx, &mut ex, &sec, &mut keys, &mut prng)?;
    let refs: Vec<&dyn KsKeyRef> = steps.iter().map(|&s| keys.rot(s).map(|k| k as &dyn KsKeyRef)).collect::<Result<_, _>>()?;
    let group = KeyGroup::new(&arena, &ex.compute, n, &refs, ex.ks.stage_ptrs())?;
    let mut diff = pc_gpu::ops::DiffCount::new(&arena, lay.rows(), 2 * crate::stress::SLOTS)?;
    ex.compute.sync()?;
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let kc = KsCfg { plans: &kp, source: if dense { KskSource::Cached } else { KskSource::Regen } };
    let meta = |level: u32| CtMeta { level, deg: 1, nf: 1.0, slots: (n / 2) as u32, tag: Default::default() };
    let (e0, e1) = (Event::timing(&dev)?, Event::timing(&dev)?);
    println!("| limbs | 31 single rotations | grid | grid grouped | saved ms | words |");
    println!("|---|---|---|---|---|---|");
    for (level, top) in (0..=60).filter_map(|l| chain.top_at(l).map(|t| (l, t))).filter(|&(_, t)| [5, 7, 8, 10, 22, 26].contains(&t)) {
        let mut x = pool.acquire(1, meta(level))?;
        x.get_mut().ok_or("shared")?.buf.buf.upload_at(&ex.compute, 0, &uniform(&primes, n, 0x61 + level as u64))?;
        let mut outs: Vec<_> = (0..STEPS).map(|_| pool.acquire(1, meta(level))).collect::<Result<_, _>>()?;
        outs.sort_by_key(|x| (x.buf.buf.dptr() as usize / 4096).wrapping_mul(0x9E37_79B1) % 1009);
        let mut ms = [0f64; 3];
        let mut words: Vec<Vec<W>> = vec![];
        for (i, ms) in ms.iter_mut().enumerate() {
            rotate::force_grid_group(Some(i == 2));
            let mut refs: Vec<(usize, usize, &mut Ct<'_, W>)> = outs.iter_mut().enumerate().map(|(s, o)| Ok((0, s, o.get_mut().ok_or("shared")?))).collect::<Res<_>>()?;
            let mut v = vec![];
            for _ in 0..10 {
                e0.record(&ex.compute)?;
                for _ in 0..reps {
                    if i == 0 {
                        for (_, s, o) in refs.iter_mut() {
                            rotate::rotate(&ctx, &mut ex, kc, &sh, &group, &x, steps[*s], o)?;
                        }
                    } else {
                        rotate::rotate_grid(&ctx, &mut ex, kc, &sh, &group, &[&*x], None, true, &steps, &mut refs)?;
                    }
                }
                e1.record(&ex.compute)?;
                e1.sync()?;
                v.push(e0.elapsed_ms(&e1)? as f64 / reps as f64);
            }
            v.remove(0);
            v.sort_by(|a, b| a.total_cmp(b));
            *ms = v[4];
            drop(refs);
            let mut w = vec![];
            for o in &outs {
                w.extend(rows(&ex, o, top)?);
            }
            words.push(w);
        }
        rotate::force_grid_group(None);
        let same = words[0] == words[1] && words[0] == words[2];
        println!("| {} | {:.3} | {:.3} | {:.3} | {:.3} | {} |", top + 1, ms[0], ms[1], ms[2], ms[1] - ms[2], if same { "same" } else { "DIFFER" });
        if !same {
            return Err(format!("{} limbs: words differ", top + 1).into());
        }
        // FNV-1a of the outputs in the steps' order
        let h = words[0].iter().fold(0xcbf29ce484222325u64, |f, &w| (f ^ w as u64).wrapping_mul(0x100000001b3));
        let key = format!("{name}.grid.{}", top + 1);
        if hashes {
            println!("ref {key} {h:016x}");
        }
        if refhash.as_ref().is_some_and(|r| r.get(&key) != Some(&h)) {
            return Err(format!("{key}: not the plain run's words").into());
        }
        if stress > 0 {
            let want: Vec<_> = (0..STEPS)
                .map(|i| -> Res<_> {
                    let mut w = pool.acquire(1, meta(level))?;
                    w.get_mut().ok_or("shared")?.buf.buf.copy_from(&ex.compute, &outs[i].buf.buf, lay.ct_words())?;
                    Ok(w)
                })
                .collect::<Res<_>>()?;
            // another input's rotation before every run: no digit left in the workspace is a right one
            let (mut other, mut spare) = (pool.acquire(1, meta(level))?, pool.acquire(1, meta(level))?);
            other.get_mut().ok_or("shared")?.buf.buf.upload_at(&ex.compute, 0, &uniform(&primes, n, 0x171 + level as u64))?;
            for (form, group_on) in [("grid", false), ("grid grouped", true)] {
                rotate::force_grid_group(Some(group_on));
                let mut t = crate::stress::Tally::default();
                let mut r = 0;
                while r < stress {
                    // one run: 31 outputs, a pair of slots each
                    diff.clear(&ex.compute)?;
                    rotate::rotate(&ctx, &mut ex, kc, &sh, &group, &other, steps[0], spare.get_mut().ok_or("shared")?)?;
                    if r % 2 == 0 {
                        ex.sync_compute()?;
                    }
                    let mut refs: Vec<(usize, usize, &mut Ct<'_, W>)> = outs.iter_mut().enumerate().map(|(s, o)| Ok((0, s, o.get_mut().ok_or("shared")?))).collect::<Res<_>>()?;
                    rotate::rotate_grid(&ctx, &mut ex, kc, &sh, &group, &[&*x], None, true, &steps, &mut refs)?;
                    drop(refs);
                    for i in 0..STEPS {
                        for j in 0..2 {
                            diff.check(&ctx, &ex.compute, &outs[i], &want[i], top, 2 * i + j)?;
                        }
                    }
                    t.take(&format!("{key} {form}, output number"), &diff, &ex.compute, top, STEPS)?;
                    r += 1;
                }
                println!("[stress] {key} {form}: {} of {} outputs wrong ({} changed after the first look)", t.wrong, t.runs, t.moved);
                bad += t.wrong;
            }
        }
    }
    println!("| limbs | inputs | one by one | together | saved ms | words |");
    println!("|---|---|---|---|---|---|");
    for (level, top) in (0..=60).filter_map(|l| chain.top_at(l).map(|t| (l, t))).filter(|&(_, t)| [5, 8, 10, 14, 24].contains(&t)) {
        let mut xs: Vec<_> = (0..4).map(|_| pool.acquire(1, meta(level))).collect::<Result<_, _>>()?;
        for (c, x) in xs.iter_mut().enumerate() {
            x.get_mut().ok_or("shared")?.buf.buf.upload_at(&ex.compute, 0, &uniform(&primes, n, 0x71 + c as u64))?;
        }
        let mut gather = pool.acquire(4, meta(level))?;
        let mut outs: Vec<_> = (0..4).map(|_| pool.acquire(1, meta(level))).collect::<Result<_, _>>()?;
        rotate::force_grid_group(Some(true));
        for k in [2usize, 4] {
            let (mut ms, mut words) = ([0f64; 2], vec![]);
            for (i, ms) in ms.iter_mut().enumerate() {
                let xr: Vec<&Ct<'_, W>> = xs[..k].iter().map(|x| &**x).collect();
                let mut refs: Vec<(usize, usize, &mut Ct<'_, W>)> = outs[..k].iter_mut().enumerate().map(|(c, o)| Ok((c, 0, o.get_mut().ok_or("shared")?))).collect::<Res<_>>()?;
                let g = gather.get_mut().ok_or("shared")?;
                let mut v = vec![];
                for _ in 0..10 {
                    e0.record(&ex.compute)?;
                    for _ in 0..reps {
                        if i == 0 {
                            for (c, _, o) in refs.iter_mut() {
                                rotate::rotate(&ctx, &mut ex, kc, &sh, &group, xr[*c], steps[0], o)?;
                            }
                        } else {
                            rotate::rotate_grid(&ctx, &mut ex, kc, &sh, &group, &xr, Some(&mut *g), true, &steps[..1], &mut refs)?;
                        }
                    }
                    e1.record(&ex.compute)?;
                    e1.sync()?;
                    v.push(e0.elapsed_ms(&e1)? as f64 / reps as f64);
                }
                v.remove(0);
                v.sort_by(|a, b| a.total_cmp(b));
                *ms = v[4];
                drop(refs);
                let mut w = vec![];
                for o in &outs[..k] {
                    w.extend(rows(&ex, o, top)?);
                }
                words.push(w);
            }
            println!("| {} | {k} | {:.3} | {:.3} | {:.3} | {} |", top + 1, ms[0], ms[1], ms[0] - ms[1], if words[0] == words[1] { "same" } else { "DIFFER" });
            if words[0] != words[1] {
                return Err(format!("{} limbs, {k} inputs: words differ", top + 1).into());
            }
        }
        rotate::force_grid_group(None);
    }
    if bad > 0 {
        return Err(format!("{bad} wrong outputs").into());
    }
    Ok(())
}

pub fn cmd(args: &[String]) -> ExitCode {
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("pc-bench grid: {e}");
            ExitCode::FAILURE
        }
    }
}
