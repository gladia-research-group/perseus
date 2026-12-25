//! Rotation grids whose outputs share one forward transform (`PC_GRID_GROUP`: `ks::moddown_conv_each`, `NttArgs::eouts`):
//! every output against the grid without it and against the plain rotation, word for word with the same metadata: 1, 2 and 4
//! inputs, 31 steps and fewer, outputs in consecutive and in scattered slots, a repeated (input, step) pair (its chunk runs the
//! old way), packed and dense keys, 5 levels. Runs on the host device (`PERSEUS_DEVICE=cpu`) or a GPU.
use pc_core::keys::SecretKey;
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Device};
use pc_gpu::keygen::{test_prng, KeyGen};
use pc_gpu::keys::{DevSecret, KeySet, KeySetSpec, KskLayout, RotSpec};
use pc_gpu::ks::{KeyGroup, KsKeyRef, KsPlans, KsWork, KskSource};
use pc_gpu::rotate::{self, KsCfg};
use pc_gpu::{Context, Ct, CtPool, Executor, MemCfg, MemPlan, PoolClass};
use pc_shadow::{BtsConfig, CtMeta, Quirks, Shadow, ShadowConfig};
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

fn run(name: &str, dense: bool) -> Res<()> {
    let dev = Device::open()?;
    let chain = Chain::generate(&ChainSpec::preset(name)?)?;
    let (n, primes, kmax) = (chain.n, chain.primes(), 8);
    let steps: Vec<i64> = (1..=STEPS as i64).map(|j| 64 * j).collect();
    let spec = KeySetSpec { relin: false, conj: true, rots: steps.iter().map(|&s| RotSpec { step: s, q_top: None }).collect(), encaps: false, lean: None };
    let layout = if dense { KskLayout::Dense } else { KskLayout::packed_for::<W>(&chain)? };
    let shapes: Vec<_> = spec.keys(&chain)?.into_iter().map(|(_, s)| s).collect();
    let cfg = MemCfg { k_max: kmax, pool: vec![PoolClass { k: 1, count: 2 * STEPS + 8 }, PoolClass { k: 4, count: 1 }], events: 16, scratch_cts: 2 };
    let mut plan = MemPlan::build::<W, M>(&chain, cfg)?;
    let lay = plan.lay;
    plan.reserve("ks.plans", KsPlans::bytes::<W>(&chain, kmax)?);
    plan.reserve("keys", spec.bytes::<W>(&chain, layout)?);
    plan.reserve("keygen", KeyGen::<W>::bytes(&lay, &shapes));
    plan.reserve("secret", DevSecret::<W>::bytes(&lay));
    plan.reserve("ks.regen_a", KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    plan.reserve("ks.groups", 2 * KeyGroup::bytes(STEPS, true) + KeyGroup::bytes(1, true));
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
    let conj = KeyGroup::new(&arena, &ex.compute, n, &[keys.conj()? as &dyn KsKeyRef], ex.ks.stage_ptrs())?;
    ex.compute.sync()?;
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let kc = KsCfg { plans: &kp, source: if dense { KskSource::Cached } else { KskSource::Regen } };
    let meta = |level: u32| CtMeta { level, deg: 1, nf: 1.0, slots: (n / 2) as u32, tag: Default::default() };
    let levels: Vec<(u32, usize)> = (0..=60)
        .filter_map(|l| chain.top_at(l).map(|t| (l, t)))
        .filter(|(_, t)| [5, 7, 8, 10, 26].contains(t))
        .collect();
    assert!(levels.len() == 5, "{name}: {levels:?}");
    let lv0 = levels[0].0;
    let mut xs: Vec<_> = (0..4).map(|_| pool.acquire(1, meta(lv0))).collect::<Result<_, _>>()?;
    for (c, x) in xs.iter_mut().enumerate() {
        x.get_mut().ok_or("shared")?.buf.buf.upload_at(&ex.compute, 0, &uniform(&primes, n, 0x61 + c as u64))?;
    }
    let mut gather = pool.acquire(4, meta(lv0))?;
    let mut one = pool.acquire(1, meta(lv0))?;
    let mut want: Vec<_> = (0..STEPS).map(|_| pool.acquire(1, meta(lv0))).collect::<Result<_, _>>()?;
    let mut got: Vec<_> = (0..STEPS).map(|_| pool.acquire(1, meta(lv0))).collect::<Result<_, _>>()?;
    for &(level, top) in &levels {
        for x in xs.iter_mut() {
            x.get_mut().ok_or("shared")?.meta = meta(level);
        }
        // conjugations of 2 and 4 inputs in one launch each (`rotate::CONJ`), against one by one
        for k in [2usize, 4] {
            for on in [false, true] {
                rotate::force_grid_group(Some(on));
                let xr: Vec<&Ct<'_, W>> = xs[..k].iter().map(|x| &**x).collect();
                let mut refs: Vec<(usize, usize, &mut Ct<'_, W>)> = got[..k].iter_mut().enumerate().map(|(c, o)| Ok((c, 0, o.get_mut().ok_or("shared")?))).collect::<Res<_>>()?;
                rotate::rotate_grid(&ctx, &mut ex, kc, &sh, &conj, &xr, Some(gather.get_mut().ok_or("shared")?), true, &[rotate::CONJ], &mut refs)?;
                for c in 0..k {
                    let o = one.get_mut().ok_or("shared")?;
                    rotate::conjugate(&ctx, &mut ex, kc, &sh, &conj, &xs[c], o)?;
                    assert!(rows(&ex, &got[c], top)? == rows(&ex, o, top)? && got[c].meta == o.meta, "{name} level {level}: conjugation {c} of {k}");
                }
            }
        }
        // (inputs, steps, the last output repeats the first pair, outputs scattered)
        for (k, ns, dup, scattered) in [(1usize, STEPS, false, true), (1, 8, false, false), (1, 7, true, true), (2, 9, false, true), (4, 7, false, true)] {
            let mut pairs: Vec<(usize, usize)> = (0..ns).flat_map(|s| (0..k).map(move |c| (c, s))).collect();
            if dup {
                pairs.push((0, 0));
            }
            for v in [&mut want, &mut got] {
                v.sort_by_key(|x| {
                    let a = x.buf.buf.dptr() as usize;
                    if scattered { (a / 4096).wrapping_mul(0x9E37_79B1) % 1009 } else { a }
                });
            }
            let mut ran = [0u64; 2];
            for (i, outs) in [&mut want, &mut got].into_iter().enumerate() {
                rotate::force_grid_group(Some(i == 1));
                let before = rotate::grid_grouped();
                let xr: Vec<&Ct<'_, W>> = xs[..k].iter().map(|x| &**x).collect();
                let mut refs: Vec<(usize, usize, &mut Ct<'_, W>)> = pairs.iter().zip(outs.iter_mut()).map(|(&(c, s), o)| Ok((c, s, o.get_mut().ok_or("shared")?))).collect::<Res<_>>()?;
                let g = gather.get_mut().ok_or("shared")?;
                rotate::rotate_grid(&ctx, &mut ex, kc, &sh, &group, &xr, if k > 1 { Some(g) } else { None }, true, &steps[..ns], &mut refs)?;
                ran[i] = rotate::grid_grouped() - before;
            }
            rotate::force_grid_group(None);
            // every chunk of two or more ciphertexts, but the one with the repeated pair
            let per = kmax / k;
            let share: usize = (0..ns).step_by(per).filter(|&a| k * per.min(ns - a) > 1 && !(dup && a == 0)).map(|a| k * per.min(ns - a)).sum();
            assert_eq!(ran, [0, share as u64], "{name} level {level}: {k} inputs x {ns} steps");
            for (j, &(c, s)) in pairs.iter().enumerate() {
                let g = rows(&ex, &got[j], top)?;
                assert!(g == rows(&ex, &want[j], top)? && got[j].meta == want[j].meta, "{name} level {level}: {k} x {ns}, output {j} differs from the ungrouped grid");
                if j % 5 == 0 {
                    let o = one.get_mut().ok_or("shared")?;
                    rotate::rotate(&ctx, &mut ex, kc, &sh, &group, &xs[c], steps[s], o)?;
                    assert!(g == rows(&ex, o, top)?, "{name} level {level}: {k} x {ns}, output {j} differs from the plain rotation");
                }
            }
        }
    }
    println!("[grid] {name} {}: {} levels, all words equal", if dense { "dense" } else { "packed" }, levels.len());
    Ok(())
}

#[test]
fn words() -> Res<()> {
    run("n32sph", false)?;
    run("n32sph", true)
}
