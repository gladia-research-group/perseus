//! K-batched fused relinearization-rescales (`Ops::mult_rescale` on gathered operands, the replay's product unit of a
//! `MultRescale` batch), GPU (run through tools/gpu.sh, `--ignored --test-threads=1`), on the n32sph chain:
//! - every product of a K-batch (K = 2, 3, 4, 7, 8) of distinct operands is its single product word for word, at a
//!   single-prime top and at a pair top;
//! - device ms of a K-batch against K single products and against batches of at most 4 (what pulling the siblings
//!   of one activation's chains together saves, and whether one batch of 7 beats 4 + 3).
use pc_core::keys::SecretKey;
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Device, Event};
use pc_gpu::keygen::{test_prng, KeyGen};
use pc_gpu::keys::{DevSecret, KeySet, KeySetSpec, KskLayout};
use pc_gpu::ks::{KeyGroup, KsKeyRef, KsPlans, KsWork, KskSource};
use pc_gpu::ops::{Ops, OpsCfg};
use pc_gpu::relin::RelinRescaler;
use pc_gpu::rotate::KsCfg;
use pc_gpu::{Context, Ct, CtPool, Executor, MemCfg, MemPlan, PoolClass};
use pc_shadow::{BtsConfig, CtMeta, Quirks, Shadow, ShadowConfig};
use std::sync::Arc;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Uniform rows `[unit][prime id][N]` below each prime.
fn uniform(units: usize, primes: &[u64], n: usize, seed: u64) -> Vec<W> {
    let rows = primes.len();
    let mut x = seed | 1;
    let mut v = vec![0 as W; units * rows * n];
    for (i, w) in v.iter_mut().enumerate() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *w = ((x as u128 * primes[(i / n) % rows] as u128) >> 64) as W;
    }
    v
}

/// Q rows 0..=top of both parts of ciphertext `c` of `x`.
fn rows(ex: &Executor<'_, W>, x: &Ct<'_, W>, c: usize, top: usize) -> Res<Vec<W>> {
    let lay = x.buf.lay;
    let mut out = Vec::with_capacity(2 * (top + 1) * lay.n);
    for part in 0..2 {
        out.extend(x.buf.buf.download_range(&ex.compute, c * lay.ct_words() + part * lay.poly_words(), (top + 1) * lay.n)?);
    }
    Ok(out)
}

/// Median of 5 batches of `reps` runs of `f`, ms per run (device time on the compute lane).
fn time<'a>(dev: &Device, ex: &mut Executor<'a, W>, reps: usize, mut f: impl FnMut(&mut Executor<'a, W>) -> Res<()>) -> Res<f64> {
    f(ex)?;
    ex.compute.sync()?;
    let mut v = Vec::new();
    for _ in 0..5 {
        let (a, b) = (Event::timing(dev)?, Event::timing(dev)?);
        a.record(&ex.compute)?;
        for _ in 0..reps {
            f(ex)?;
        }
        b.record(&ex.compute)?;
        b.sync()?;
        v.push(a.elapsed_ms(&b)? as f64 / reps as f64);
    }
    v.sort_by(|x, y| x.total_cmp(y));
    Ok(v[2])
}

#[test]
#[ignore = "GPU: tools/gpu.sh <log> <relin_rescale_batch test binary> --ignored --test-threads=1"]
fn batched_mult_rescale() -> Res<()> {
    let dev = Device::open()?;
    let chain = Chain::generate(&ChainSpec::n32sph())?;
    let (n, nq, primes) = (chain.n, chain.q.len(), chain.primes());
    let kmax = 8;
    let spec = KeySetSpec { relin: true, conj: false, rots: vec![], encaps: false, lean: None };
    let packed = KskLayout::packed_for::<W>(&chain)?;
    let shapes: Vec<_> = spec.keys(&chain)?.into_iter().map(|(_, s)| s).collect();
    let cfg = MemCfg { k_max: kmax, pool: vec![PoolClass { k: 1, count: 3 * kmax + 4 }, PoolClass { k: kmax, count: 4 }, PoolClass { k: 4, count: 2 }, PoolClass { k: 3, count: 2 }], events: 16, scratch_cts: 2 };
    let mut plan = MemPlan::build::<W, M>(&chain, cfg)?;
    let lay = plan.lay;
    plan.reserve("ks.plans", KsPlans::bytes::<W>(&chain, kmax)?);
    plan.reserve("keys", spec.bytes::<W>(&chain, packed)?);
    plan.reserve("keygen", KeyGen::<W>::bytes(&lay, &shapes));
    plan.reserve("secret", DevSecret::<W>::bytes(&lay));
    plan.reserve("ks.regen_a", KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    plan.reserve("ks.groups", 2 * KeyGroup::bytes(64, true));
    plan.reserve("relin.rr", RelinRescaler::<W>::bytes(&chain, &lay, kmax)?);
    let ocfg = OpsCfg::default();
    Ops::<W>::reserve(&mut plan, &ocfg);
    let arena = plan.allocate(&dev)?;
    let mut ex = Executor::<W>::new(&dev, &arena, &plan)?;
    ex.ks.carve_regen(&arena, &lay)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &plan)?;
    let pool = CtPool::<W>::new(&arena, &plan)?;
    let kp = KsPlans::new(&arena, &ex.compute, &ctx, kmax)?;
    let mut keys = KeySet::<W>::carve(&arena, &chain, &spec, packed)?;
    {
        let mut prng = test_prng(0x7e);
        let sk = SecretKey::sample(&mut prng, n)?;
        let mut sec = DevSecret::<W>::carve(&arena, lay)?;
        sec.load(&ctx, &ex.compute, &sk)?;
        let mut kg = KeyGen::<W>::new(&arena, &ex.compute, &chain, &shapes)?;
        kg.generate_set(&ctx, &mut ex, &sec, &mut keys, &mut prng)?;
    }
    let g_relin = KeyGroup::new(&arena, &ex.compute, n, &[keys.relin()? as &dyn KsKeyRef], ex.ks.stage_ptrs())?;
    let mut ops = Ops::new(&arena, &dev, &ex.compute, &ctx, ocfg)?;
    ops.rr = Some(RelinRescaler::new(&arena, &ex.compute, &ctx, kmax)?);
    ex.compute.sync()?;
    arena.freeze();
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let kc = KsCfg { plans: &kp, source: KskSource::Regen };
    // the served tops: the lowest single-prime one (the activations' products) and the lowest pair one
    let rr = ops.rr.as_ref().ok_or("tables")?;
    let served: Vec<usize> = (3..nq).filter(|&t| rr.serves(t, kmax)).collect();
    let single = served.iter().copied().find(|&t| chain.drop_at(t) == Some(1));
    let pair = served.iter().copied().find(|&t| chain.drop_at(t) == Some(2));
    let tops: Vec<usize> = single.into_iter().chain(pair).collect();
    println!("[rr] served tops {served:?}; testing {tops:?}");
    assert!(!tops.is_empty());
    let mut bad_all = 0;
    for &top in &tops {
        let level = pc_shadow::meta::level_from_top_limb(ctx.shape, top as u32)?;
        let meta = CtMeta { level, deg: 1, nf: ctx.scale.sf(top as i32)?, slots: (n / 2) as u32, tag: Default::default() };
        // 2 kmax distinct operands: member c multiplies xs[c] by xs[kmax + c]
        let mut xs: Vec<_> = (0..2 * kmax).map(|_| pool.acquire(1, meta)).collect::<Result<_, _>>()?;
        for (c, x) in xs.iter_mut().enumerate() {
            let v = uniform(2, &primes, n, 0xA11 + 131 * top as u64 + 7 * c as u64);
            x.get_mut().ok_or("shared")?.buf.buf.upload_at(&ex.compute, 0, &v)?;
        }
        // the single products
        let mut singles: Vec<Vec<W>> = Vec::new();
        let mut out_top = 0;
        {
            let mut w = pool.acquire(1, meta)?;
            for c in 0..kmax {
                let wm = w.get_mut().ok_or("shared")?;
                wm.meta = meta;
                ops.mult_rescale(&ctx, &mut ex, kc, &sh, &g_relin, wm, Some(&*xs[c]), Some(&*xs[kmax + c]), false)?;
                out_top = pc_shadow::meta::top_limb(ctx.shape, wm.meta.level)? as usize;
                singles.push(rows(&ex, wm, 0, out_top)?);
            }
        }
        // gathered K-batches: K members in one buffer, each equal to its single product
        let mut ga = pool.acquire(kmax, meta)?;
        let mut gb = pool.acquire(kmax, meta)?;
        let mut o = pool.acquire(kmax, meta)?;
        for &k in &[2usize, 3, 4, 7, 8] {
            for c in 0..k {
                pc_gpu::bts::batch::put(&ctx, &ex.compute, ga.get_mut().ok_or("shared")?, c, &xs[c])?;
                pc_gpu::bts::batch::put(&ctx, &ex.compute, gb.get_mut().ok_or("shared")?, c, &xs[kmax + c])?;
            }
            for g in [&mut ga, &mut gb] {
                let g = g.get_mut().ok_or("shared")?;
                g.buf.k = k;
                g.meta = meta;
            }
            let om = o.get_mut().ok_or("shared")?;
            om.buf.k = k;
            om.meta = meta;
            ops.mult_rescale(&ctx, &mut ex, kc, &sh, &g_relin, om, Some(&*ga), Some(&*gb), false)?;
            let mut bad = 0;
            for (c, s) in singles.iter().enumerate().take(k) {
                if rows(&ex, om, c, out_top)? != *s {
                    bad += 1;
                }
            }
            println!("[rr] top {top} (level {level}): K = {k} batch: {bad} of {k} products differ from the single products");
            bad_all += bad;
        }
        // device ms: K singles, one K-batch, batches of at most 4 (K = 7: 4 + 3)
        let mut w = pool.acquire(1, meta)?;
        for &k in &[4usize, 7, 8] {
            let ms1 = {
                let wm = w.get_mut().ok_or("shared")?;
                time(&dev, &mut ex, 10, |ex| {
                    for c in 0..k {
                        wm.meta = meta;
                        ops.mult_rescale(&ctx, ex, kc, &sh, &g_relin, wm, Some(&*xs[c]), Some(&*xs[kmax + c]), false)?;
                    }
                    Ok(())
                })?
            };
            let batch = |k: usize, ex: &mut Executor<'_, W>, ops: &mut Ops<'_, W>, ga: &mut Ct<'_, W>, gb: &mut Ct<'_, W>, om: &mut Ct<'_, W>| -> Res<()> {
                (ga.buf.k, gb.buf.k) = (k, k);
                (ga.meta, gb.meta) = (meta, meta);
                om.buf.k = k;
                om.meta = meta;
                ops.mult_rescale(&ctx, ex, kc, &sh, &g_relin, om, Some(&*ga), Some(&*gb), false)?;
                Ok(())
            };
            let (gam, gbm, om) = (ga.get_mut().ok_or("shared")?, gb.get_mut().ok_or("shared")?, o.get_mut().ok_or("shared")?);
            let msk = time(&dev, &mut ex, 10, |ex| batch(k, ex, &mut ops, gam, gbm, om))?;
            let ms4 = time(&dev, &mut ex, 10, |ex| {
                let mut c = 0;
                while c < k {
                    batch((k - c).min(4), ex, &mut ops, gam, gbm, om)?;
                    c += 4;
                }
                Ok(())
            })?;
            println!("[rr] top {top}: {k} products: {k} singles {ms1:.3} ms, one K = {k} batch {msk:.3} ms, batches of <= 4 {ms4:.3} ms");
        }
    }
    assert_eq!(bad_all, 0);
    Ok(())
}
