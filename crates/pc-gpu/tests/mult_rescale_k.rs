//! `Ops::mult_rescale` over K ciphertexts (the replay's product unit), GPU (tools/gpu.sh <log> <this binary>
//! --ignored --test-threads=1 --nocapture): K = 2, 3, 4 products `x * y_c` with one shared first operand, gathered,
//! multiplied in one launch set and scattered, each word for word the single product; and the device ms of 8 products
//! one by one, against two launch sets of 4 with their gather and scatter copies and without them.
use pc_core::keys::SecretKey;
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Device, Event};
use pc_gpu::bts::batch;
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
const K: usize = 4;

/// Uniform rows `[part][prime id][N]` below each prime.
fn uniform(primes: &[u64], n: usize, seed: u64) -> Vec<W> {
    let mut x = seed | 1;
    (0..2 * primes.len() * n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x as u128 * primes[(i / n) % primes.len()] as u128) >> 64) as W
        })
        .collect()
}

/// Median of 5 batches of `reps` runs of `f`, ms per run.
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

/// Q rows 0..=top of both parts of a single ciphertext.
fn rows(ex: &Executor<'_, W>, x: &Ct<'_, W>, top: usize) -> Res<Vec<W>> {
    let lay = x.buf.lay;
    let mut out = vec![];
    for part in 0..2 {
        out.extend(x.buf.buf.download_range(&ex.compute, part * lay.poly_words(), (top + 1) * lay.n)?);
    }
    Ok(out)
}

#[test]
#[ignore = "GPU: tools/gpu.sh <log> <mult_rescale_k test binary> --ignored --test-threads=1 --nocapture"]
fn products_of_k_are_the_single_products() -> Res<()> {
    let dev = Device::open()?;
    let chain = Chain::generate(&ChainSpec::n32())?;
    let (n, nq, primes) = (chain.n, chain.q.len(), chain.primes());
    let spec = KeySetSpec { relin: true, conj: false, rots: vec![], encaps: false, lean: None };
    let packed = KskLayout::packed_for::<W>(&chain)?;
    let shapes: Vec<_> = spec.keys(&chain)?.into_iter().map(|(_, s)| s).collect();
    let cfg = MemCfg { k_max: K, pool: vec![PoolClass { k: 1, count: 24 }, PoolClass { k: K, count: 4 }], events: 16, scratch_cts: 2 };
    let mut plan = MemPlan::build::<W, M>(&chain, cfg)?;
    let lay = plan.lay;
    Ops::<W>::reserve(&mut plan, &OpsCfg::default());
    plan.reserve("relin.rr", RelinRescaler::<W>::bytes(&chain, &lay, K)?);
    plan.reserve("ks.plans", KsPlans::bytes::<W>(&chain, K)?);
    plan.reserve("keys", spec.bytes::<W>(&chain, packed)?);
    plan.reserve("keygen", KeyGen::<W>::bytes(&lay, &shapes));
    plan.reserve("secret", DevSecret::<W>::bytes(&lay));
    plan.reserve("ks.regen_a", KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    plan.reserve("ks.groups", 2 * KeyGroup::bytes(64, true));
    let arena = plan.allocate(&dev)?;
    let mut ex = Executor::<W>::new(&dev, &arena, &plan)?;
    ex.ks.carve_regen(&arena, &lay)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &plan)?;
    let pool = CtPool::<W>::new(&arena, &plan)?;
    let kp = KsPlans::new(&arena, &ex.compute, &ctx, K)?;
    let mut ops = Ops::<W>::new(&arena, &dev, &ex.compute, &ctx, OpsCfg::default())?;
    ops.rr = Some(RelinRescaler::new(&arena, &ex.compute, &ctx, K)?);
    let mut keys = KeySet::<W>::carve(&arena, &chain, &spec, packed)?;
    {
        let mut prng = test_prng(0x6d);
        let sk = SecretKey::sample(&mut prng, n)?;
        let mut sec = DevSecret::<W>::carve(&arena, lay)?;
        sec.load(&ctx, &ex.compute, &sk)?;
        let mut kg = KeyGen::<W>::new(&arena, &ex.compute, &chain, &shapes)?;
        kg.generate_set(&ctx, &mut ex, &sec, &mut keys, &mut prng)?;
    }
    let stage = ex.ks.stage_ptrs();
    let key = KeyGroup::new(&arena, &ex.compute, n, &[keys.relin()? as &dyn KsKeyRef], stage)?;
    ex.compute.sync()?;
    arena.freeze();
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let kc = KsCfg { plans: &kp, source: KskSource::Regen };

    for &level in &[28u32, 36, 44] {
        let m = CtMeta { level, deg: 1, nf: 1.0, slots: (n / 2) as u32, tag: Default::default() };
        let top = nq - 1 - level as usize;
        let mut x = pool.acquire(1, m)?;
        x.get_mut().ok_or("shared")?.buf.buf.upload_at(&ex.compute, 0, &uniform(&primes, n, 0xA0 + level as u64))?;
        let mut ys: Vec<_> = (0..8).map(|_| pool.acquire(1, m)).collect::<Result<_, _>>()?;
        for (c, y) in ys.iter_mut().enumerate() {
            y.get_mut().ok_or("shared")?.buf.buf.upload_at(&ex.compute, 0, &uniform(&primes, n, 0xB00 + 97 * level as u64 + c as u64))?;
        }
        let mut one: Vec<_> = (0..8).map(|_| pool.acquire(1, m)).collect::<Result<_, _>>()?;
        let mut got = pool.acquire(1, m)?;
        let (mut ga, mut gb, mut go) = (pool.acquire(K, m)?, pool.acquire(K, m)?, pool.acquire(K, m)?);
        let (ga, gb, go) = (ga.get_mut().ok_or("shared")?, gb.get_mut().ok_or("shared")?, go.get_mut().ok_or("shared")?);
        println!("[mult_rescale] level {level} (top {top}): fused tables {}", ops.rr.as_ref().is_some_and(|r| r.serves(top, K)));
        for dbl in [false, true] {
            for k in 2..=K {
                for c in 0..k {
                    batch::put(&ctx, &ex.compute, ga, c, &x)?;
                    batch::put(&ctx, &ex.compute, gb, c, &ys[c])?;
                }
                for g in [&mut *ga, &mut *gb, &mut *go] {
                    g.buf.k = k;
                    g.meta = m;
                }
                ops.mult_rescale(&ctx, &mut ex, kc, &sh, &key, go, Some(&*ga), Some(&*gb), dbl)?;
                let mut bad = 0;
                for c in 0..k {
                    let w = one[c].get_mut().ok_or("shared")?;
                    ops.mult_rescale(&ctx, &mut ex, kc, &sh, &key, w, Some(&*x), Some(&*ys[c]), dbl)?;
                    let g = got.get_mut().ok_or("shared")?;
                    batch::take(&ctx, &ex.compute, g, go, c, go.meta)?;
                    let t = nq - 1 - w.meta.level as usize;
                    if g.meta != w.meta || rows(&ex, g, t)? != rows(&ex, w, t)? {
                        bad += 1;
                    }
                }
                println!("[mult_rescale] level {level} dbl {dbl} K = {k}: {bad} of {k} products differ from the single ones");
                assert_eq!(bad, 0);
            }
        }
        let mut outs: Vec<&mut Ct<'_, W>> = one.iter_mut().map(|o| o.get_mut().ok_or("shared")).collect::<Result<_, _>>()?;
        let single = time(&dev, &mut ex, 10, |ex| {
            for (c, o) in outs.iter_mut().enumerate() {
                ops.mult_rescale(&ctx, ex, kc, &sh, &key, o, Some(&*x), Some(&*ys[c]), false)?;
            }
            Ok(())
        })?;
        let mut two_fours = |copies: bool| {
            time(&dev, &mut ex, 10, |ex| {
                for h in 0..2 {
                    if copies {
                        for c in 0..K {
                            batch::put(&ctx, &ex.compute, ga, c, &x)?;
                            batch::put(&ctx, &ex.compute, gb, c, &ys[h * K + c])?;
                        }
                    }
                    ops.mult_rescale(&ctx, ex, kc, &sh, &key, go, Some(&*ga), Some(&*gb), false)?;
                    if copies {
                        for c in 0..K {
                            batch::take(&ctx, &ex.compute, outs[h * K + c], go, c, go.meta)?;
                        }
                    }
                }
                Ok(())
            })
        };
        let (with, without) = (two_fours(true)?, two_fours(false)?);
        println!("[mult_rescale] level {level}: 8 products: one by one {single:.4} ms, 2 x K = 4 with all copies {with:.4} ms, without copies {without:.4} ms");
    }
    Ok(())
}
