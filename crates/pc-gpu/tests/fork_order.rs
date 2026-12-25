//! A rotation's Q-row dot is issued on `aux` behind an event of `compute` (`Executor::fork_aux`). Launched dependent there
//! (PC_TUNE_DOT_RUN = 2, PC_TUNE_DEP & 1) nothing CUDA documents makes it wait for the ModUp on `compute`, once that lets its
//! followers start early (PC_TUNE_PDL_MORE = 2). Host device: deferred streams on which a dependent launch passes the event
//! waits in front of it (`pc_hostrt::submit_dependent`) give the issue order's words with the forked dots fenced, and others
//! without. Single rotations and grouped keys, 3 levels, three orders.
use pc_core::keys::SecretKey;
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::Device;
use pc_gpu::keygen::{test_prng, KeyGen};
use pc_gpu::keys::{DevSecret, KeySet, KeySetSpec, KskLayout, RotSpec};
use pc_gpu::ks::{self, KeyGroup, KsKeyRef, KsPlans, KsWork, KskSource};
use pc_gpu::rotate::{self, KsCfg};
use pc_gpu::{Context, Ct, CtPool, Executor, MemCfg, MemPlan, PoolClass};
use pc_hostrt::{set_order, Order};
use pc_shadow::{BtsConfig, CtMeta, Quirks, Shadow, ShadowConfig};
use std::sync::Arc;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn rows(ex: &Executor<'_, W>, x: &Ct<'_, W>, top: usize) -> Res<Vec<W>> {
    let lay = x.buf.lay;
    let mut out = vec![];
    for part in 0..2 {
        out.extend(x.buf.buf.download_range(&ex.compute, part * lay.poly_words(), (top + 1) * lay.n)?);
    }
    Ok(out)
}

#[test]
fn forked_dots_wait_for_the_modup() -> Res<()> {
    let dev = Device::open()?;
    if !dev.is_host() {
        return Ok(()); // the stress mode of `pc-bench ops` is the card's test
    }
    let chain = Chain::generate(&ChainSpec::preset("n32a4")?)?;
    let n = chain.n;
    let steps = [1i64, 5];
    let spec = KeySetSpec { relin: false, conj: false, rots: steps.iter().map(|&s| RotSpec { step: s, q_top: None }).collect(), encaps: false, lean: None };
    let layout = KskLayout::Dense;
    let shapes: Vec<_> = spec.keys(&chain)?.into_iter().map(|(_, s)| s).collect();
    let mut plan = MemPlan::build::<W, M>(&chain, MemCfg { k_max: 2, pool: vec![PoolClass { k: 1, count: 4 }], events: 16, scratch_cts: 2 })?;
    let lay = plan.lay;
    plan.reserve("ks.plans", KsPlans::bytes::<W>(&chain, 2)?);
    plan.reserve("keys", spec.bytes::<W>(&chain, layout)?);
    plan.reserve("keygen", KeyGen::<W>::bytes(&lay, &shapes));
    plan.reserve("secret", DevSecret::<W>::bytes(&lay));
    plan.reserve("ks.regen_a", KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    plan.reserve("ks.groups", KeyGroup::bytes(2, true));
    let arena = plan.allocate(&dev)?;
    let mut ex = Executor::<W>::new(&dev, &arena, &plan)?;
    ex.ks.carve_regen(&arena, &lay)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &plan)?;
    let pool = CtPool::<W>::new(&arena, &plan)?;
    let kp = KsPlans::new(&arena, &ex.compute, &ctx, 2)?;
    let mut keys = KeySet::<W>::carve(&arena, &chain, &spec, layout)?;
    let mut prng = test_prng(0x6e1d);
    let mut sec = DevSecret::<W>::carve(&arena, lay)?;
    sec.load(&ctx, &ex.compute, &SecretKey::sample(&mut prng, n)?)?;
    KeyGen::<W>::new(&arena, &ex.compute, &chain, &shapes)?.generate_set(&ctx, &mut ex, &sec, &mut keys, &mut prng)?;
    let refs: Vec<&dyn KsKeyRef> = steps.iter().map(|&s| keys.rot(s).map(|k| k as &dyn KsKeyRef)).collect::<Result<_, _>>()?;
    let group = KeyGroup::new(&arena, &ex.compute, n, &refs, ex.ks.stage_ptrs())?;
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let kc = KsCfg { plans: &kp, source: KskSource::Cached };
    let meta = |level: u32| CtMeta { level, deg: 1, nf: 1.0, slots: (n / 2) as u32, tag: Default::default() };
    let levels: Vec<(u32, usize)> = (28..=60).step_by(4).filter_map(|l| chain.top_at(l).map(|t| (l, t))).take(3).collect();
    assert_eq!(levels.len(), 3);
    let (mut x, mut o) = (pool.acquire(1, meta(28))?, pool.acquire(1, meta(28))?);
    let primes = chain.primes();
    let mut wrong = 0;
    for (level, top) in levels {
        let mut z = 0x61u64 + level as u64;
        let mut run = |ex: &mut Executor<'_, W>, x: &mut pc_gpu::PoolCt<'_, '_, W>, o: &mut pc_gpu::PoolCt<'_, '_, W>| -> Res<Vec<W>> {
            // new digits every time: what is left in the workspace is never the right words
            let v: Vec<W> = (0..2 * primes.len() * n)
                .map(|i| {
                    z = z.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
                    (((z >> 32) as u128 * primes[(i / n) % primes.len()] as u128) >> 32) as W
                })
                .collect();
            let xm = x.get_mut().ok_or("shared")?;
            xm.meta = meta(level);
            xm.buf.buf.upload_at(&ex.compute, 0, &v)?;
            ex.compute.sync()?;
            let om = o.get_mut().ok_or("shared")?;
            set_order(None);
            rotate::rotate(&ctx, ex, kc, &sh, &group, x, 1, om)?;
            let want = rows(ex, om, top)?;
            // another input's digits in between
            let xm = x.get_mut().ok_or("shared")?;
            xm.buf.buf.zero(&ex.compute)?;
            rotate::rotate(&ctx, ex, kc, &sh, &group, x, 5, om)?;
            x.get_mut().ok_or("shared")?.buf.buf.upload_at(&ex.compute, 0, &v)?;
            ex.compute.sync()?;
            Ok(want)
        };
        for ord in [Order::New, Order::Random(3), Order::Old] {
            for cross in [false, true] {
                ks::force_pdl_cross(Some(cross));
                let want = run(&mut ex, &mut x, &mut o)?;
                set_order(Some(ord));
                rotate::rotate(&ctx, &mut ex, kc, &sh, &group, &x, 1, o.get_mut().ok_or("shared")?)?;
                let got = rows(&ex, &o, top)?;
                set_order(None);
                if !cross {
                    assert!(got == want, "level {level}, {ord:?}: words differ with the forked dots fenced");
                } else {
                    wrong += (got != want) as u32;
                }
            }
        }
    }
    ks::force_pdl_cross(None);
    assert!(wrong >= 3, "the dependent forked dot went unnoticed ({wrong} of 9 runs)");
    println!("[fork] unfenced: {wrong} of 9 runs wrong");
    Ok(())
}
