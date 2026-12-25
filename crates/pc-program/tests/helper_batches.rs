//! A helper GPU's lane (`replay::Remote`) refreshes a finish's outputs in batches no larger than its StC-first route takes
//! (`BtsSetup::k_max`, the matmul finishes' batch: 2 with `--pcmm-batch 2`), whatever share of them it is dealt. On the
//! host device (PERSEUS_DEVICE=cpu) as both devices, without keys: the refresh is a stand-in that takes what a stage of
//! the route takes (`LtStage::run`) and doubles its ciphertexts.
#![cfg(feature = "gpu")]
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Device, Event};
use pc_gpu::bts::finish::Pow2;
use pc_gpu::bts::stc_first::{StcFirstRoute, StcFirstSetup};
use pc_gpu::bts::{BtsSetup, BtsWork, BtsWorkShape, MemReq};
use pc_gpu::ks::KsPlans;
use pc_gpu::ops::{Ops, OpsCfg};
use pc_gpu::{Context, Ct, CtBuf, Executor, MemCfg, MemPlan, PoolClass};
use pc_gpu::ks::View;
use pc_program::replay::{Remote, RemoteLane, Routes};
use pc_shadow::{BtsConfig, CtMeta, Quirks, Shadow, ShadowConfig};
use std::sync::Arc;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[test]
fn a_share_larger_than_the_route_runs_in_batches() -> Res<()> {
    std::env::set_var("PERSEUS_DEVICE", "cpu");
    std::env::set_var("PERSEUS_CPU_PREFAULT", "0");
    let dev = Device::open()?;
    let chain = Chain::generate(&ChainSpec::n32())?;
    let mut plan = MemPlan::build::<W, M>(&chain, MemCfg { k_max: 1, pool: vec![PoolClass { k: 1, count: 1 }], events: 8, scratch_cts: 2 })?;
    let lay = plan.lay;
    let shape = BtsWorkShape { k_max: 1, g_max: 1, em_slots: 0, em_kk: 1, spare: 0 };
    let ct = |k: usize| pc_cuda::Arena::bytes_for::<W>(CtBuf::<pc_cuda::Compute, W>::words(&lay, k));
    Ops::<W>::reserve(&mut plan, &OpsCfg::default());
    plan.reserve("ks.plans", KsPlans::bytes::<W>(&chain, 1)?);
    plan.reserve("bts.work", BtsWork::<W>::bytes(&lay, shape));
    plan.reserve("bts.pow2", 2 * Pow2::<W>::bytes(chain.primes().len()));
    plan.reserve("t", 4 * ct(1) + ct(4));
    let arena = plan.allocate(&dev)?;
    let mut ex = Executor::<W>::new(&dev, &arena, &plan)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &plan)?;
    let kp = KsPlans::new(&arena, &ex.compute, &ctx, 1)?;
    let mut ops = Ops::<W>::new(&arena, &dev, &ex.compute, &ctx, OpsCfg::default())?;
    let mut work = BtsWork::<W>::new(&arena, lay, shape)?;
    let (p0, two) = (Pow2::new(&arena, &ex.compute, &ctx)?, Pow2::new(&arena, &ex.compute, &ctx)?);
    let m = CtMeta { level: 44, deg: 1, nf: 1.0, slots: (chain.n / 2) as u32, tag: Default::default() };
    let top = chain.q.len() - 1 - 44;
    let mut gather = Ct::new(m.clone(), CtBuf::new(&arena, "t", lay, 4)?);
    let mut xs: Vec<Ct<'_, W>> = (0..4).map(|_| Ok(Ct::new(m.clone(), CtBuf::new(&arena, "t", lay, 1)?))).collect::<pc_gpu::Result<_>>()?;
    let here = Device::open()?;
    let hs = pc_cuda::Stream::<pc_cuda::Compute>::new(&here)?;
    for (c, x) in xs.iter_mut().enumerate() {
        for part in 0..2 {
            x.buf.buf.upload_at(&hs, x.buf.offset(0, part, 0), &vec![1 + c as W; (top + 1) * chain.n])?;
        }
    }
    let setup = BtsSetup { k_max: 2, ..BtsSetup::n32_shipped() };
    let route = StcFirstRoute::from_parts(setup, StcFirstSetup::n32_shipped(), vec![], vec![], None, None, p0, 0, 7, vec![], vec![], None, (MemReq::default(), shape));
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let (fork, join, routes) = (Event::new(&here)?, Event::new(&dev)?, Routes::new());
    let mut lane = Remote { here: &here, there: &dev, here_ctx: &ctx, ctx: &ctx, ex: &mut ex, ks: &kp, ops: &mut ops, work: &mut work, routes: &routes, stcf: Some(&route), gather: &mut gather, fork: &fork, join: &join, lane: None, pcmm: None, replica: None, fcb: None, own: Default::default(), ccmm: None };
    let mut ran = vec![];
    lane.stcf_singles(&hs, &sh, &mut xs.iter_mut().collect::<Vec<_>>(), &mut |cx, r, g| {
        let k = g.k();
        if k > r.setup.k_max {
            return Err(pc_gpu::Error::Shape { what: "LtStage::run", msg: format!("{k} cts (k_max {})", r.setup.k_max) });
        }
        ran.push(k);
        two.mult(cx.ctx, &cx.ex.compute, View::of(&g.buf, 0), k, top, 1)?;
        g.meta.nf = 2.0;
        Ok(())
    })?;
    lane.join(&hs)?;
    hs.sync()?;
    assert_eq!(ran, [2, 2]);
    for (c, x) in xs.iter().enumerate() {
        assert_eq!(x.meta.nf, 2.0);
        for part in 0..2 {
            assert!(x.buf.buf.download_range(&hs, x.buf.offset(0, part, 0), (top + 1) * chain.n)?.iter().all(|&w| w == 2 * (1 + c as W)), "ciphertext {c}");
        }
    }
    Ok(())
}
