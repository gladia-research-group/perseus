//! PC_COEFF_MANY_STORE_ELASTIC: a stored row's floats are given up and their memory takes more stored rows. Token after token the
//! words of one `coeff_sum` launch per chunk from floats of its own, also when a row given up is wanted as floats again (a
//! sum at another level) and stored rows must make way. GPU: `--ignored` in a job; PERSEUS_DEVICE=cpu: the host kernels.
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Device, PinnedBuf};
use pc_gpu::encode_dev::{CoeffRowsDevice, HeldRows, HostRows, RowKey, RowStore};
use pc_gpu::{Context, Ct, CtPool, Executor, MemCfg, MemPlan, PoolClass};
use pc_shadow::{BtsConfig, CtMeta, Quirks, Shadow, ShadowConfig};
use std::sync::Arc;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[test]
#[ignore = "GPU, or PERSEUS_DEVICE=cpu"]
fn given_up_floats_hold_more_rows() -> Res<()> {
    for (k, v) in [("PC_COEFF_MANY", "8"), ("PC_COEFF_MANY_CHUNK", "3"), ("PC_COEFF_MANY_ROWS", "16"), ("PC_COEFF_MANY_STORE_HALF", "1"), ("PC_COEFF_MANY_STORE_ELASTIC", "1")] {
        std::env::set_var(k, v);
    }
    let dev = Device::open()?;
    let chain = Chain::generate(&ChainSpec::preset("n32sph")?)?;
    let n = chain.n;
    let (terms, sums, lins, max_rows) = (5usize, 4usize, 5usize, 8usize);
    let all = lins * sums * terms;
    let mut plan = MemPlan::build::<W, M>(&chain, MemCfg { k_max: 1, pool: vec![PoolClass { k: 1, count: terms + 2 * sums + 1 }], events: 4, scratch_cts: 1 })?;
    let lay = plan.lay;
    // linear 0 mirrored (half rows), the others not; the pool has room for linear 0 and two sums of the others at 6 limbs
    let per = terms * n * 4;
    let bytes = sums * per * 6 / 2 + 2 * per * 6;
    plan.reserve("coeff", 2 * CoeffRowsDevice::<W>::bytes(&lay, max_rows));
    plan.reserve("held", 2 * HeldRows::bytes(n, all));
    plan.reserve("store", bytes);
    let arena = plan.allocate(&dev)?;
    let ex = Executor::<W>::new(&dev, &arena, &plan)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &plan)?;
    let pool = CtPool::<W>::new(&arena, &plan)?;
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut host: Vec<PinnedBuf<f32>> = vec![];
    for lin in 0..lins {
        let mut b = PinnedBuf::<f32>::new(&dev, sums * terms * n)?;
        for row in b.as_mut_slice().chunks_mut(n) {
            for v in row.iter_mut() {
                *v = ((rnd() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as f32 * 1e-3;
            }
            if lin == 0 {
                row[n / 2] = 0.0;
                for i in 1..n / 2 {
                    row[n - i] = -row[i];
                }
            }
        }
        host.push(b);
    }
    let src = HostRows { tag: 0, linears: host.iter().enumerate().map(|(i, b)| ((i * sums * terms) as u32, (sums * terms) as u32, b as *const _)).collect() };
    let mut crd = CoeffRowsDevice::<W>::new(&arena, &ex.compute, lay, max_rows)?;
    crd.held = Some(HeldRows::new(&arena, n, all)?);
    crd.store = Some(RowStore::new(&arena, bytes)?);
    assert!(crd.elastic());
    // the reference: every row's floats, one launch a chunk
    let mut plain = CoeffRowsDevice::<W>::new(&arena, &ex.compute, lay, max_rows)?;
    plain.held = Some(HeldRows::new(&arena, n, all)?);
    plain.many = None;
    let primes = chain.primes();
    let meta = |level: u32| CtMeta { level, deg: 1, nf: 1.0, slots: (n / 2) as u32, tag: Default::default() };
    let level = |limbs: usize| (0..=60).find(|&l| chain.top_at(l) == Some(limbs - 1)).ok_or("no such level");
    let mut cts: Vec<_> = (0..terms).map(|_| pool.acquire(1, meta(level(8).unwrap()))).collect::<std::result::Result<_, _>>()?;
    for x in cts.iter_mut() {
        let w: Vec<W> = (0..2 * lay.poly_words()).map(|i| (rnd() % primes[(i % lay.poly_words()) / n]) as W).collect();
        x.get_mut().ok_or("shared")?.buf.buf.upload_at(&ex.compute, 0, &w)?;
    }
    let mut want: Vec<_> = (0..sums).map(|_| pool.acquire(1, meta(0))).collect::<std::result::Result<_, _>>()?;
    let mut got: Vec<_> = (0..sums).map(|_| pool.acquire(1, meta(0))).collect::<std::result::Result<_, _>>()?;
    let mut stored = vec![];
    for token in 0..9 {
        // from token 5 on every sum of the ordinary linears at 8 limbs (never stored): all their floats again
        let limbs_of = |lin: usize| if token >= 5 && lin > 0 { 8 } else { 6 };
        for lin in 0..lins {
            let limbs = limbs_of(lin);
            for x in cts.iter_mut() {
                x.get_mut().ok_or("shared")?.meta = meta(level(limbs)?);
            }
            let ids: Vec<Vec<u32>> = (0..sums).map(|k| (0..terms).map(|t| ((lin * sums + k) * terms + t) as u32).collect()).collect();
            let keys: Vec<Vec<RowKey>> = ids.iter().map(|r| r.iter().map(|&r| src.key(r).unwrap()).collect()).collect();
            let xs: Vec<&Ct<'_, W>> = cts.iter().map(|c| &**c).collect();
            let mut outs = got.iter_mut().map(|o| o.get_mut().ok_or("shared")).collect::<std::result::Result<Vec<_>, _>>()?;
            crd.sum_group(&ctx, &ex.compute, &sh, &mut outs, &xs, &[], &keys)?;
            for k in 0..sums {
                let rows = plain.held.as_mut().ok_or("held")?.get(&ex.compute, &src, &ids[k])?;
                plain.sum(&ctx, &ex.compute, &sh, want[k].get_mut().ok_or("shared")?, &xs, &rows)?;
                for part in 0..2 {
                    let rl = (0..limbs).collect::<Vec<_>>();
                    assert!(got[k].buf.download_rows(&ex.compute, 0, part, &rl)? == want[k].buf.download_rows(&ex.compute, 0, part, &rl)?, "token {token}, linear {lin}, sum {k}, part {part}");
                }
            }
        }
        let st = crd.store.as_ref().ok_or("store")?.stats();
        let h = crd.held.as_ref().ok_or("held")?;
        stored.push((st.0, st.1, h.held(), h.uploads()));
    }
    println!("[coeff_store_elastic] stored rows, their bytes, floats held, uploads after each token: {stored:?}; pool {bytes} bytes, {all} rows");
    // token 0: linear 0; then the pool's two sums and what the floats given up hold: 6 rows' floats a stored row
    assert_eq!((stored[0].0, stored[0].2), (sums * terms, all - sums * terms));
    assert!(stored[1].0 > sums * terms + 2 * terms && stored[4].1 > bytes, "nothing stored beyond the pool");
    assert_eq!(stored[4].3, all, "a row uploaded twice before any was wanted again");
    // every ordinary row is held as floats again, stored rows made way
    assert_eq!(stored[8].2, all - sums * terms);
    assert!(stored[8].0 < stored[4].0 && stored[8].3 == stored[5].3);
    Ok(())
}
