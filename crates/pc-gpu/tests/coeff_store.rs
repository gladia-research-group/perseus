//! Weight sums over rows kept in the NTT domain (PC_COEFF_MANY_STORE, with PC_COEFF_MANY_STORE_HALF: mirrored rows at half the size and
//! first) and over two scratches in turn (PC_COEFF_MANY_PIPE): token after token the words of one `coeff_sum` launch per chunk,
//! whatever is stored by then. GPU: `--ignored` in a job; PERSEUS_DEVICE=cpu: the host kernels, the same store.
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Device, PinnedBuf};
use pc_gpu::encode_dev::{mirrored, CoeffRowsDevice, HeldRows, HostRows, RowStore};
use pc_gpu::{Context, Ct, CtPool, Executor, MemCfg, MemPlan, PoolClass};
use pc_shadow::{BtsConfig, CtMeta, Quirks, Shadow, ShadowConfig};
use std::sync::Arc;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[test]
fn a_mirrored_row_is_told_from_the_others() {
    let mut a = vec![0f32; 64];
    a[0] = 3.0;
    for i in 1..32 {
        (a[i], a[64 - i]) = (i as f32, -(i as f32));
    }
    assert!(mirrored(&a));
    for (i, v) in [(32, 1e-30f32), (5, 5.000_001), (63, 1.0), (7, f32::NAN)] {
        let mut b = a.clone();
        b[i] = v;
        assert!(!mirrored(&b), "word {i}");
    }
}

#[test]
#[ignore = "GPU, or PERSEUS_DEVICE=cpu"]
fn stored_sums_match_one_launch_each() -> Res<()> {
    for (k, v) in [("PC_COEFF_MANY", "8"), ("PC_COEFF_MANY_CHUNK", "3"), ("PC_COEFF_MANY_ROWS", "16"), ("PC_COEFF_MANY_PIPE", "1"), ("PC_COEFF_MANY_STORE_HALF", "1")] {
        std::env::set_var(k, v);
    }
    let dev = Device::open()?;
    let chain = Chain::generate(&ChainSpec::preset("n32sph")?)?;
    let n = chain.n;
    let (terms, sums, max_rows) = (5usize, 4usize, 8usize);
    let mut plan = MemPlan::build::<W, M>(&chain, MemCfg { k_max: 1, pool: vec![PoolClass { k: 1, count: terms + 2 * sums + 1 }], events: 4, scratch_cts: 1 })?;
    let lay = plan.lay;
    // three linears of `sums` x `terms` rows: 0 mirrored but for one row (its sum is an ordinary one), at 8 limbs; 1 not, at
    // 6; 2 not, at 6: the store has room for linear 0 and for two sums of the others
    let per = terms * n * 4;
    let bytes = (sums - 1) * per * 8 / 2 + 2 * per * 6;
    plan.reserve("coeff", CoeffRowsDevice::<W>::bytes(&lay, max_rows));
    plan.reserve("held", HeldRows::bytes(n, 3 * sums * terms));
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
    for lin in 0..3 {
        let mut b = PinnedBuf::<f32>::new(&dev, sums * terms * n)?;
        for (r, row) in b.as_mut_slice().chunks_mut(n).enumerate() {
            for v in row.iter_mut() {
                *v = ((rnd() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as f32 * 1e-3;
            }
            if lin == 0 {
                row[n / 2] = 0.0;
                for i in 1..n / 2 {
                    row[n - i] = -row[i];
                }
                if r == 7 {
                    row[9] = f32::from_bits(row[9].to_bits() + 1);
                }
            }
            assert_eq!(mirrored(row), lin == 0 && r != 7);
        }
        host.push(b);
    }
    let src = HostRows { tag: 0, linears: host.iter().enumerate().map(|(i, b)| ((i * sums * terms) as u32, (sums * terms) as u32, b as *const _)).collect() };
    let mut crd = CoeffRowsDevice::<W>::new(&arena, &ex.compute, lay, max_rows)?;
    crd.held = Some(HeldRows::new(&arena, n, 3 * sums * terms)?);
    crd.store = Some(RowStore::new(&arena, bytes)?);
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
    for token in 0..4 {
        for (lin, limbs) in [(0usize, 8usize), (1, 6), (2, 6)] {
            for x in cts.iter_mut() {
                x.get_mut().ok_or("shared")?.meta = meta(level(limbs)?);
            }
            let ids: Vec<Vec<u32>> = (0..sums).map(|k| (0..terms).map(|t| ((lin * sums + k) * terms + t) as u32).collect()).collect();
            let rows = ids.iter().map(|r| crd.held.as_mut().ok_or("held")?.get(&ex.compute, &src, r).map_err(Into::into)).collect::<Res<Vec<_>>>()?;
            let keys: Vec<Vec<_>> = ids.iter().map(|r| r.iter().map(|&r| src.key(r).unwrap()).collect()).collect();
            let xs: Vec<&Ct<'_, W>> = cts.iter().map(|c| &**c).collect();
            let mut outs = got.iter_mut().map(|o| o.get_mut().ok_or("shared")).collect::<std::result::Result<Vec<_>, _>>()?;
            crd.sum_group(&ctx, &ex.compute, &sh, &mut outs, &xs, &rows, &keys)?;
            let (many, rl) = (crd.many.take(), (0..limbs).collect::<Vec<_>>());
            for k in 0..sums {
                crd.sum(&ctx, &ex.compute, &sh, want[k].get_mut().ok_or("shared")?, &xs, &rows[k])?;
                for part in 0..2 {
                    assert!(got[k].buf.download_rows(&ex.compute, 0, part, &rl)? == want[k].buf.download_rows(&ex.compute, 0, part, &rl)?, "token {token}, linear {lin}, sum {k}, part {part}");
                }
            }
            crd.many = many;
        }
        stored.push(crd.store.as_ref().ok_or("store")?.stats());
    }
    println!("[coeff_store] rows and bytes stored after each token: {stored:?} of {bytes} bytes");
    // token 0: the three mirrored sums alone; token 1: the ordinary sum of linear 0 has too many limbs, two others fit
    assert_eq!(stored[0], (3 * terms, 3 * per * 8 / 2));
    assert!(stored[1..].iter().all(|&s| s == (5 * terms, bytes)));
    Ok(())
}
