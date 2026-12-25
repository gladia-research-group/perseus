//! PC_EM_LAZY_NTT: the decode's EvalMod over a stored relinearization key, its words with the forward transforms put off
//! against its words without, each with and without the lone rescales in batches (PC_EM_RS_GROUP) (PERSEUS_DEVICE=cpu, or a GPU through tools/gpu.sh with --ignored --nocapture; the device ms
//! of all four are printed).
use pc_core::keys::SecretKey;
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Arena, Device, Event};
use pc_gpu::bts::evalmod::{em_rs_grouped, em_work, EmMode, EvalModPlan};
use pc_gpu::bts::{dense::DensePlan, BtsCx, BtsSetup, BtsWork, BtsWorkShape};
use pc_gpu::{CtBuf, Layout};
use pc_gpu::keygen::{test_prng, KeyGen};
use pc_gpu::keys::{DevSecret, KeySet, KeySetSpec, KskLayout};
use pc_gpu::ks::{KeyGroup, KsPlans, KsWork, KskSource};
use pc_gpu::ops::{Ops, OpsCfg};
use pc_gpu::{Context, Executor, MemCfg, MemPlan, PoolClass};
use pc_shadow::{BtsConfig, Quirks, Shadow, ShadowConfig};
use std::sync::Arc;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[test]
#[ignore = "runs EvalMod: PERSEUS_DEVICE=cpu, or a GPU"]
fn words_do_not_change() -> Res<()> {
    // SAFETY: the only test of this binary; set before any thread reads the switches
    unsafe {
        std::env::set_var("PC_EM_FUSE_CACHED", "1");
        std::env::set_var("PC_EM_GROUP", "3");
        std::env::set_var("PC_EM_LAZY_NTT", "1");
    }
    let dev = Device::open()?;
    let chain = Chain::generate(&ChainSpec::preset("n32a4")?)?;
    let (n, primes) = (chain.n, chain.primes());
    let st = pc_core::scale::ScaleTables::precompute(&chain)?;
    let mut setup = BtsSetup::n32_shipped();
    setup.boot_k = 16.0;
    (setup.evalmod_coeffs, setup.evalmod_da_its) = (pc_shadow::evalmod::sine_base(16.0, 2, 47), 2);
    let dense = DensePlan::new(&chain, &setup)?;
    let (input, ps, da) = (dense.variants[0].em_in, &dense.ps, setup.evalmod_da_its);
    let k_max = 2;
    // SAFETY: as above
    let arm = |lazy: bool, rs: bool| unsafe {
        std::env::set_var("PC_EM_LAZY_NTT", if lazy { "1" } else { "0" });
        std::env::set_var("PC_EM_RS_GROUP", if rs { "4" } else { "0" });
    };
    let arms = [(false, false), (true, false), (false, true), (true, true)];
    let (mut nslots, mut tables, mut out) = (0, 0, input);
    for (lazy, rs) in arms {
        arm(lazy, rs);
        let (_, o, n) = EvalModPlan::<W>::program(&st, input, ps, da)?;
        (out, nslots) = (o, nslots.max(n));
        tables += 2 * EvalModPlan::<W>::table_bytes(&st, &Layout::from_chain(&chain), input, ps, da, k_max)?;
    }
    let (em_slots, em_kk) = em_work(nslots, k_max, EmMode::Complex);
    let shape = BtsWorkShape { k_max, g_max: 4, em_slots, em_kk, spare: 0 };

    let spec = KeySetSpec { relin: true, conj: true, rots: vec![], encaps: false, lean: None };
    let shapes: Vec<_> = spec.keys(&chain)?.into_iter().map(|(_, s)| s).collect();
    let mut plan = MemPlan::build::<W, M>(&chain, MemCfg { k_max: 6, pool: vec![PoolClass { k: 1, count: 1 }], events: 16, scratch_cts: 2 })?;
    let lay = plan.lay;
    Ops::<W>::reserve(&mut plan, &OpsCfg::default());
    plan.reserve("ks.plans", KsPlans::bytes::<W>(&chain, 6)?);
    plan.reserve("keys", spec.bytes::<W>(&chain, KskLayout::Dense)?);
    plan.reserve("keygen", KeyGen::<W>::bytes(&lay, &shapes));
    plan.reserve("secret", DevSecret::<W>::bytes(&lay));
    plan.reserve("ks.regen_a", KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    plan.reserve("ks.groups", 2 * KeyGroup::bytes(64, true));
    plan.reserve("bts.tables", tables);
    plan.reserve("bts.work", BtsWork::<W>::bytes(&lay, shape));
    plan.reserve("test.x", Arena::bytes_for::<W>(CtBuf::<pc_cuda::Compute, W>::words(&lay, k_max)));
    let arena = plan.allocate(&dev)?;
    let mut ex = Executor::<W>::new(&dev, &arena, &plan)?;
    ex.ks.carve_regen(&arena, &lay)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &plan)?;
    let kp = KsPlans::new(&arena, &ex.compute, &ctx, 6)?;
    let mut ops = Ops::<W>::new(&arena, &dev, &ex.compute, &ctx, OpsCfg::default())?;
    let mut keys = KeySet::<W>::carve(&arena, &chain, &spec, KskLayout::Dense)?;
    {
        let mut prng = test_prng(0x71);
        let sk = SecretKey::sample(&mut prng, n)?;
        let mut sec = DevSecret::<W>::carve(&arena, lay)?;
        sec.load(&ctx, &ex.compute, &sk)?;
        let mut kg = KeyGen::<W>::new(&arena, &ex.compute, &chain, &shapes)?;
        kg.generate_set(&ctx, &mut ex, &sec, &mut keys, &mut prng)?;
    }
    let stage = ex.ks.stage_ptrs();
    let used = arena.used_bytes();
    let em = |mode: EmMode, (lazy, rs): (bool, bool)| -> Res<EvalModPlan<'_, W>> {
        arm(lazy, rs);
        let mut e = EvalModPlan::new(&arena, &ex.compute, &ctx, mode, input, ps, da, keys.conj()?, keys.relin()?, stage, k_max, KskSource::Cached)?;
        e.fuse_rescale = true;
        Ok(e)
    };
    let modes = [("one chain", EmMode::Real), ("two chains", EmMode::Complex)];
    let all = modes.map(|(_, m)| arms.into_iter().map(|a| em(m, a)).collect::<Res<Vec<_>>>());
    let all = all.into_iter().collect::<Res<Vec<_>>>()?;
    // (with both, the transform put off keeps the one rescale they compete for)
    let plans = &all[0];
    assert!(all.iter().all(|p| p.iter().map(|e| e.put_off()).collect::<Vec<_>>() == [0, 3, 0, 3]));
    println!("[em_lazy] batches of lone rescales (rescales each) {:?}", plans.iter().map(|e| e.rescale_batches()).collect::<Vec<_>>());
    assert!(plans[..2].iter().all(|e| e.rescale_batches().is_empty()) && !plans[2].rescale_batches().is_empty() && !plans[3].rescale_batches().is_empty());
    println!("[em_lazy] tables {} bytes", arena.used_bytes() - used);
    let mut work = BtsWork::<W>::new(&arena, lay, shape)?;
    let mut x = CtBuf::<pc_cuda::Compute, W>::new(&arena, "test.x", lay, k_max)?;
    ex.compute.sync()?;
    arena.freeze();
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let top = out.top as usize;
    for (k, m) in (1..=k_max).flat_map(|k| (0..modes.len()).map(move |m| (k, m))) {
        let (kind, plans) = (modes[m].0, &all[m]);
        x.k = k;
        let mut words: Vec<Vec<W>> = vec![];
        for (name, e) in ["off", "lazy", "batches", "both"].into_iter().zip(plans) {
            let before = em_rs_grouped();
            let mut ms = vec![];
            for _ in 0..if std::env::var("PERSEUS_DEVICE").as_deref() == Ok("cpu") { 1 } else { 21 } {
                // uniform rows below each prime, the largest residues first
                let mut r = 0x9e37_79b9_7f4a_7c15u64;
                let v: Vec<W> = (0..k * lay.ct_words())
                    .map(|i| {
                        let p = primes[(i / n) % primes.len()];
                        r ^= r << 13;
                        r ^= r >> 7;
                        r ^= r << 17;
                        if i % n < 4 { (p - 1) as W } else { (r % p) as W }
                    })
                    .collect();
                x.buf.upload_at(&ex.compute, 0, &v)?;
                ex.compute.sync()?;
                let (a, b) = (Event::timing(&dev)?, Event::timing(&dev)?);
                a.record(&ex.compute)?;
                e.run(&mut BtsCx { ctx: &ctx, ex: &mut ex, sh: &sh, ks: &kp, ops: &mut ops, work: &mut work }, &mut x, k)?;
                b.record(&ex.compute)?;
                b.sync()?;
                ms.push(a.elapsed_ms(&b)? as f64);
            }
            ms.sort_by(|x, y| x.total_cmp(y));
            println!("[em_lazy] k {k} {kind} {name}: {:.4} ms", ms[ms.len() / 2]);
            // a batch is of single ciphertexts: two chains of one ciphertext run side by side, as two
            assert_eq!(em_rs_grouped() > before, k == 1 && m == 0 && name != "off" && name != "lazy", "{name}: batches ran");
            let mut w = vec![];
            for c in 0..k {
                for part in 0..2 {
                    w.extend(x.buf.download_range(&ex.compute, c * lay.ct_words() + part * lay.poly_words(), (top + 1) * n)?);
                }
            }
            words.push(w);
        }
        assert!(words[0].iter().any(|&w| w != 0));
        for (j, w) in words.iter().enumerate().skip(1) {
            assert!(words[0] == *w, "k {k} {kind}, plan {j}: the words differ");
        }
        println!("[em_lazy] k {k} {kind}: {} words, all equal", words[0].len());
    }
    Ok(())
}
