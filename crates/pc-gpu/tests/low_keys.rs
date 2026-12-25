//! Level rotation keys (`PC_LOW_KEYS`: `KskShape::low`, `KsPlans::add_low`, `KeyGroup::set_low`): rotations at the lowest
//! limb tops over the fewest special primes that cover the digit there.
//! - `noise`: rotations of encryptions of zero over the level keys and over the shared keys (all of P): coefficient
//!   noise of both at every top with a level shape, packed and dense keys, the three rotation entry points; a grid and
//!   a rotate_sum over level keys equal plain rotations over them word for word;
//! - `speed` (GPU only, `--ignored`): device ms of a rotation grid with and without them.
//!   Both run on the host device (`PERSEUS_DEVICE=cpu`) or a GPU.
use pc_core::keys::SecretKey;
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Device, Event};
use pc_gpu::decrypt::{Decryptor, Which};
use pc_gpu::encrypt::Encryptor;
use pc_gpu::keygen::{test_prng, KeyGen};
use pc_gpu::keys::{DevSecret, ExtraKeySpec, KeySet, KeySetSpec, KskLayout, KskShape, RotSpec};
use pc_gpu::ks::{KeyGroup, KsKeyRef, KsPlans, KsWork, KskSource};
use pc_gpu::rotate::{self, KsCfg};
use pc_gpu::{Context, Ct, CtPool, Executor, MemCfg, MemPlan, PoolClass};
use pc_shadow::{BtsConfig, CtMeta, Quirks, Shadow, ShadowConfig};
use std::sync::Arc;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The levels whose top has a level key shape: (level, top), deepest first.
fn low_levels(chain: &Chain) -> Vec<(u32, usize)> {
    (0..=60).rev().filter_map(|l| chain.top_at(l).map(|t| (l, t))).filter(|&(_, t)| chain.on_grid(t) && KskShape::low(chain, t).is_some()).collect()
}

#[test]
fn shapes() -> Res<()> {
    let lg = |xs: &[u64]| xs.iter().map(|&x| (x as f64).log2()).sum::<f64>();
    for name in ["n32a4", "n32sph"] {
        let chain = Chain::generate(&ChainSpec::preset(name)?)?;
        let lv = low_levels(&chain);
        assert!(lv.len() >= 3, "{name}: {lv:?}");
        for &(l, t) in &lv {
            let sh = KskShape::low(&chain, t).ok_or("shape")?;
            let (d, p) = (lg(&chain.q[..=t]), lg(&chain.p[..sh.kp]));
            println!("[low] {name} level {l} top {t}: {} of {} special primes, digit 2^{d:.1}, P' 2^{p:.1}, key modulus 2^{:.0} (chain QP 2^{})", sh.kp, chain.p.len(), d + p, chain.log_qp);
            assert!(sh.ndig == 1 && sh.kp < chain.p.len() && p >= d + 6.0 && sh.kp <= chain.p_sparse);
            // the RLWE samples of the key are under the dense secret at Q_top P', far below the chain's own Q P
            assert!(d + p < chain.log_qp as f64 / 2.0);
        }
        assert!(KskShape::low(&chain, chain.q.len() - 1).is_none() && KskShape::low(&chain, 1).is_none());
        let x = ExtraKeySpec { rots_low: vec![(lv[1].1, 3), (lv[1].1, -5), (lv[1].1, 3), (lv[0].1, 0)], ..Default::default() };
        assert_eq!(x.keys(&chain)?.len(), 2);
    }
    let n32 = Chain::generate(&ChainSpec::n32())?;
    assert!((0..n32.q.len()).all(|t| KskShape::low(&n32, t).is_none()), "n32 has no shorter special set: no level keys");
    Ok(())
}

struct Stats {
    rms: f64,
    max: f64,
}

/// Coefficient noise of ciphertexts of zero (the phase mod q0 q1, centred).
fn noise(rows: &[Vec<u64>], q: &[u64]) -> Stats {
    let (q0, q1) = (q[0] as i128, q[1] as i128);
    let inv = pc_core::modmul::invmod(q[0] % q[1], q[1]) as i128;
    let (mut s, mut m) = (0f64, 0f64);
    for (&a, &b) in rows[0].iter().zip(&rows[1]) {
        let k = ((b as i128 - a as i128).rem_euclid(q1) * inv).rem_euclid(q1);
        let mut x = a as i128 + q0 * k;
        if x > q0 * q1 / 2 {
            x -= q0 * q1;
        }
        s += (x as f64) * (x as f64);
        m = m.max((x as f64).abs());
    }
    Stats { rms: (s / rows[0].len() as f64).sqrt(), max: m }
}

fn run(name: &str, layout_dense: bool, time: bool) -> Res<()> {
    let dev = Device::open()?;
    let chain = Chain::generate(&ChainSpec::preset(name)?)?;
    let n = chain.n;
    let kmax = 8;
    let steps: Vec<i64> = if time { (1..=32).map(|j| 64 * j).collect() } else { (1..=4).map(|j| 64 * j).collect() };
    let levels = low_levels(&chain);
    let tops: Vec<usize> = levels.iter().map(|x| x.1).collect();
    let hi = *tops.iter().max().ok_or("tops")?;
    let spec = KeySetSpec { relin: false, conj: false, rots: steps.iter().map(|&s| RotSpec { step: s, q_top: Some(hi) }).collect(), encaps: false, lean: None };
    let extra = ExtraKeySpec { rots_low: tops.iter().flat_map(|&t| steps.iter().map(move |&s| (t, s))).collect(), ..Default::default() };
    let layout = if layout_dense { KskLayout::Dense } else { KskLayout::packed_for::<W>(&chain)? };
    let mut shapes: Vec<_> = spec.keys(&chain)?.into_iter().map(|(_, s)| s).collect();
    shapes.extend(extra.keys(&chain)?.into_iter().map(|(_, s)| s));
    let cfg = MemCfg { k_max: kmax, pool: vec![PoolClass { k: 1, count: 2 * steps.len() + 8 }], events: 16, scratch_cts: 2 };
    let mut plan = MemPlan::build::<W, M>(&chain, cfg)?;
    let lay = plan.lay;
    plan.reserve("ks.plans", KsPlans::bytes::<W>(&chain, kmax)? + KsPlans::low_bytes::<W>(&chain, kmax, &tops)?);
    plan.reserve("keys", spec.bytes::<W>(&chain, layout)? + extra.bytes::<W>(&chain, layout)?);
    plan.reserve("keygen", KeyGen::<W>::bytes(&lay, &shapes));
    plan.reserve("secret", DevSecret::<W>::bytes(&lay));
    plan.reserve("ks.regen_a", KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    plan.reserve("ks.groups", (2 + tops.len()) * KeyGroup::bytes(steps.len(), true));
    plan.reserve("decrypt", Decryptor::<W>::bytes(&lay, 2, 1));
    plan.reserve("encrypt", 1 << 20);
    let arena = plan.allocate(&dev)?;
    let mut ex = Executor::<W>::new(&dev, &arena, &plan)?;
    ex.ks.carve_regen(&arena, &lay)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &plan)?;
    let pool = CtPool::<W>::new(&arena, &plan)?;
    let mut kp = KsPlans::new(&arena, &ex.compute, &ctx, kmax)?;
    kp.add_low(&arena, &ex.compute, &ctx, &tops)?;
    let mut keys = KeySet::<W>::carve(&arena, &chain, &spec, layout)?;
    keys.carve_extra(&arena, &chain, &extra)?;
    let mut prng = test_prng(0x10e);
    let sk = SecretKey::sample(&mut prng, n)?;
    let mut sec = DevSecret::<W>::carve(&arena, lay)?;
    sec.load(&ctx, &ex.compute, &sk)?;
    KeyGen::<W>::new(&arena, &ex.compute, &chain, &shapes)?.generate_set(&ctx, &mut ex, &sec, &mut keys, &mut prng)?;
    let mut dec = Decryptor::<W>::new(&arena, &ex.compute, lay, 2, 1)?;
    dec.load_secret(&ex.compute, &sec)?;
    let mut enc = Encryptor::<W>::new(&arena, &ex.compute, lay, false, &mut prng)?;
    let stage = ex.ks.stage_ptrs();
    let refs: Vec<&dyn KsKeyRef> = steps.iter().map(|&s| keys.rot(s).map(|k| k as &dyn KsKeyRef)).collect::<Result<_, _>>()?;
    let full = KeyGroup::new(&arena, &ex.compute, n, &refs, stage)?;
    let mut lowg = KeyGroup::new(&arena, &ex.compute, n, &refs, stage)?;
    for &t in &tops {
        let r: Vec<&dyn KsKeyRef> = steps.iter().map(|&s| keys.rot_low(&chain, t, s).map(|k| k as &dyn KsKeyRef).ok_or("low key")).collect::<Result<_, _>>()?;
        lowg.set_low(t, KeyGroup::new(&arena, &ex.compute, n, &r, stage)?);
    }
    ex.compute.sync()?;
    arena.freeze();
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let src = if layout_dense { KskSource::Cached } else { KskSource::Regen };
    let kc = KsCfg { plans: &kp, source: src };
    for &(level, top) in &levels {
        let m = CtMeta { level, deg: 1, nf: 1.0, slots: (n / 2) as u32, tag: Default::default() };
        let mut x = pool.acquire(1, m)?;
        enc.encrypt_sk(&ctx, &ex.compute, &sec, &vec![vec![vec![0u64; n]; top + 1]], m, x.get_mut().ok_or("shared")?, &mut prng)?;
        let mut grid = |ex: &mut Executor<'_, W>, g: &KeyGroup<'_>, outs: &mut [pc_gpu::PoolCt<'_, '_, W>]| -> Res<()> {
            let mut r: Vec<(usize, usize, &mut Ct<'_, W>)> = outs.iter_mut().enumerate().map(|(s, o)| Ok((0, s, o.get_mut().ok_or("shared")?))).collect::<Res<_>>()?;
            Ok(rotate::rotate_grid(&ctx, ex, kc, &sh, g, &[&*x], None, true, &steps, &mut r)?)
        };
        let mut a: Vec<_> = steps.iter().map(|_| pool.acquire(1, m)).collect::<Result<_, _>>()?;
        let kps = KskShape::low(&chain, top).ok_or("shape")?.kp;
        if time {
            let mut ms = [0f64; 2];
            for (i, g) in [&full, &lowg].into_iter().enumerate() {
                let mut v = Vec::new();
                for r in 0..8 {
                    let (t0, t1) = (Event::timing(&dev)?, Event::timing(&dev)?);
                    t0.record(&ex.compute)?;
                    for _ in 0..10 {
                        grid(&mut ex, g, &mut a)?;
                    }
                    t1.record(&ex.compute)?;
                    t1.sync()?;
                    if r > 0 {
                        v.push(t0.elapsed_ms(&t1)? as f64 / 10.0 / steps.len() as f64);
                    }
                }
                v.sort_by(f64::total_cmp);
                ms[i] = v[v.len() / 2];
            }
            println!("[low] {name} {} level {level} top {top}: 1 x {} grid, us/rotation: {} special primes {:.2}, {kps} {:.2} ({:+.1} %)", if layout_dense { "dense" } else { "packed" }, steps.len(), chain.p.len(), 1e3 * ms[0], 1e3 * ms[1], 100.0 * (ms[1] / ms[0] - 1.0));
            continue;
        }
        let mut b: Vec<_> = steps.iter().map(|_| pool.acquire(1, m)).collect::<Result<_, _>>()?;
        grid(&mut ex, &full, &mut a)?;
        grid(&mut ex, &lowg, &mut b)?;
        let q = &chain.q[..2];
        let (mut fr, mut lr) = (0f64, 0f64);
        let nx = noise(&dec.decrypt_rows(&ctx, &ex.compute, &x, Which::Dense)?[0], q);
        for j in 0..steps.len() {
            let (f, l) = (noise(&dec.decrypt_rows(&ctx, &ex.compute, &a[j], Which::Dense)?[0], q), noise(&dec.decrypt_rows(&ctx, &ex.compute, &b[j], Which::Dense)?[0], q));
            // (n32a4's shared keys go through the fast conversion, whose bias gathers on a few coefficients)
            assert!(f.max < 65536.0 && l.max < 2048.0, "level {level} step {}: max noise {} over P, {} over the level keys", steps[j], f.max, l.max);
            fr += f.rms * f.rms;
            lr += l.rms * l.rms;
        }
        let (fr, lr) = ((fr / steps.len() as f64).sqrt(), (lr / steps.len() as f64).sqrt());
        println!("[low] {name} {} level {level} top {top}: rms coefficient noise: input {:.2}, rotated over {} special primes {fr:.2}, over {kps} {lr:.2}", if layout_dense { "dense" } else { "packed" }, nx.rms, chain.p.len());
        assert!(lr < 1.05 * fr, "level {level}: noise {lr} over the level keys, {fr} over P");
        // plain rotations and the hoisted sum over the level keys against the grid's outputs, word for word
        let words = |ex: &Executor<'_, W>, c: &Ct<'_, W>| -> Res<Vec<W>> {
            let mut v = c.buf.buf.download_range(&ex.compute, 0, (top + 1) * n)?;
            v.extend(c.buf.buf.download_range(&ex.compute, lay.poly_words(), (top + 1) * n)?);
            Ok(v)
        };
        let mut o = pool.acquire(1, m)?;
        for (j, &st) in steps.iter().enumerate() {
            let om = o.get_mut().ok_or("shared")?;
            rotate::rotate(&ctx, &mut ex, kc, &sh, &lowg, &x, st, om)?;
            assert!(words(&ex, om)? == words(&ex, &b[j])?, "level {level} step {st}: grid and plain rotation differ");
            assert!(words(&ex, om)? != words(&ex, &a[j])?, "level {level} step {st}: the level keys were not used");
        }
        let om = o.get_mut().ok_or("shared")?;
        rotate::rotate_sum(&ctx, &mut ex, kc, &sh, &lowg, &x, &steps, om)?;
        let s = noise(&dec.decrypt_rows(&ctx, &ex.compute, om, Which::Dense)?[0], q);
        rotate::rotate_sum(&ctx, &mut ex, kc, &sh, &full, &x, &steps, om)?;
        let f = noise(&dec.decrypt_rows(&ctx, &ex.compute, om, Which::Dense)?[0], q);
        println!("[low]   rotate_sum of {}: rms {:.2} over P, {:.2} over the level keys", steps.len(), f.rms, s.rms);
        assert!(s.rms < 1.05 * f.rms);
    }
    Ok(())
}

#[test]
#[ignore = "one device: PERSEUS_DEVICE=cpu or a GPU, --ignored --test-threads=1"]
fn noise_packed() -> Res<()> {
    run("n32sph", false, false)?;
    run("n32a4", false, false)
}

#[test]
#[ignore = "one device: PERSEUS_DEVICE=cpu or a GPU, --ignored --test-threads=1"]
fn noise_dense() -> Res<()> {
    run("n32sph", true, false)
}

#[test]
#[ignore = "GPU, --ignored --test-threads=1"]
fn speed() -> Res<()> {
    run("n32sph", false, true)?;
    run("n32sph", true, true)
}
