//! Grouped rotation accumulations (`PC_ROTACC_K`: `KsPlans::add_groups`, `rotate::AccSrc`, `ks_dot_pairs`): the ModUps of
//! up to 16 inputs in one launch per stage and their inner products summed in one launch.
//! - `words`: `rotate_acc` with and without the inputs' table, word for word: every one-digit level, 2 to 17 inputs in
//!   shuffled places, rotations and a conjugation, onto an accumulator and onto the output, the output in an input's
//!   place; dense, stored-band and packed keys, banded at different limbs;
//! - `words` also runs two lanes at once (PC_LANE_ORDER: a side lane is a second executor): grouped sums over other
//!   inputs on both, each with the words it has alone, and one lane's run leaves the other's workspaces untouched;
//! - `speed` (GPU only, `--ignored`): device ms of both at the decode's sizes (16 inputs, 6 / 8 / 9 limbs).
//!   Both run on the host device (`PERSEUS_DEVICE=cpu`) or a GPU.
use pc_core::keys::SecretKey;
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Device, Event};
use pc_gpu::keygen::{test_prng, KeyGen};
use pc_gpu::keys::{DevSecret, KeySet, KeySetSpec, KskLayout, RotSpec};
use pc_gpu::ks::{KeyGroup, KsKeyRef, KsPlans, KsWork, KskSource};
use pc_gpu::rotate::{self, AccSrc, KsCfg};
use pc_gpu::{Context, Ct, CtPool, Executor, MemCfg, MemPlan, PoolClass};
use pc_shadow::{BtsConfig, CtMeta, Quirks, Shadow, ShadowConfig};
use std::sync::Arc;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const LINKS: usize = 17;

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

fn run(name: &str, dense: bool, band: Option<usize>, time: bool) -> Res<()> {
    let dev = Device::open()?;
    let chain = Chain::generate(&ChainSpec::preset(name)?)?;
    let (n, primes) = (chain.n, chain.primes());
    // the last input conjugated; with bands every key stops at its own limb, as a session's do, the conjugation's nowhere
    let steps: Vec<i64> = (1..LINKS as i64).map(|j| 32 * j).collect();
    let spec = KeySetSpec { relin: false, conj: true, rots: steps.iter().map(|&s| RotSpec { step: s, q_top: band.and_then(|b| [Some(b), Some(b + 1), Some(b + 7), None][(s / 32) as usize % 4]) }).collect(), encaps: false, lean: None };
    let layout = if dense { KskLayout::Dense } else { KskLayout::packed_for::<W>(&chain)? };
    let shapes: Vec<_> = spec.keys(&chain)?.into_iter().map(|(_, s)| s).collect();
    let cfg = MemCfg { k_max: 1, pool: vec![PoolClass { k: 1, count: LINKS + 4 }], events: 16, scratch_cts: 2 };
    let mut plan = MemPlan::build::<W, M>(&chain, cfg)?;
    let lay = plan.lay;
    let g = pc_kernels::PAIRS_MAX;
    plan.reserve("ks.plans", KsPlans::bytes::<W>(&chain, 1)? + KsPlans::group_bytes::<W>(&chain, g, &[])?);
    plan.reserve("keys", spec.bytes::<W>(&chain, layout)?);
    plan.reserve("keygen", KeyGen::<W>::bytes(&lay, &shapes));
    plan.reserve("secret", DevSecret::<W>::bytes(&lay));
    plan.reserve("ks.regen_a", KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    plan.reserve("ks.groups", LINKS * KeyGroup::bytes(1, true) + 512 * AccSrc::bytes(LINKS, 16));
    plan.reserve("side", plan.ks_work + plan.bconv_work + plan.scratch + KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    let arena = plan.allocate(&dev)?;
    let mut ex = Executor::<W>::new(&dev, &arena, &plan)?;
    ex.ks.carve_regen(&arena, &lay)?;
    let mut side = Executor::<W>::new(&dev, &arena, &plan)?;
    side.ks.carve_regen(&arena, &lay)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &plan)?;
    let pool = CtPool::<W>::new(&arena, &plan)?;
    let mut kp = KsPlans::new(&arena, &ex.compute, &ctx, 1)?;
    kp.add_groups(&arena, &ex.compute, &ctx, g, &[])?;
    let mut keys = KeySet::<W>::carve(&arena, &chain, &spec, layout)?;
    let mut prng = test_prng(0xacc);
    let sk = SecretKey::sample(&mut prng, n)?;
    let mut sec = DevSecret::<W>::carve(&arena, lay)?;
    sec.load(&ctx, &ex.compute, &sk)?;
    KeyGen::<W>::new(&arena, &ex.compute, &chain, &shapes)?.generate_set(&ctx, &mut ex, &sec, &mut keys, &mut prng)?;
    let stage = ex.ks.stage_ptrs();
    let mut groups = vec![];
    for j in 0..LINKS {
        let k: &dyn KsKeyRef = if j == steps.len() { keys.conj()? } else { keys.rot(steps[j])? };
        groups.push(KeyGroup::new(&arena, &ex.compute, n, &[k], stage)?);
    }
    let kgs: Vec<&KeyGroup<'_>> = groups.iter().collect();
    let gal: Vec<u64> = groups.iter().map(|g| g.galois[0]).collect();
    let st: Vec<Option<i64>> = steps.iter().map(|&s| Some(s)).chain([None]).collect();
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let kc = KsCfg { plans: &kp, source: if dense { KskSource::Cached } else { KskSource::Regen } };
    let levels: Vec<(u32, usize)> = (0..=60).filter_map(|l| chain.top_at(l).map(|t| (l, t))).filter(|&(_, t)| chain.on_grid(t) && band.map_or(true, |b| t <= b) && (0..=t).all(|x| chain.digit_of(x) == Some(0))).collect();
    assert!(levels.len() >= 3, "{name}: {levels:?}");
    let m0 = CtMeta { level: levels[0].0, deg: 1, nf: 1.0, slots: (n / 2) as u32, tag: Default::default() };
    let mut xs: Vec<_> = (0..LINKS).map(|_| pool.acquire(1, m0)).collect::<Result<_, _>>()?;
    let mut acc = pool.acquire(1, m0)?;
    let (mut want, mut got) = (pool.acquire(1, m0)?, pool.acquire(1, m0)?);
    // the inputs in an order unlike their places
    xs.sort_by_key(|x| (x.buf.buf.dptr() as usize / 4096).wrapping_mul(0x9E37_79B1) % 1009);
    for (c, x) in xs.iter_mut().chain([&mut acc]).enumerate() {
        x.get_mut().ok_or("shared")?.buf.buf.upload_at(&ex.compute, 0, &uniform(&primes, n, 0xACC + c as u64))?;
    }
    let start = uniform(&primes, n, 0xF00);
    let bytes = n * std::mem::size_of::<W>();
    let lo = xs.iter().map(|x| x.buf.buf.dptr() as usize).min().ok_or("xs")?;
    let at: Vec<usize> = xs.iter().map(|x| (x.buf.buf.dptr() as usize - lo) / bytes).collect();
    for &(level, top) in &levels {
        let meta = CtMeta { level, ..m0 };
        for x in xs.iter_mut().chain([&mut acc, &mut want, &mut got]) {
            x.get_mut().ok_or("shared")?.meta = meta;
        }
        let cases: &[usize] = if time { &[16] } else { &[2, 7, 16, 17] };
        for &k in cases {
            // (the last k keys: a conjugation is in every case)
            let f = LINKS - k;
            let xr: Vec<&Ct<'_, W>> = xs[f..].iter().map(|x| &**x).collect();
            let src = AccSrc::new(&arena, &ex.compute, &lay, top, &at[f..])?;
            if time {
                if ![6, 8, 9].contains(&(top + 1)) {
                    continue;
                }
                let o = got.get_mut().ok_or("shared")?;
                let mut ms = [0f64; 2];
                for (i, s) in [None, Some(&src)].into_iter().enumerate() {
                    let mut v = vec![];
                    for _ in 0..9 {
                        let (t0, t1) = (Event::timing(&dev)?, Event::timing(&dev)?);
                        t0.record(&ex.compute)?;
                        for _ in 0..10 {
                            rotate::rotate_acc(&ctx, &mut ex, kc, &sh, &kgs[f..], Some(&acc), &xr, &gal[f..], &st[f..], s, o)?;
                        }
                        t1.record(&ex.compute)?;
                        t1.sync()?;
                        v.push(t0.elapsed_ms(&t1)? as f64 / 10.0);
                    }
                    v.sort_by(|a, b| a.total_cmp(b));
                    ms[i] = v[4];
                }
                println!("[rotacc] {name} {} level {level} ({} limbs), {k} inputs: one by one {:.3} ms, grouped {:.3} ms (-{:.3} ms, x{:.2})", if dense { "stored" } else { "packed" }, top + 1, ms[0], ms[1], ms[0] - ms[1], ms[0] / ms[1]);
                continue;
            }
            for onto_out in [false, true] {
                let mut r = vec![];
                let before = rotate::acc_grouped();
                for (o, s) in [(&mut want, None), (&mut got, Some(&src))] {
                    let o = o.get_mut().ok_or("shared")?;
                    o.buf.buf.upload_at(&ex.compute, 0, &start)?;
                    o.meta = meta;
                    rotate::rotate_acc(&ctx, &mut ex, kc, &sh, &kgs[f..], if onto_out { None } else { Some(&acc) }, &xr, &gal[f..], &st[f..], s, o)?;
                    r.push((rows(&ex, o, top)?, o.meta));
                }
                assert_eq!(rotate::acc_grouped() - before, k as u64, "the grouped path did not run");
                assert!(r[0] == r[1], "{name} level {level}: {k} inputs, onto the output {onto_out}: words differ");
            }
        }
        if !time {
            // both lanes at once: the first 16 inputs on one, the last 16 on the other, three sums each
            let (fa, fb) = (0usize, LINKS - 16);
            let mut alone = vec![];
            let mut srcs = vec![];
            for f in [fa, fb] {
                let xr: Vec<&Ct<'_, W>> = xs[f..f + 16].iter().map(|x| &**x).collect();
                let o = want.get_mut().ok_or("shared")?;
                rotate::rotate_acc(&ctx, &mut ex, kc, &sh, &kgs[f..f + 16], Some(&acc), &xr, &gal[f..f + 16], &st[f..f + 16], None, o)?;
                alone.push(rows(&ex, o, top)?);
                srcs.push(AccSrc::new(&arena, &ex.compute, &lay, top, &at[f..f + 16])?);
            }
            ex.compute.sync()?;
            let before = rotate::acc_grouped();
            for _ in 0..3 {
                for (e, f, s, o) in [(&mut ex, fa, &srcs[0], &mut want), (&mut side, fb, &srcs[1], &mut got)] {
                    let xr: Vec<&Ct<'_, W>> = xs[f..f + 16].iter().map(|x| &**x).collect();
                    rotate::rotate_acc(&ctx, e, kc, &sh, &kgs[f..f + 16], Some(&acc), &xr, &gal[f..f + 16], &st[f..f + 16], Some(s), o.get_mut().ok_or("shared")?)?;
                }
            }
            assert_eq!(rotate::acc_grouped() - before, 96, "the grouped path did not run on both lanes");
            assert!(rows(&ex, &want, top)? == alone[0] && rows(&side, &got, top)? == alone[1], "{name} level {level}: two lanes at once: words differ");
            // a run on the side lane writes none of the main lane's workspaces
            let mark = |len: usize| vec![0x5A5A_5A5Au32; len];
            let (d, c, x, v) = (ex.ks.digits.len(), ex.scratch.buf.len(), ex.ks.ext.buf.len(), ex.ks.conv.buf.len());
            ex.ks.digits.upload_at(&ex.compute, 0, &mark(d))?;
            ex.scratch.buf.upload_at(&ex.compute, 0, &mark(c))?;
            ex.ks.ext.buf.upload_at(&ex.compute, 0, &mark(x))?;
            ex.ks.conv.buf.upload_at(&ex.compute, 0, &mark(v))?;
            ex.compute.sync()?;
            let xr: Vec<&Ct<'_, W>> = xs[fb..fb + 16].iter().map(|x| &**x).collect();
            rotate::rotate_acc(&ctx, &mut side, kc, &sh, &kgs[fb..fb + 16], Some(&acc), &xr, &gal[fb..fb + 16], &st[fb..fb + 16], Some(&srcs[1]), got.get_mut().ok_or("shared")?)?;
            assert!(rows(&side, &got, top)? == alone[1]);
            for b in [ex.ks.digits.download_range(&ex.compute, 0, d)?, ex.scratch.buf.download_range(&ex.compute, 0, c)?, ex.ks.ext.buf.download_range(&ex.compute, 0, x)?, ex.ks.conv.buf.download_range(&ex.compute, 0, v)?] {
                assert!(b.iter().all(|&w| w == 0x5A5A_5A5A), "{name} level {level}: the side lane wrote a main lane workspace");
            }
        }
        // the output in an input's place, last: the input is lost
        if !time {
            let k = 7;
            let src = AccSrc::new(&arena, &ex.compute, &lay, top, &at[..k])?;
            let keep = xs[3].buf.buf.download_range(&ex.compute, 0, lay.ct_words())?;
            let mut r = vec![];
            for s in [None, Some(&src)] {
                // SAFETY: the output is written by the last launch only, after every read of the inputs
                let o: &mut Ct<'_, W> = unsafe { &mut *(xs[3].get_mut().ok_or("shared")? as *mut Ct<'_, W>) };
                let xr: Vec<&Ct<'_, W>> = xs[..k].iter().map(|x| &**x).collect();
                rotate::rotate_acc(&ctx, &mut ex, kc, &sh, &kgs[..k], Some(&acc), &xr, &gal[..k], &st[..k], s, o)?;
                r.push(rows(&ex, o, top)?);
                o.buf.buf.upload_at(&ex.compute, 0, &keep)?;
                o.meta = meta;
            }
            assert!(r[0] == r[1], "{name} level {level}: output in input 3's place: words differ");
            println!("[rotacc] {name} {} band {band:?} level {level} ({} limbs): grouped = one by one, word for word", if dense { "dense" } else { "packed" }, top + 1);
        }
    }
    ex.compute.sync()?;
    Ok(())
}

#[test]
fn words() -> Res<()> {
    for name in ["n32sph", "n32a4"] {
        run(name, true, None, false)?;
        run(name, false, Some(12), false)?;
    }
    // banded dense keys: stored `a` in slot order with PC_KEYS_STORED_BANDS=1, else read in place from the seed
    run("n32sph", true, Some(12), false)
}

#[test]
#[ignore = "GPU"]
fn speed() -> Res<()> {
    run("n32sph", true, Some(12), true)?;
    run("n32sph", false, Some(12), true)
}
