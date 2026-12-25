//! Product sums with their operands' rescales in batches (`PC_MSUM_GROUP`: `Ops::mult_sum_by`).
//! - `words`: batches of 2, 3 and 8 against pair by pair, word for word with the same metadata: both operands with a rescale pending
//!   (softmax x V: 32 pairs, 9 limbs left), one of the two (Q K^T: 8 pairs, the rescaled one on either side), a rescale with a
//!   folded scalar; operands in consecutive places and scattered; the operands left as they were;
//! - `speed` (GPU only, `--ignored`): device ms of both at the decode's sizes.
//!   Both run on the host device (`PERSEUS_DEVICE=cpu`) or a GPU.
use pc_core::keys::SecretKey;
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Device, Event};
use pc_gpu::keygen::{test_prng, KeyGen};
use pc_gpu::keys::{DevSecret, KeySet, KeySetSpec, KskLayout};
use pc_gpu::ks::{KeyGroup, KsPlans, KsWork, KskSource};
use pc_gpu::ops::{msum_grouped, GroupBy, Ops, OpsCfg, GROUP_ROWS};
use pc_gpu::rotate::KsCfg;
use pc_gpu::{Context, Ct, CtPool, Executor, MemCfg, MemPlan, PoolClass};
use pc_shadow::{BtsConfig, CtMeta, Quirks, Shadow, ShadowConfig};
use std::sync::Arc;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const PAIRS: usize = 32;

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

fn run(name: &str, time: bool) -> Res<()> {
    let dev = Device::open()?;
    let chain = Chain::generate(&ChainSpec::preset(name)?)?;
    let (n, primes) = (chain.n, chain.primes());
    let spec = KeySetSpec { relin: true, conj: false, rots: vec![], encaps: false, lean: None };
    let layout = KskLayout::packed_for::<W>(&chain)?;
    let shapes: Vec<_> = spec.keys(&chain)?.into_iter().map(|(_, s)| s).collect();
    let cfg = MemCfg { k_max: 8, pool: vec![PoolClass { k: 1, count: 2 * PAIRS + 3 }], events: 16, scratch_cts: 2 };
    let mut plan = MemPlan::build::<W, M>(&chain, cfg)?;
    let lay = plan.lay;
    let ocfg = OpsCfg::default();
    Ops::<W>::reserve(&mut plan, &ocfg);
    plan.reserve("ks.plans", KsPlans::bytes::<W>(&chain, 8)?);
    plan.reserve("keys", spec.bytes::<W>(&chain, layout)?);
    plan.reserve("keygen", KeyGen::<W>::bytes(&lay, &shapes));
    plan.reserve("secret", DevSecret::<W>::bytes(&lay));
    plan.reserve("ks.regen_a", KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    plan.reserve("ks.groups", KeyGroup::bytes(1, true));
    let arena = plan.allocate(&dev)?;
    let mut ex = Executor::<W>::new(&dev, &arena, &plan)?;
    ex.ks.carve_regen(&arena, &lay)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &plan)?;
    let pool = CtPool::<W>::new(&arena, &plan)?;
    let mut ops = Ops::new(&arena, &dev, &ex.compute, &ctx, ocfg)?;
    let kp = KsPlans::new(&arena, &ex.compute, &ctx, 8)?;
    let mut keys = KeySet::<W>::carve(&arena, &chain, &spec, layout)?;
    let mut prng = test_prng(0x5a);
    let sk = SecretKey::sample(&mut prng, n)?;
    let mut sec = DevSecret::<W>::carve(&arena, lay)?;
    sec.load(&ctx, &ex.compute, &sk)?;
    KeyGen::<W>::new(&arena, &ex.compute, &chain, &shapes)?.generate_set(&ctx, &mut ex, &sec, &mut keys, &mut prng)?;
    let key = KeyGroup::new(&arena, &ex.compute, n, &[keys.relin()?], ex.ks.stage_ptrs())?;
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let kc = KsCfg { plans: &kp, source: KskSource::Regen };
    let sf = |l: u32| -> Res<f64> { Ok(ctx.scale.sf(chain.top_at(l).ok_or("level")? as i32)?) };
    let meta = |l: u32, deg: u8| -> Res<CtMeta> { Ok(CtMeta { level: l, deg, nf: sf(l)?.powi(deg as i32), slots: (n / 2) as u32, tag: Default::default() }) };
    let m0 = meta(24, 1)?;
    let mut xs: Vec<_> = (0..2 * PAIRS).map(|_| pool.acquire(1, m0)).collect::<Result<_, _>>()?;
    let (mut want, mut got, mut tmp) = (pool.acquire(1, m0)?, pool.acquire(1, m0)?, pool.acquire(1, m0)?);
    xs.sort_by_key(|x| x.buf.buf.dptr() as usize);
    let step = lay.ct_words() * std::mem::size_of::<W>();
    let next = xs.windows(2).filter(|w| w[1].buf.buf.dptr() as usize - w[0].buf.buf.dptr() as usize == step).count();
    println!("[msum] {name}: {next} of {} operands right behind the one before", xs.len() - 1);
    assert!(next > PAIRS, "no consecutive places to test");
    let mut data = vec![];
    for (c, x) in xs.iter_mut().enumerate() {
        data.push(uniform(&primes, n, 0x3511 + c as u64));
        x.get_mut().ok_or("shared")?.buf.buf.upload_at(&ex.compute, 0, &data[c])?;
    }
    // (label, A's level and degree, B's, pairs, rescales)
    let cases = [("both rescaled", (42, 2), (42, 2), 32usize, 64usize), ("both rescaled, low", (24, 2), (24, 2), 9, 18), ("B rescaled", (26, 1), (24, 2), 8, 8), ("B scaled and rescaled", (26, 1), (24, 1), 8, 8)];
    for (label, a, b, np, resc) in cases {
        for shuffled in [false, true] {
            // B at the first places, A behind them; shuffled: anywhere
            let mut ord: Vec<usize> = (0..2 * np).collect();
            if shuffled {
                ord.sort_by_key(|&c| (c + 1).wrapping_mul(0x9E37_79B1) % 1009);
            }
            for j in 0..np {
                xs[ord[j]].get_mut().ok_or("shared")?.meta = meta(b.0, b.1)?;
                xs[ord[np + j]].get_mut().ok_or("shared")?.meta = meta(a.0, a.1)?;
            }
            // the last pair the other way round (Q K^T's first pair)
            let pairs: Vec<(&Ct<'_, W>, &Ct<'_, W>)> = (0..np).map(|j| if j + 1 == np { (&*xs[ord[j]], &*xs[ord[np + j]]) } else { (&*xs[ord[np + j]], &*xs[ord[j]]) }).collect();
            let t = tmp.get_mut().ok_or("shared")?;
            if time {
                let o = got.get_mut().ok_or("shared")?;
                let mut ms = vec![];
                for by in [0usize, 2, 3, 4, 7, 8].map(GroupBy::count).into_iter().chain([GroupBy { k: 4, rows: GROUP_ROWS }]) {
                    let mut v = vec![];
                    for _ in 0..9 {
                        let (t0, t1) = (Event::timing(&dev)?, Event::timing(&dev)?);
                        t0.record(&ex.compute)?;
                        for _ in 0..10 {
                            ops.mult_sum_by(&ctx, &mut ex, kc, &sh, &key, o, t, &pairs, by)?;
                        }
                        t1.record(&ex.compute)?;
                        t1.sync()?;
                        v.push(t0.elapsed_ms(&t1)? as f64 / 10.0);
                    }
                    v.sort_by(|a, b| a.total_cmp(b));
                    ms.push(v[4]);
                }
                println!("[msum] {name} {label}, {np} pairs, {}: pair by pair {:.3} ms, batches of 2 / 3 / 4 / 7 / 8: {:.3} / {:.3} / {:.3} / {:.3} / {:.3} ms; at most {GROUP_ROWS} rows of batches of 4: {:.3} ms (x{:.2})", if shuffled { "scattered" } else { "consecutive" }, ms[0], ms[1], ms[2], ms[3], ms[4], ms[5], ms[6], ms[0] / ms[6]);
                continue;
            }
            let w = want.get_mut().ok_or("shared")?;
            ops.mult_sum_by(&ctx, &mut ex, kc, &sh, &key, w, t, &pairs, GroupBy::count(0))?;
            let top = w.top(ctx.shape)?;
            let r0 = rows(&ex, w, top)?;
            assert!(r0.iter().any(|&x| x != 0));
            for g in [2usize, 3, 8] {
                let o = got.get_mut().ok_or("shared")?;
                o.buf.buf.upload_at(&ex.compute, 0, &data[0])?;
                let before = msum_grouped();
                ops.mult_sum_by(&ctx, &mut ex, kc, &sh, &key, o, t, &pairs, GroupBy::count(g))?;
                let ran = msum_grouped() - before;
                assert!(ran > 0 && (g < 8 || ran >= resc - 2), "{label}, batches of {g}: {ran} of {resc} rescales in batches");
                assert!(o.meta == w.meta && rows(&ex, o, top)? == r0, "{name} {label}, batches of {g}, scattered {shuffled}: words differ");
            }
            for (c, x) in xs.iter().enumerate().take(2 * np) {
                assert!(x.buf.buf.download_range(&ex.compute, 0, data[c].len())? == data[c], "operand {c} changed");
            }
            println!("[msum] {name} {label}, {np} pairs, {}: batches of 2, 3, 8 = pair by pair, word for word", if shuffled { "scattered" } else { "consecutive" });
        }
    }
    ex.compute.sync()?;
    Ok(())
}

#[test]
fn words() -> Res<()> {
    run("n32sph", false)
}

#[test]
#[ignore = "GPU"]
fn speed() -> Res<()> {
    run("n32sph", true)
}
