//! Independent rescales in one launch sequence (`PC_RS_GROUP`: `Ops::rescale_group`, `Rescaler::rescale_each`).
//! - `words_<chain>_<part>`: every fourth level each, all of a chain's cases between them (each part prints its own and the
//!   chain's count): 1 to 6 ciphertexts lying anywhere against `realize_to` / `level_to` / `level_like` one by one, word for word with the same
//!   metadata: a pending rescale, a scalar folded in, a limb drop on either side; two-prime and one-prime levels; outputs of
//!   their own and in place; the operands left as they were; operands of two levels refused;
//! - `speed` (GPU only, `--ignored`): device microseconds of both by kept rows and ciphertexts.
//!   Both run on the host device (`PERSEUS_DEVICE=cpu`) or a GPU.
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Device, Event};
use pc_gpu::ops::{GroupBy, Ops, OpsCfg, RescaleTo, GROUP_ROWS};
use pc_gpu::{Context, Ct, CtPool, Executor, MemCfg, MemPlan, PoolClass};
use pc_shadow::{BtsConfig, CtMeta, Quirks, Shadow, ShadowConfig};
use std::sync::Arc;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const K: usize = 6;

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

fn run(name: &str, part: Option<usize>) -> Res<()> {
    let time = part.is_none();
    let dev = Device::open()?;
    let chain = Chain::generate(&ChainSpec::preset(name)?)?;
    let (n, primes) = (chain.n, chain.primes());
    let cfg = MemCfg { k_max: 4, pool: vec![PoolClass { k: 1, count: 3 * K }], events: 16, scratch_cts: 2 };
    let mut plan = MemPlan::build::<W, M>(&chain, cfg)?;
    let ocfg = OpsCfg::default();
    Ops::<W>::reserve(&mut plan, &ocfg);
    let arena = plan.allocate(&dev)?;
    let mut ex = Executor::<W>::new(&dev, &arena, &plan)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &plan)?;
    let pool = CtPool::<W>::new(&arena, &plan)?;
    let mut ops = Ops::new(&arena, &dev, &ex.compute, &ctx, ocfg)?;
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let meta = |l: u32, deg: u8| -> Res<CtMeta> { Ok(CtMeta { level: l, deg, nf: ctx.scale.sf(chain.top_at(l).ok_or("level")? as i32)?.powi(deg as i32), slots: (n / 2) as u32, tag: Default::default() }) };
    let mut all: Vec<_> = (0..3 * K).map(|_| pool.acquire(1, meta(20, 1)?).map_err(Into::into)).collect::<Res<_>>()?;
    // operands, outputs of both ways, all mixed up
    all.sort_by_key(|x| (x.buf.buf.dptr() as usize).wrapping_mul(0x9E37_79B1) >> 7 & 0xffff);
    let mut want = all.split_off(2 * K);
    let mut got = all.split_off(K);
    let mut xs = all;
    let mut data = vec![];
    for (c, x) in xs.iter_mut().enumerate() {
        data.push(uniform(&primes, n, 0x77 + c as u64));
        x.get_mut().ok_or("shared")?.buf.buf.upload_at(&ex.compute, 0, &data[c])?;
    }
    let mut drops = std::collections::BTreeSet::new();
    let (mut cases, mut total) = (0, 0);
    let unit = ctx.shape.unit;
    let levels: Vec<u32> = if time { vec![4, 16, 28, 36, 42] } else { (0..60).step_by(unit as usize).collect() };
    for (at, l) in levels.into_iter().enumerate() {
        let Some(top) = chain.top_at(l) else { continue };
        let Some(d) = ctx.chain.drop_at(top) else { continue };
        // (label, degree, targets of the first and the other operands)
        for (label, deg, to) in [("pending", 2u8, None), ("scaled", 1, Some([l + unit, l + unit])), ("scaled, dropped", 1, Some([l + 3 * unit, l + 2 * unit])), ("like", 2, Some([l + unit, l + unit]))] {
            let m = meta(l, deg)?;
            for x in xs.iter_mut() {
                x.get_mut().ok_or("shared")?.meta = m;
            }
            // (a value one level down on a scale of its own, after a scalar product)
            let like = meta(l + unit, 1).map(|m| CtMeta { nf: m.nf * (1.0 + 3e-9), ..m });
            if label == "like" && like.is_err() {
                continue;
            }
            let level = |c: usize| match (to, &like) {
                (Some(_), Ok(m)) if label == "like" => RescaleTo::Like(*m, 1),
                (Some(t), _) => RescaleTo::Level(t[(c > 0) as usize]),
                _ => RescaleTo::Pay,
            };
            let ks = if time { 1..=4 } else { 1..=K };
            for k in ks {
                let lv: Vec<RescaleTo> = (0..k).map(level).collect();
                if !Ops::<W>::rescale_group_ok(&sh, &vec![m; k], &lv) {
                    continue;
                }
                total += 1;
                if part.is_some_and(|p| at % PARTS != p) {
                    continue;
                }
                let src: Vec<_> = xs[..k].iter().map(|x| (x.buf.r(), x.meta)).collect();
                if time {
                    let mut us = vec![];
                    for grouped in [false, true] {
                        let mut v = vec![];
                        for _ in 0..9 {
                            let (t0, t1) = (Event::timing(&dev)?, Event::timing(&dev)?);
                            t0.record(&ex.compute)?;
                            for _ in 0..20 {
                                if grouped {
                                    let out: Vec<_> = got[..k].iter_mut().map(|o| Ok(o.get_mut().ok_or("shared")?.buf.w())).collect::<Res<_>>()?;
                                    ops.rescale_group(&ctx, &mut ex, &sh, &out, &src, &lv, GroupBy::count(4))?.ok_or("refused")?;
                                } else {
                                    for c in 0..k {
                                        let w = want[c].get_mut().ok_or("shared")?;
                                        match lv[c] {
                                            RescaleTo::Level(t) => ops.level_to(&ctx, &mut ex, &sh, w, &xs[c], t)?,
                                            RescaleTo::Like(m, n) => ops.level_like(&ctx, &mut ex, &sh, w, &xs[c], &m, n)?,
                                            RescaleTo::Pay => ops.realize_to(&ctx, &mut ex, &sh, w, &xs[c])?,
                                        }
                                    }
                                }
                            }
                            t1.record(&ex.compute)?;
                            t1.sync()?;
                            v.push(t0.elapsed_ms(&t1)? as f64 * 1e3 / 20.0);
                        }
                        v.sort_by(|a, b| a.total_cmp(b));
                        us.push(v[4]);
                    }
                    println!("[rsgroup] {name} level {l} ({} rows each, {d} dropped) {label}, {k} ciphertexts: one by one {:.1} us, together {:.1} us (x{:.2})", 2 * (top + 1 - d), us[0], us[1], us[0] / us[1]);
                    continue;
                }
                let mut refs = vec![];
                for c in 0..k {
                    let w = want[c].get_mut().ok_or("shared")?;
                    match lv[c] {
                        RescaleTo::Level(t) => ops.level_to(&ctx, &mut ex, &sh, w, &xs[c], t)?,
                        RescaleTo::Like(m, n) => ops.level_like(&ctx, &mut ex, &sh, w, &xs[c], &m, n)?,
                        RescaleTo::Pay => ops.realize_to(&ctx, &mut ex, &sh, w, &xs[c])?,
                    }
                    let t = w.top(ctx.shape)?;
                    refs.push((rows(&ex, w, t)?, w.meta, t));
                }
                for (inplace, by) in [(false, GroupBy::count(4)), (true, GroupBy::count(4)), (true, GroupBy { k: 4, rows: GROUP_ROWS })] {
                    if by.rows == GROUP_ROWS && k != 4 {
                        continue;
                    }
                    let mut out = vec![];
                    for (c, o) in got[..k].iter_mut().enumerate() {
                        let o = o.get_mut().ok_or("shared")?;
                        o.buf.buf.upload_at(&ex.compute, 0, &data[if inplace { c } else { K - 1 - c }])?;
                        out.push(o.buf.w());
                    }
                    let from: Vec<_> = if inplace { got[..k].iter().map(|o| (o.buf.r(), m)).collect() } else { src.clone() };
                    let ms = ops.rescale_group(&ctx, &mut ex, &sh, &out, &from, &lv, by)?.ok_or("refused")?;
                    for c in 0..k {
                        assert!(ms[c] == refs[c].1, "{name} level {l} {label}: metadata of {c} of {k}");
                        assert!(rows(&ex, &got[c], refs[c].2)? == refs[c].0, "{name} level {l} {label}, {c} of {k}, in place {inplace}: words differ");
                    }
                }
                drops.insert(d);
                cases += 1;
            }
        }
    }
    if !time {
        for (c, x) in xs.iter().enumerate() {
            assert!(x.buf.buf.download_range(&ex.compute, 0, data[c].len())? == data[c], "operand {c} changed");
        }
        let (a, b) = (meta(10, 2)?, meta(12, 2)?);
        assert!(!Ops::<W>::rescale_group_ok(&sh, &[a, b], &[RescaleTo::Pay, RescaleTo::Pay]), "two levels in one group");
        let expect = if name == "n32" { 492 } else { 511 };
        println!("[rsgroup] {name} part {}: {cases} of {total} groups = one by one, word for word; primes dropped {drops:?}", part.unwrap_or(0));
        assert!(cases > 100 && total == expect, "{cases} cases of this part, {total} of {expect} in all");
    }
    ex.compute.sync()?;
    Ok(())
}

/// The parts of a chain's levels, and every group its levels, labels and sizes make.
const PARTS: usize = 4;
macro_rules! words {
    ($($name:ident: $chain:literal, $part:literal;)*) => { $(
        #[test]
        fn $name() -> Res<()> {
            run($chain, Some($part))
        }
    )* };
}
words! {
    words_n32_0: "n32", 0;
    words_n32_1: "n32", 1;
    words_n32_2: "n32", 2;
    words_n32_3: "n32", 3;
    words_n32sph_0: "n32sph", 0;
    words_n32sph_1: "n32sph", 1;
    words_n32sph_2: "n32sph", 2;
    words_n32sph_3: "n32sph", 3;
}

/// The rows of a launch decide its ciphertexts (RTX PRO 6000: 3 x 42, 4 x 28 and 4 x 18 rows gain, 2 x 66 and 2 x 90 do not).
#[test]
fn by_rows() {
    let by = GroupBy { k: 4, rows: GROUP_ROWS };
    assert_eq!([18, 28, 42, 64, 66, 90].map(|r| by.of(r)), [4, 4, 3, 2, 1, 1]);
    assert_eq!(GroupBy::count(4).of(90), 4);
    assert_eq!(GroupBy::count(0).of(18), 1);
}

#[test]
#[ignore = "GPU"]
fn speed() -> Res<()> {
    run("n32sph", None)
}
