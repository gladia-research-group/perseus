//! Streamed-weight coefficient sums (`coeff_sum`, coeffrows.cuh), GPU (run through tools/gpu.sh, `--ignored
//! --test-threads=1`): the two-pass rounding (one round(f * scale) per coefficient, then a residue per limb) and the
//! split product pass (2 or 4 warps per segment) must give the one-pass, one-warp kernel's output word for word, and
//! the same overflow count, on n32sph at 1..all limbs, 1..32 terms, with and without accumulation; that kernel must
//! give the host kernels' (pc-host, the reference of `PERSEUS_DEVICE=cpu`) words on a subset. The rows mix uniform
//! values, exact ties of the rounding (both signs), zeros of both signs, values past the int64 range at the scale
//! (clamped and counted), infinities and NaNs. Prints the device time per launch at the ResNet-18 shape (32 terms, 6
//! limbs) for each path, and per term and sum for K sums over the same 32 term ciphertexts run as one launch each or
//! in chunks of c terms interleaved over the sums (a chunk's ciphertexts read once from memory). Sums over the same
//! terms in one launch (CoeffArgs::m, ABI 31) must give the words of one launch per sum, on the device and the host.
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Compute, Device, Event};
use pc_gpu::{Context, Executor, MemCfg, MemPlan, PoolClass};
use pc_kernels::args::{CoeffArgs, COEFF_MAXL, COEFF_MAXM, COEFF_MAXT};
use std::ffi::c_void;

type W = u32;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// Sums over the same terms in the schedule timing (outputs).
const K: usize = 4;

#[derive(Clone, Copy, Debug)]
struct Case {
    /// scale 2^sb
    sb: i32,
    terms: usize,
    limbs: usize,
    acc: bool,
}

fn xorshift(mut s: u64) -> impl FnMut() -> u64 {
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

/// Every case's output words (both parts, all rows; sums 0..|m| one after the other) and overflow count for each
/// `paths` entry (CoeffArgs::pad, m): m > 0 = one launch of m sums, m < 0 = one launch per sum (|m| > 1: the case's
/// terms capped at MAXT / |m|; sum k's rows shifted by 5 k), on `dev`: rows (32 x N float32, coefficient k's class
/// k % 16: ties, huge, zeros, inf / NaN, else |f * scale| < 2^44), term ciphertexts and the outputs' starting words
/// drawn from seeds of the case (the same on every device). Each entry also counts the words that differ from path
/// `refs[j]`'s (an earlier path of the same length; itself: 0); the words are kept where `keep(case, path)` (the others
/// dropped after their case: the whole set is tens of GB). With `time`, prints the timings of the module doc.
type Got = Vec<Vec<(Option<Vec<W>>, u64, usize)>>;
fn sums(dev: &Device, cases: &[Case], paths: &[(i32, i32)], refs: &[usize], keep: &dyn Fn(usize, usize) -> bool, time: bool) -> Res<Got> {
    let chain = Chain::generate(&ChainSpec::preset("n32sph")?)?;
    let lay = pc_gpu::Layout::from_chain(&chain);
    let (n, pw) = (lay.n, lay.poly_words());
    let lmax = chain.q.len().min(COEFF_MAXL);
    let mut plan = MemPlan::build::<W, Barrett64>(&chain, MemCfg { k_max: 1, pool: vec![PoolClass { k: 1, count: 1 }], events: 4, scratch_cts: 1 })?;
    let scratch_words = COEFF_MAXT * lmax * n + 2 * COEFF_MAXT * n;
    plan.reserve("t.rows", COEFF_MAXT * n * 4);
    plan.reserve("t.cts", COEFF_MAXT * 2 * pw * 4);
    plan.reserve("t.out", K * 2 * pw * 4);
    plan.reserve("t.scratch", scratch_words * 4);
    plan.reserve("t.ovf", 64);
    let arena = plan.allocate(dev)?;
    let ex = Executor::<W>::new(dev, &arena, &plan)?;
    let ctx = Context::<W, Barrett64>::new(&arena, &ex.copy, chain.clone(), &plan)?;
    let s = &ex.compute;
    let mut rows = arena.alloc::<Compute, W>("t.rows", COEFF_MAXT * n)?;
    let mut cts = arena.alloc::<Compute, W>("t.cts", COEFF_MAXT * 2 * pw)?;
    let mut out = arena.alloc::<Compute, W>("t.out", K * 2 * pw)?;
    let mut scratch = arena.alloc::<Compute, W>("t.scratch", scratch_words)?;
    let mut ovf = arena.alloc::<Compute, u64>("t.ovf", 1)?;
    let primes = chain.primes();
    let uniform = |seed: u64, len: usize| {
        let mut g = xorshift(seed);
        (0..len).map(|i| (g() % primes[(i % pw) / n]) as W).collect::<Vec<W>>()
    };
    for t in 0..COEFF_MAXT {
        cts.upload_at(s, t * 2 * pw, &uniform(0xC0EF + t as u64, 2 * pw))?;
    }
    let (rb, cb, ob) = (rows.vptr() as usize, cts.vptr() as usize, out.vptr_mut() as usize);
    let (ovf_p, scr_p) = (ovf.dptr_mut(), scratch.vptr_mut());
    // terms first.. of the term order (i * 7 + 3) mod MAXT (reversed w.r.t. the buffers), output o's rows shifted by 5 o
    let args = |c: &Case, o: usize, pad: i32, first: usize| {
        let mut a = CoeffArgs {
            scratch: scr_p,
            out: (ob + o * 2 * pw * 4) as *mut c_void,
            fw: ctx.ntt.fw.vptr(),
            fws: ctx.ntt.fws.vptr(),
            pr: ctx.pr(),
            overflow: ovf_p,
            part_stride: pw as u64,
            scale: 2f64.powi(c.sb),
            n: c.terms as i32,
            l: c.limbs as i32,
            accumulate: c.acc as i32,
            pad,
            rows: [std::ptr::null(); COEFF_MAXT],
            ct: [std::ptr::null(); COEFF_MAXT],
            outs: [std::ptr::null_mut(); COEFF_MAXM],
            m: 0,
            pad2: 0,
        };
        for i in 0..c.terms {
            let t = ((first + i) * 7 + 3) % COEFF_MAXT;
            a.rows[i] = (rb + ((t + 5 * o) % COEFF_MAXT) * n * 4) as *const f32;
            a.ct[i] = (cb + t * 2 * pw * 4) as *const c_void;
        }
        a
    };
    // outputs 0..m of one launch (sum k: output k's rows, at output k)
    let multi = |c: &Case, m: usize, pad: i32, first: usize| {
        let mut a = args(c, 0, pad, first);
        a.m = m as i32;
        for k in 0..m {
            let b = args(c, k, pad, first);
            a.outs[k] = b.out;
            a.rows[k * c.terms..(k + 1) * c.terms].copy_from_slice(&b.rows[..c.terms]);
        }
        a
    };
    let launch = |a: &CoeffArgs| -> Res<()> {
        // SAFETY: rows, term ciphertexts, outputs and scratch are the sizes the kernel reads / writes at n <= MAXT, L <= lmax
        let rc = unsafe { (ctx.table.coeff_sum)(a, s.raw()) };
        if rc != 0 {
            return Err(format!("coeff_sum launch: {rc}").into());
        }
        Ok(())
    };
    let mut res = Vec::with_capacity(cases.len());
    let mut sb_rows = None;
    for (ci, c) in cases.iter().enumerate() {
        assert!(c.limbs <= lmax && c.terms <= COEFF_MAXT, "{c:?}");
        if sb_rows != Some(c.sb) {
            for t in 0..COEFF_MAXT {
                let mut g = xorshift(0x5EED ^ (c.sb as u64) << 32 ^ (t as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let f: Vec<W> = (0..n)
                    .map(|k| {
                        let x = g();
                        let v = match k % 16 {
                            // (2j + 1) / 2^(sb + 1): f * scale = j + 1/2 exactly
                            0 | 1 => (2.0 * ((x >> 8) % (1 << 22)) as f64 + 1.0) * 2f64.powi(-c.sb - 1),
                            // past the int64 range at the scale (clamped), or just under the bound
                            2 => 2f64.powi(64 - c.sb) * (1.0 + ((x >> 8) % 1000) as f64 / 100.0),
                            3 => 9.0e18 * 2f64.powi(-c.sb),
                            4 => 0.0,
                            5 => [f64::INFINITY, f64::NAN, 0.0, 0.0][((x >> 8) % 4) as usize],
                            _ => ((x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * 2f64.powi(44 - c.sb),
                        };
                        ((if x & 1 == 1 { -v } else { v }) as f32).to_bits()
                    })
                    .collect();
                rows.upload_at(s, t * n, &f)?;
            }
            sb_rows = Some(c.sb);
        }
        let start = uniform(0x57A7 ^ (c.sb as u64) << 8 ^ (c.terms as u64) << 16 ^ (c.limbs as u64) << 24 ^ (c.acc as u64) << 32, 2 * pw);
        let mut per: Vec<(Option<Vec<W>>, u64, usize)> = Vec::with_capacity(paths.len());
        for (j, &(pad, m)) in paths.iter().enumerate() {
            let k = m.unsigned_abs() as usize;
            let cm = Case { terms: if k > 1 { c.terms.min(COEFF_MAXT / k) } else { c.terms }, ..*c };
            for o in 0..k {
                out.upload_at(s, o * 2 * pw, &start)?;
            }
            ovf.zero(s)?;
            if m > 1 {
                launch(&multi(&cm, k, pad, 0))?;
            } else {
                for o in 0..k {
                    launch(&args(&cm, o, pad, 0))?;
                }
            }
            let v = out.download_range(s, 0, k * 2 * pw)?;
            let bad = if refs[j] == j { 0 } else { v.iter().zip(per[refs[j]].0.as_ref().expect("a reference before its paths")).filter(|(a, b)| a != b).count() };
            per.push((Some(v), ovf.download(s)?[0], bad));
        }
        for (j, p) in per.iter_mut().enumerate() {
            if !keep(ci, j) {
                p.0 = None;
            }
        }
        res.push(per);
    }
    if time {
        // device time per launch, median of 5 batches of 100
        for &(nt, l) in &[(COEFF_MAXT, 6usize), (16, 6), (8, 6), (4, 6), (COEFF_MAXT, 12)] {
            let mut line = format!("[coeffrows_exact] time n {nt} L {l}:");
            for pad in [3, 2, 4, 6, 0, 8, 16, 24] {
                let a = args(&Case { sb: 30, terms: nt, limbs: l, acc: true }, 0, pad, 0);
                let mut ts = Vec::new();
                for _ in 0..5 {
                    let (e0, e1) = (Event::timing(dev)?, Event::timing(dev)?);
                    e0.record(s)?;
                    for _ in 0..100 {
                        launch(&a)?;
                    }
                    e1.record(s)?;
                    e1.sync()?;
                    ts.push(e0.elapsed_ms(&e1)? as f64 * 1e3 / 100.0);
                }
                ts.sort_by(|a, b| a.total_cmp(b));
                line.push_str(&format!(" pad {pad} {:.1} us,", ts[2]));
            }
            println!("{line}");
        }
        // K sums over the same 32 term ciphertexts (6 limbs, default path): chunks of c terms, chunk-major over the sums
        for c in [32, 16, 8, 4] {
            let mut ts = Vec::new();
            for _ in 0..5 {
                let (e0, e1) = (Event::timing(dev)?, Event::timing(dev)?);
                e0.record(s)?;
                for _ in 0..20 {
                    for ch in 0..COEFF_MAXT / c {
                        for o in 0..K {
                            launch(&args(&Case { sb: 30, terms: c, limbs: 6, acc: ch > 0 }, o, 0, ch * c))?;
                        }
                    }
                }
                e1.record(s)?;
                e1.sync()?;
                ts.push(e0.elapsed_ms(&e1)? as f64 * 1e3 / 20.0);
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            println!("[coeffrows_exact] schedule {K} sums x 32 terms, chunks of {c:>2}: {:.1} us ({:.2} us per term and sum)", ts[2], ts[2] / (K * COEFF_MAXT) as f64);
        }
        // the same K sums as launches of m sums (CoeffArgs::m) over chunks of MAXT / m terms (pad 0, then 3 limbs a
        // column-pass block)
        for (m, pad) in [(2, 0), (4, 0), (2, 16), (4, 16), (4, 24)] {
            let c = COEFF_MAXT / m;
            let mut ts = Vec::new();
            for _ in 0..5 {
                let (e0, e1) = (Event::timing(dev)?, Event::timing(dev)?);
                e0.record(s)?;
                for _ in 0..20 {
                    for ch in 0..COEFF_MAXT / c {
                        for k0 in (0..K).step_by(m) {
                            let mut a = multi(&Case { sb: 30, terms: c, limbs: 6, acc: ch > 0 }, m, pad, ch * c);
                            for k in 0..m {
                                a.outs[k] = args(&Case { sb: 30, terms: c, limbs: 6, acc: false }, k0 + k, 0, 0).out;
                            }
                            launch(&a)?;
                        }
                    }
                }
                e1.record(s)?;
                e1.sync()?;
                ts.push(e0.elapsed_ms(&e1)? as f64 * 1e3 / 20.0);
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            println!("[coeffrows_exact] schedule {K} sums x 32 terms, {m} sums a launch (pad {pad}), chunks of {c:>2}: {:.1} us ({:.2} us per term and sum)", ts[2], ts[2] / (K * COEFF_MAXT) as f64);
        }
    }
    Ok(res)
}

#[test]
#[ignore = "GPU: tools/gpu.sh <log> <coeffrows_exact test binary> --ignored --test-threads=1"]
fn two_pass_and_split_sums_match_the_one_pass_kernel() -> Res<()> {
    let lmax = Chain::generate(&ChainSpec::preset("n32sph")?)?.q.len().min(COEFF_MAXL);
    let mut cases = vec![];
    for sb in [30, 41] {
        for limbs in [1, 2, 3, 4, 6, 7, 12, 28, lmax] {
            for terms in [1, 5, COEFF_MAXT] {
                for acc in [false, true] {
                    cases.push(Case { sb, terms, limbs, acc });
                }
            }
        }
    }
    // the references (pad 3: one-pass rounding, one warp per segment; one launch per sum) and the paths compared with
    // each: every pad of one sum, then m sums in one launch (pads 0, 2, 3, 6)
    // (pads 8, 16, 24: the column passes of 2, 3, 6 limbs a block)
    let paths = [(3, 1), (0, 1), (1, 1), (2, 1), (4, 1), (6, 1), (8, 1), (16, 1), (24, 1), (3, -2), (0, 2), (3, 2), (16, 2), (3, -3), (0, 3), (6, 3), (3, -4), (0, 4), (2, 4), (3, 4), (6, 4), (8, 4), (24, 4)];
    // (the per-sum launches (3, -m) are the references of the m-sum paths: their own, not (3, 1)'s, whose terms are
    // not capped)
    let refs: Vec<usize> = paths.iter().enumerate().map(|(i, &(_, m))| if m < 0 { i } else { paths.iter().position(|&q| q == (3, if m > 1 { -m } else { 1 })).unwrap() }).collect();
    let dev = Device::open()?;
    // the host comparison's subset (below) keeps its words of the paths (3, 1) and (3, -4)
    let sub: Vec<usize> = (0..cases.len()).filter(|&i| [1, 3, 6, 28].contains(&cases[i].limbs) && cases[i].terms != 5).collect();
    let r4 = paths.iter().position(|&q| q == (3, -4)).unwrap();
    let got = sums(&dev, &cases, &paths, &refs, &|ci, j| (j == 0 || j == r4) && sub.contains(&ci), !dev.is_host())?;
    let mut bad_total = 0;
    for (c, per) in cases.iter().zip(&got) {
        for (i, (path, (_, cnt, bad))) in paths.iter().zip(per).enumerate() {
            if refs[i] == i {
                continue;
            }
            let (c_want, bad) = (&per[refs[i]].1, *bad);
            if bad > 0 || cnt != c_want {
                println!("[coeffrows_exact] {c:?} (pad, m) {path:?}: {bad} words differ, overflow {cnt} vs {c_want}");
            }
            bad_total += bad + (cnt != c_want) as usize;
        }
    }
    let n_cmp = (0..paths.len()).filter(|&i| refs[i] != i).count();
    println!("[coeffrows_exact] {} cases x {n_cmp} paths vs the one-pass kernel: {bad_total} mismatches; clamped coefficients counted {}", cases.len(), got.iter().map(|p| p[0].1).sum::<u64>());
    // the one-pass kernel vs the host kernels, on a subset (a thread of its own: the host device is per thread)
    let sub_cases: Vec<Case> = sub.iter().map(|&i| cases[i]).collect();
    // (the host's 4 sums in one launch against the device's one launch per sum)
    let host = std::thread::spawn(move || sums(&Device::open_host(), &sub_cases, &[(3, 1), (3, 4)], &[0, 1], &|_, _| true, false).map_err(|e| e.to_string())).join().map_err(|_| "host thread panicked")??;
    let mut bad_host = 0;
    for (&i, h) in sub.iter().zip(&host) {
        for (j, d) in [(0, 0), (1, r4)] {
            let (hw, dw) = (h[j].0.as_ref().unwrap(), got[i][d].0.as_ref().unwrap());
            let bad = hw.iter().zip(dw).filter(|(a, b)| a != b).count();
            if bad > 0 || h[j].1 != got[i][d].1 {
                println!("[coeffrows_exact] {:?} host vs device (path {:?}): {bad} words differ, overflow {} vs {}", cases[i], paths[d], h[j].1, got[i][d].1);
            }
            bad_host += bad + (h[j].1 != got[i][d].1) as usize;
        }
    }
    println!("[coeffrows_exact] {} cases, the one-pass kernel vs the host kernels: {bad_host} mismatches", sub.len());
    assert_eq!(bad_total, 0, "a coefficient-sum path differs from the one-pass kernel");
    assert_eq!(bad_host, 0, "the one-pass kernel differs from the host kernels");
    Ok(())
}
