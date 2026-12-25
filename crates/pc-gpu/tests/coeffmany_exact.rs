//! Several weight sums in one launch (`coeff_many`, coeffmany.cuh): on n32sph (lazy primes) the sums, and the sums of
//! stored rows, must be the words of one `coeff_sum` launch each, with the same overflow count, with and without
//! accumulation; the stored rows must be the same however they are written; so must sums over two scratches in turn whose
//! launches overlap (COEFF_PIPE), and, for rows with a[N - i] = -a[i], sums of rows stored as halves (COEFF_HALF). The rows mix uniform values, exact ties, values
//! past the int64 range, infinities, NaNs and zeros. GPU: `--ignored --test-threads=1` in a job, once per PC_TUNE_COEFF_INT
//! (0, 1), PC_TUNE_COEFF_LZ, PC_TUNE_COEFF_BULK (0, 3, 99), PC_TUNE_COEFF_BULK_ROWS (0, 1, 2) and PC_TUNE_COEFF_DOT (0, 1); PERSEUS_DEVICE=cpu: the host kernels' two entry points against each other.
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Compute, Device};
use pc_gpu::{Context, Executor, MemCfg, MemPlan, PoolClass};
use pc_kernels::args::{CoeffArgs, CoeffManyArgs, COEFF_DOT, COEFF_HALF, COEFF_MAXR, COEFF_MAXT, COEFF_PIPE, COEFF_STORE, COEFF_SUM};
use std::ffi::c_void;

type W = u32;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn xorshift(mut s: u64) -> impl FnMut() -> u64 {
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

#[test]
#[ignore = "GPU, or PERSEUS_DEVICE=cpu"]
fn sums_in_one_launch_match_one_launch_each() -> Res<()> {
    let dev = Device::open()?;
    let host = dev.is_host();
    let chain = Chain::generate(&ChainSpec::preset("n32sph")?)?;
    let lay = pc_gpu::Layout::from_chain(&chain);
    let (n, pw) = (lay.n, lay.poly_words());
    let lmax = if host { 6 } else { 28 };
    let mut plan = MemPlan::build::<W, Barrett64>(&chain, MemCfg { k_max: 1, pool: vec![PoolClass { k: 1, count: 1 }], events: 4, scratch_cts: 1 })?;
    let sums = 8usize;
    for (what, words) in [("t.rows", COEFF_MAXR * n), ("t.cts", COEFF_MAXT * 2 * pw), ("t.out", sums * 2 * pw), ("t.scratch", 2 * COEFF_MAXR * lmax * n), ("t.kept", COEFF_MAXR * lmax * n)] {
        plan.reserve(what, words * 4);
    }
    plan.reserve("t.ovf", 64);
    let arena = plan.allocate(&dev)?;
    let ex = Executor::<W>::new(&dev, &arena, &plan)?;
    let ctx = Context::<W, Barrett64>::new(&arena, &ex.copy, chain.clone(), &plan)?;
    assert!(ctx.ntt.lazy > 0, "n32sph's primes are lazy");
    let s = &ex.compute;
    let mut rows = arena.alloc::<Compute, W>("t.rows", COEFF_MAXR * n)?;
    let mut cts = arena.alloc::<Compute, W>("t.cts", COEFF_MAXT * 2 * pw)?;
    let mut out = arena.alloc::<Compute, W>("t.out", sums * 2 * pw)?;
    let mut scratch = arena.alloc::<Compute, W>("t.scratch", 2 * COEFF_MAXR * lmax * n)?;
    let mut kept = arena.alloc::<Compute, W>("t.kept", COEFF_MAXR * lmax * n)?;
    let mut ovf = arena.alloc::<Compute, u64>("t.ovf", 1)?;
    let primes = chain.primes();
    let uniform = |seed: u64| {
        let mut g = xorshift(seed);
        (0..2 * pw).map(|i| (g() % primes[(i % pw) / n]) as W).collect::<Vec<W>>()
    };
    for t in 0..COEFF_MAXT {
        cts.upload_at(s, t * 2 * pw, &uniform(0xC0EF + t as u64))?;
    }
    let start = uniform(0x57A7);
    let (rb, cb, ob, kb) = (rows.vptr() as usize, cts.vptr() as usize, out.vptr_mut() as usize, kept.vptr_mut() as usize);
    let (scr, ov) = (scratch.vptr_mut(), ovf.dptr_mut());
    let (mut words, mut bad, mut clamped) = (0usize, 0usize, 0u64);
    for (scale, mirror) in [(2f64.powi(41), false), (2f64.powi(53) * 1.234_567_890_123_456_7, false), (2f64.powi(41), true)] {
        for t in 0..COEFF_MAXR {
            let mut g = xorshift(0x5EED ^ (t as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut f: Vec<W> = (0..n)
                .map(|k| {
                    let x = g();
                    let v = match k % 16 {
                        0 | 1 => (((x >> 8) % (1 << 22)) as f64 + 0.5) / scale,
                        2 if k % 1024 == 2 => 2f64.powi(64) * (1.0 + ((x >> 8) % 1000) as f64 / 100.0) / scale,
                        3 => 9.0e18 / scale,
                        4 => 0.0,
                        5 if k % 1024 == 5 => [f64::INFINITY, f64::NAN][((x >> 8) % 2) as usize],
                        _ => ((x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * 2f64.powi(44) / scale,
                    };
                    ((if x & 1 == 1 { -v } else { v }) as f32).to_bits()
                })
                .collect();
            if mirror {
                f[n / 2] = 0;
                for k in 1..n / 2 {
                    // a NaN has no sign to turn round: such rows are never taken for mirrored ones
                    let x = f32::from_bits(f[k]);
                    f[k] = if x.is_nan() { 0 } else { f[k] };
                    f[n - k] = (-f32::from_bits(f[k])).to_bits();
                }
            }
            rows.upload_at(s, t * n, &f)?;
        }
        let limbs: &[usize] = if host { &[1, 6] } else { &[1, 2, 5, 6, 8, 9, 11, 14, 28] };
        // PC_TEST_LIMBS=6,9: these limb counts alone
        let only: Option<Vec<usize>> = std::env::var("PC_TEST_LIMBS").ok().map(|v| v.split(',').map(|x| x.parse().expect("PC_TEST_LIMBS")).collect());
        let limbs = only.as_deref().unwrap_or(limbs);
        for &l in limbs {
            for (nt, m) in [(32usize, 1usize), (32, 2), (16, 4), (8, 8), (5, 3), (1, 8)] {
                if host && nt == 16 {
                    continue;
                }
                for acc in [false, true] {
                    let base = CoeffManyArgs { scratch: scr, fw: ctx.ntt.fw.vptr(), fws: ctx.ntt.fws.vptr(), pr: ctx.pr(), overflow: ov, part_stride: pw as u64, scale, n: nt as i32, m: m as i32, l: l as i32, accumulate: acc as i32, lazy: ctx.ntt.lazy, ..Default::default() };
                    let run = |a: &CoeffManyArgs| -> Res<()> {
                        // SAFETY: every buffer holds the case's rows (at most COEFF_MAXR x lmax)
                        match unsafe { (ctx.table.coeff_many)(a, s.raw()) } {
                            0 => Ok(()),
                            rc => Err(format!("coeff_many op {}: {rc}", a.op).into()),
                        }
                    };
                    let mut got: Vec<(Vec<W>, u64)> = vec![];
                    for way in 0..if mirror { 5 } else { 4 } {
                        for k in 0..m {
                            out.upload_at(s, k * 2 * pw, &start)?;
                        }
                        ovf.zero(s)?;
                        let mut a = base;
                        for r in 0..nt {
                            a.ct[r] = (cb + r * 2 * pw * 4) as *const c_void;
                        }
                        for i in 0..nt * m {
                            a.rows[i] = (rb + i * n * 4) as *const c_void;
                        }
                        for k in 0..m {
                            a.outs[k] = (ob + k * 2 * pw * 4) as *mut c_void;
                        }
                        match way {
                            0 => {
                                for k in 0..m {
                                    let mut c = CoeffArgs { scratch: scr, out: a.outs[k], fw: a.fw, fws: a.fws, pr: a.pr, overflow: ov, part_stride: a.part_stride, scale, n: a.n, l: a.l, accumulate: a.accumulate, lazy: a.lazy, ..Default::default() };
                                    for r in 0..nt {
                                        c.rows[r] = a.rows[k * nt + r] as *const f32;
                                        c.ct[r] = a.ct[r];
                                    }
                                    // SAFETY: as above
                                    assert_eq!(unsafe { (ctx.table.coeff_sum)(&c, s.raw()) }, 0);
                                }
                            }
                            1 => {
                                a.op = COEFF_SUM;
                                run(&a)?;
                            }
                            3 => {
                                // the terms in chunks of 5, each launch on the other scratch, twice over
                                a.op = COEFF_PIPE;
                                let mut turn = 0;
                                for lap in 0..2 {
                                    if lap == 1 && acc {
                                        break;
                                    }
                                    for t0 in (0..nt).step_by(5) {
                                        let c = 5.min(nt - t0);
                                        let mut q = a;
                                        (q.n, q.accumulate) = (c as i32, (acc || t0 > 0) as i32);
                                        q.scratch = (scr as usize + turn * COEFF_MAXR * lmax * n * 4) as *mut c_void;
                                        turn ^= 1;
                                        for r in 0..c {
                                            q.ct[r] = a.ct[t0 + r];
                                            for k in 0..m {
                                                q.rows[k * c + r] = a.rows[k * nt + t0 + r];
                                            }
                                        }
                                        run(&q)?;
                                    }
                                }
                            }
                            _ => {
                                let half = way == 4;
                                let mut st = base;
                                (st.op, st.n, st.m) = (COEFF_STORE, (nt * m) as i32, 1);
                                for i in 0..nt * m {
                                    st.rows[i] = a.rows[i];
                                    st.outs[i] = if half { (kb + i * l * n * 2) | COEFF_HALF } else { kb + i * l * n * 4 } as *mut c_void;
                                    a.rows[i] = st.outs[i];
                                }
                                run(&st)?;
                                a.op = COEFF_DOT;
                                run(&a)?;
                            }
                        }
                        got.push((out.download_range(s, 0, m * 2 * pw)?, ovf.download(s)?[0]));
                    }
                    for (way, g) in got.iter().enumerate().skip(1) {
                        let d = g.0.iter().zip(&got[0].0).filter(|(x, y)| x != y).count();
                        // (the second lap counts its clamped coefficients again)
                        let laps = if way == 3 && !acc { 2 } else { 1 };
                        if d > 0 || g.1 != laps * got[0].1 {
                            println!("[coeffmany_exact] {l} limbs, {nt} terms x {m} sums, accumulate {acc}, {}: {d} words differ, clamped {} vs {}", ["", "one launch", "stored", "two scratches", "halves"][way], g.1, got[0].1);
                            bad += d + 1;
                        }
                        words += g.0.len();
                    }
                    clamped += got[0].1;
                }
            }
        }
    }
    println!("[coeffmany_exact] {words} words compared, {bad} mismatches; {clamped} clamped coefficients counted");
    assert!(clamped > 0 && bad == 0);
    Ok(())
}
