// Streamed-weight inner sums (coeffrows.cuh, CoeffArgs): out (+)= sum_r ct_r pt_r over limbs 0..L-1, pt_r the NTT of
// round(rows_r * scale) (half to even, clamped at 2^62 past the int64 range and counted). scratch [term][limb][N] ends
// holding the column pass's state (the first 8 stages), as on the device. One task per limb. m >= 2 (ABI 31): m sums
// over the same terms, sum k from rows[k n ..] onto outs[k].
use crate::arith::Hw;
use crate::launch;
use crate::ntt::fwd_exact;
use crate::raw::par_for;
use pc_kernels::args::*;
use std::sync::atomic::{AtomicU64, Ordering};

fn residue<W: Hw>(f: f32, scale: f64, p: u64, ovf: *mut u64) -> W {
    let x = f as f64 * scale;
    let m = if x.abs() < 9.2e18 {
        x.round_ties_even() as i64
    } else {
        if !ovf.is_null() {
            // SAFETY: the launch's overflow counter (device-global u64, shared by the tasks)
            unsafe { AtomicU64::from_ptr(ovf) }.fetch_add(1, Ordering::Relaxed);
        }
        if x < 0.0 {
            -(1i64 << 62)
        } else {
            1i64 << 62
        }
    };
    let v = m.unsigned_abs() % p;
    W::from_u64(if m < 0 && v != 0 { p - v } else { v })
}

pub extern "C" fn coeff_sum<W: Hw>(a: *const CoeffArgs, s: CudaStream) -> i32 {
    let bad = |a: &CoeffArgs| {
        let m = a.m.max(1);
        // the stored-row modes (COEFF_PAD_NTT / COEFF_PAD_STORE) are the device's only
        if a.n < 1 || a.l < 1 || a.l > COEFF_MAXL as i32 || m > COEFF_MAXM as i32 || a.n * m > COEFF_MAXT as i32 || a.pad & (COEFF_PAD_NTT | COEFF_PAD_STORE) != 0 {
            -1
        } else if a.scratch.is_null() || (m == 1 && a.out.is_null()) || (m > 1 && a.outs[..m as usize].iter().any(|o| o.is_null())) || a.fw.is_null() || a.fws.is_null() || a.pr.is_null() {
            -2
        } else {
            0
        }
    };
    launch(a, s, bad, |a| {
        par_for(a.l as usize, a, |a, l| {
            // SAFETY: prime table entry l
            let q = unsafe { &*a.pr.add(l) };
            let p = W::from_u64(q.p);
            // SAFETY: twiddle rows of prime l
            let (w, ws) = unsafe { (std::slice::from_raw_parts((a.fw as *const W).add(l * N), N), std::slice::from_raw_parts((a.fws as *const W).add(l * N), N)) };
            let ps = a.part_stride as usize;
            let m = a.m.max(1) as usize;
            for k in 0..m {
                let out = (if m > 1 { a.outs[k] } else { a.out }) as *mut W;
                let (mut acc0, mut acc1) = (crate::raw::buf::<W>(N), crate::raw::buf::<W>(N));
                if a.accumulate != 0 {
                    for i in 0..N {
                        // SAFETY: row l of both output parts
                        unsafe {
                            acc0[i] = *out.add(l * N + i);
                            acc1[i] = *out.add(ps + l * N + i);
                        }
                    }
                }
                let mut x = crate::raw::buf::<W>(N);
                for r in 0..a.n as usize {
                    let rk = k * a.n as usize + r;
                    // SAFETY: float row rk (N coefficients)
                    let src = unsafe { std::slice::from_raw_parts(a.rows[rk], N) };
                    for (xi, &f) in x.iter_mut().zip(src) {
                        *xi = residue::<W>(f, a.scale, q.p, a.overflow);
                    }
                    // SAFETY: scratch row (rk, l)
                    let scr = unsafe { std::slice::from_raw_parts_mut((a.scratch as *mut W).add((rk * a.l as usize + l) * N), N) };
                    fwd_exact(&mut x, w, ws, p, Some(scr));
                    let c0 = (a.ct[r] as *const W).wrapping_add(l * N);
                    for i in 0..N {
                        // SAFETY: row l of term r's ciphertext parts
                        let (u, v) = unsafe { (*c0.add(i), *c0.add(ps + i)) };
                        acc0[i] = W::reduce(W::wmul(x[i], u) + W::wmul(acc0[i], W::from_u64(1)), q);
                        acc1[i] = W::reduce(W::wmul(x[i], v) + W::wmul(acc1[i], W::from_u64(1)), q);
                    }
                }
                for i in 0..N {
                    // SAFETY: as above
                    unsafe {
                        *out.add(l * N + i) = acc0[i];
                        *out.add(ps + l * N + i) = acc1[i];
                    }
                }
            }
        })
    })
}

/// `coeff_many` (coeffmany.cuh): op SUM as one `coeff_sum` per output, op STORE the expanded rows, op DOT their sums.
pub extern "C" fn coeff_many<W: Hw>(a: *const CoeffManyArgs, s: CudaStream) -> i32 {
    // SAFETY: the launcher ABI hands a valid argument struct
    let a0 = unsafe { &*a };
    if a0.op == COEFF_SUM || a0.op == COEFF_PIPE {
        let (n, m) = (a0.n, a0.m);
        if n < 1 || m < 1 || n as usize > COEFF_MAXT || (n * m) as usize > COEFF_MAXR {
            return -1;
        }
        for k in 0..m as usize {
            let mut c = CoeffArgs { scratch: a0.scratch, out: a0.outs[k], fw: a0.fw, fws: a0.fws, pr: a0.pr, overflow: a0.overflow, part_stride: a0.part_stride, scale: a0.scale, n, l: a0.l, accumulate: a0.accumulate, lazy: a0.lazy, ..Default::default() };
            for r in 0..n as usize {
                c.rows[r] = a0.rows[k * n as usize + r] as *const f32;
                c.ct[r] = a0.ct[r];
            }
            let rc = coeff_sum::<W>(&c, s);
            if rc != 0 {
                return rc;
            }
        }
        return 0;
    }
    let bad = |a: &CoeffManyArgs| {
        let store = a.op == COEFF_STORE;
        let rows = a.n.saturating_mul(a.m);
        if !store && a.op != COEFF_DOT || a.n < 1 || a.m < 1 || a.l < 1 || a.l > COEFF_MAXL as i32 || rows > COEFF_MAXR as i32 || (store && a.m != 1) || (!store && a.n > COEFF_MAXT as i32) {
            return -1;
        }
        let (rows, outs) = (rows as usize, if store { a.n } else { a.m } as usize);
        if a.pr.is_null() || a.rows[..rows].iter().any(|r| r.is_null()) || a.outs[..outs].iter().any(|o| o.is_null()) || (!store && a.ct[..a.n as usize].iter().any(|c| c.is_null())) {
            return -2;
        }
        if a.lazy <= 0 {
            return -3;
        }
        0
    };
    launch(a, s, bad, |a| {
        let (n, ll) = (a.n as usize, a.l as usize);
        if a.op == COEFF_STORE {
            par_for(n * ll, a, |a, i| {
                let (r, l) = (i / ll, i % ll);
                let (o, half) = (a.outs[r] as usize & !COEFF_HALF, a.outs[r] as usize & COEFF_HALF != 0);
                let mut whole = if half { vec![W::from_u64(0); N] } else { vec![] };
                // SAFETY: prime record and twiddle rows of prime l, float row r, output row (r, l)
                let (q, w, ws, src, out) = unsafe {
                    (&*a.pr.add(l), std::slice::from_raw_parts((a.fw as *const W).add(l * N), N), std::slice::from_raw_parts((a.fws as *const W).add(l * N), N), std::slice::from_raw_parts(a.rows[r] as *const f32, N), if half { whole.as_mut_slice() } else { std::slice::from_raw_parts_mut((o as *mut W).add(l * N), N) })
                };
                for (o, &f) in out.iter_mut().zip(src) {
                    *o = residue::<W>(f, a.scale, q.p, a.overflow);
                }
                fwd_exact(out, w, ws, W::from_u64(q.p), None);
                if half {
                    // SAFETY: a half row holds N / 2 words a limb
                    unsafe { std::ptr::copy_nonoverlapping(whole.as_ptr(), (o as *mut W).add(l * (N / 2)), N / 2) };
                }
            });
            return;
        }
        let ps = a.part_stride as usize;
        par_for(a.m as usize * ll, a, |a, i| {
            let (k, l) = (i / ll, i % ll);
            // SAFETY: prime record l; row l of the stored rows, of both ciphertext parts and of both output parts
            unsafe {
                let q = &*a.pr.add(l);
                let out = (a.outs[k] as *mut W).add(l * N);
                for x in 0..N {
                    for part in 0..2 {
                        let o = out.add(part * ps + x);
                        let mut acc = if a.accumulate != 0 { *o } else { W::from_u64(0) };
                        for r in 0..n {
                            let b = a.rows[k * n + r] as usize;
                            let pt = if b & COEFF_HALF != 0 { *((b & !COEFF_HALF) as *const W).add(l * (N / 2) + x.min(N - 1 - x)) } else { *(b as *const W).add(l * N + x) };
                            let c = *(a.ct[r] as *const W).add(part * ps + l * N + x);
                            acc = W::reduce(W::wmul(pt, c) + W::wmul(acc, W::from_u64(1)), q);
                        }
                        *o = acc;
                    }
                }
            }
        });
    })
}
