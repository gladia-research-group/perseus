// Composite rescale (rescale.cuh, RescaleArgs): rescale_coef writes the correction rows tmp_i = A_i lift(y_a)
// [+ B_i lift(y')] in coefficient form; rescale_fwd generates the same rows inside the forward NTT (ndrop 2), after
// rescale_prep stored y_a and y' in tmp rows top and top - 1.
use crate::arith::Hw;
use crate::launch;
use crate::ntt::fwd_with;
use crate::raw::{at, buf, el, par_for};
use crate::simd::w as v;
use pc_kernels::args::*;

type S = CudaStream;

#[inline(always)]
fn prime(pr: *const PrimeConst, id: usize) -> &'static PrimeConst {
    // SAFETY: prime table by id (device constant data)
    unsafe { &*pr.add(id) }
}

/// Rows of the two sources of coefficients [lo, lo + n) of (c, part): y_a (scaled by ca) and, at ndrop 2,
/// y' = qinv_ab y_b + C_ab lift(y_a) mod q_b.
fn sources<W: Hw>(a: &RescaleArgs, c: usize, part: usize, lo: usize, ya: &mut [W], yp: &mut [W], acc: &mut [W::Acc]) {
    let n = ya.len();
    let (ta, tb) = (a.top as usize, a.top as usize - 1);
    let pa = prime(a.pr, ta);
    // SAFETY: words [lo, lo + n) of the top rows
    let xa = unsafe { std::slice::from_raw_parts(at::<W>(&a.x, c, part, ta).add(lo), n) };
    if a.ca != 1 {
        v::mul_s::<W>(ya, xa, W::from_u64(a.ca), pa, acc);
    } else {
        ya.copy_from_slice(xa);
    }
    if a.ndrop != 2 {
        return;
    }
    let pb = prime(a.pr, tb);
    let qb = W::from_u64(pb.p);
    // SAFETY: as above
    let xb = unsafe { std::slice::from_raw_parts(at::<W>(&a.x, c, part, tb).add(lo), n) };
    let mut t = buf::<W>(n);
    if a.ca != 1 {
        v::mul_s::<W>(&mut t, xb, W::from_u64(a.cb), pb, acc);
        v::mul_s::<W>(yp, &t, W::from_u64(a.qinv_ab), pb, acc);
    } else {
        v::mul_s::<W>(yp, xb, W::from_u64(a.qinv_ab), pb, acc);
    }
    // lift(y_a) mod q_b, times C_ab
    v::red_other::<W>(&mut t, ya, pb, acc);
    v::csub_gt::<W>(&mut t, ya, W::from_u64(pa.p >> 1), W::from_u64(pa.p % pb.p), qb);
    let mut u = buf::<W>(n);
    v::mul_s::<W>(&mut u, &t, W::from_u64(a.c_ab), pb, acc);
    v::add_rows::<W>(yp, &u, qb);
}

/// The correction row of prime r from the sources: A_r lift(y_a) [+ B_r lift(y')].
fn tmp_row<W: Hw>(a: &RescaleArgs, r: usize, ya: &[W], yp: &[W], out: &mut [W], acc: &mut [W::Acc]) {
    let pq = prime(a.pr, r);
    let q = W::from_u64(pq.p);
    let (ha, hb) = (prime(a.pr, a.top as usize).p >> 1, prime(a.pr, a.top as usize - 1).p >> 1);
    let mut l = buf::<W>(out.len());
    v::red_other::<W>(&mut l, ya, pq, acc);
    v::csub_gt::<W>(&mut l, ya, W::from_u64(ha), el::<W>(a.qam, r), q);
    v::shoup_row::<W>(out, &l, el::<W>(a.a, r), el::<W>(a.a_s, r), q, true);
    if a.ndrop == 2 {
        v::red_other::<W>(&mut l, yp, pq, acc);
        v::csub_gt::<W>(&mut l, yp, W::from_u64(hb), el::<W>(a.qbm, r), q);
        v::shoup_row::<W>(out, &l, el::<W>(a.b, r), el::<W>(a.b_s, r), q, false);
    }
}

pub extern "C" fn rescale_coef<W: Hw>(a: *const RescaleArgs, s: S) -> i32 {
    launch(a, s, |a| if a.ndrop != 1 && a.ndrop != 2 { -1 } else { 0 }, |a| {
        const BLK: usize = 4096;
        let nb = N / BLK;
        par_for(2 * a.k as usize * nb, a, |a, t| {
            let (z, b) = (t / nb, t % nb);
            let (c, part) = (z >> 1, z & 1);
            let (mut ya, mut yp, mut acc) = (buf::<W>(BLK), buf::<W>(BLK), buf::<W::Acc>(BLK));
            sources::<W>(a, c, part, b * BLK, &mut ya, &mut yp, &mut acc);
            for row in 0..a.nrows as usize {
                // SAFETY: the block of the tmp row (the sources were read first, as on the device)
                let o = unsafe { std::slice::from_raw_parts_mut(at::<W>(&a.tmp, c, part, row).add(b * BLK), BLK) };
                tmp_row::<W>(a, row, &ya, &yp, o, &mut acc);
            }
        })
    })
}

pub extern "C" fn rescale_fwd<W: Hw>(a: *const RescaleNttArgs, s: S) -> i32 {
    let bad = |a: &RescaleNttArgs| {
        let t = &a.ntt;
        if t.epi == ntt_epi::MUL_ADD_EACH {
            return if a.rs.ndrop == 2 && t.soff.is_null() && crate::ntt::each_ok(t) { 0 } else { -1 };
        }
        if a.rs.ndrop != 2 || !t.soff.is_null() || t.erows > 0 || t.epi < 0 || t.epi > 3 || (t.epi != 0 && (t.eout.is_null() || t.ex.is_null() || t.es.is_null() || t.ess.is_null())) {
            -1
        } else {
            0
        }
    };
    launch(a, s, bad, |a| {
        let r = &a.rs;
        // rescale_prep: y_a, y' into tmp rows top, top - 1
        par_for(2 * r.k as usize, r, |r, z| {
            let (c, part) = (z >> 1, z & 1);
            // SAFETY: the two source rows of (c, part)
            let (oa, ob) = unsafe {
                (std::slice::from_raw_parts_mut(at::<W>(&r.tmp, c, part, r.top as usize), N), std::slice::from_raw_parts_mut(at::<W>(&r.tmp, c, part, r.top as usize - 1), N))
            };
            let mut acc = buf::<W::Acc>(N);
            sources::<W>(r, c, part, 0, oa, ob, &mut acc);
        });
        let mut t = a.ntt;
        t.snum = 1;
        let sh = crate::raw::Shared(r);
        let sh = &sh;
        fwd_with::<W>(&t, &|t, i, _p, x| {
            let r = sh.get();
            // SAFETY: rows / prime ids of nrows entries; the sources sit top - rr and top - 1 - rr rows above
            let (roff, rr) = unsafe { (*t.roff.add(i) as usize, *t.rprime.add(i) as usize) };
            let base = t.base as *const W;
            // SAFETY: as above
            let (u, v) = unsafe { (std::slice::from_raw_parts(base.add((roff + r.top as usize - rr) * N), N), std::slice::from_raw_parts(base.add((roff + r.top as usize - 1 - rr) * N), N)) };
            let mut acc = buf::<W::Acc>(N);
            tmp_row::<W>(r, rr, u, v, x, &mut acc);
        });
    })
}

/// Whether both row lists go job by job in the order the device kernels take for granted (args.cuh ConvNttArgs).
///
/// # Safety
/// The tables `a` points at (row lists of the jobs' sources and targets, njobs job records and their pool) are live.
unsafe fn conv_ok<W: Hw>(a: &ConvNttArgs) -> bool {
    unsafe {
        let (ns, nt, nj) = (a.ns as usize, a.nt as usize, a.njobs as usize);
        let uneven = a.kind == 0 && ns == 0; // the jobs' own shapes, one after the other
        let shape = |j: usize| if uneven { let b = &*a.jobs.add(j); (b.nsrc as usize, b.ntgt as usize) } else { (ns, nt) };
        let sum = (0..nj).map(shape).fold((0, 0), |m, v| (m.0 + v.0, m.1 + v.1));
        let mut ok = (a.inv.nrows as usize, a.fwd.nrows as usize) == sum;
        let (mut s0, mut d0) = (0, 0);
        for j in 0..if ok { nj } else { 0 } {
            let (ns, nt) = shape(j);
            ok &= !uneven || (ns <= a.rs.ndrop as usize && nt <= a.rs.nrows as usize);
            let (src, dst) = (|i: usize| (*a.inv.roff.add(s0 + i), *a.inv.rprime.add(s0 + i)), |t: usize| (*a.fwd.roff.add(d0 + t), *a.fwd.rprime.add(d0 + t)));
            if a.kind == 0 {
                let b = &*a.jobs.add(j);
                let p = |k: usize| (*(a.pool as *const W).add(b.pool_off as usize + k)).u64() as u32;
                ok &= b.nsrc as usize == ns && b.ntgt as usize == nt && b.prescaled != 0;
                ok = ok && (0..ns).all(|i| src(i) == (b.src_off + p(i), p(ns + i) as i32));
                ok = ok && (0..nt).all(|t| dst(t) == (b.dst_off + p(3 * ns + t), p(3 * ns + nt + t) as i32));
            } else {
                let top = a.rs.top;
                ok &= a.rs.ndrop as usize == ns && a.rs.nrows as usize == nt && a.rs.k as usize * 2 == nj;
                ok = ok && (0..ns).all(|i| (0..ns as i32).any(|d| src(i).1 == top - d)) && (ns < 2 || src(0).1 != src(1).1);
                ok = ok && (0..nt).all(|t| dst(t).1 == t as i32);
            }
            s0 += ns;
            d0 += nt;
        }
        ok
    }
}

/// The separate launches one after the other, after `conv_ok` (-1 otherwise).
pub extern "C" fn conv_ntt<W: Hw>(a: *const ConvNttArgs, s: S) -> i32 {
    // SAFETY: the caller's argument struct and the tables it points at, live for the call
    let a = unsafe { &*a };
    // SAFETY: as above
    if !unsafe { conv_ok::<W>(a) } {
        return -1;
    }
    if std::env::var_os("PC_HOST_TRACE").is_some() {
        eprintln!("[pc-host] ConvNttArgs kind {} {} x {} -> {}", a.kind, a.njobs, a.ns, a.nt);
    }
    [ks_step::FIRST, ks_step::SLAB, ks_step::LAST].into_iter().map(|k| conv_step::<W>(a, k, s)).find(|&rc| rc != 0).unwrap_or(0)
}

/// One step of a conversion or rescale with its transforms: here FIRST and LAST are the whole transforms.
fn conv_step<W: Hw>(a: &ConvNttArgs, step: i32, s: S) -> i32 {
    let mix = a.kind != 0 && a.rs.ndrop == 2;
    match step {
        ks_step::FIRST => crate::ntt::inv::<W>(&a.inv, s),
        ks_step::SLAB if a.kind == 0 => {
            let b = BconvArgs { src: a.inv.base, dst: a.fwd.base, jobs: a.jobs, pool: a.pool, pr: a.fwd.pr, njobs: a.njobs, max_tgt: if a.nt > 0 { a.nt } else { a.rs.nrows }, kind: 0, pad: 0, hjobs: std::ptr::null() };
            crate::bconv::bconv::<W>(&b, s)
        }
        ks_step::SLAB if mix => 0, // with its transform: `rescale_fwd`
        ks_step::SLAB => rescale_coef::<W>(&a.rs, s),
        ks_step::LAST if mix => rescale_fwd::<W>(&RescaleNttArgs { rs: a.rs, ntt: a.fwd }, s),
        _ => crate::ntt::fwd::<W>(&a.fwd, s),
    }
}

/// `KsStepsArgs::tops`: P c on both parts of the dot's rows from prime id `tops - 1` on, `md.ex`'s constants on part 0.
fn steps_tops<W: Hw>(a: *const KsStepsArgs, s: S) -> i32 {
    launch(a, s, |_| 0, |a| {
        let (k, lo) = (&a.ks.ks, a.tops as usize - 1);
        // SAFETY: the dot's row list and the two outputs, both parts of one ciphertext
        let (rows, stride) = unsafe { (std::slice::from_raw_parts(k.rows, k.nrows as usize), (k.out1 as *const W).offset_from(k.out0 as *const W)) };
        for &t in rows.iter().filter(|&&t| (lo..k.nq as usize).contains(&(t as usize))) {
            let t = t as usize;
            let p = W::from_u64(prime(k.pr, t).p);
            let (f, fs) = (el::<W>(k.pmod, t), el::<W>(k.pmods, t));
            for part in 0..2 {
                let c = (k.c0 as *const W).wrapping_offset(part * stride).wrapping_add(t * N);
                let o = (k.out0 as *mut W).wrapping_offset(part * stride).wrapping_add(t * N);
                let kv = if part == 0 && !a.md.ex.is_null() { W::red1(el::<W>(a.md.ex, t - lo), p) } else { W::from_u64(0) };
                for i in 0..N {
                    // SAFETY: row t of the output and of c, N words each
                    unsafe { *o.add(i) = W::add(W::add(*o.add(i), W::mul_shoup(*c.add(i), f, fs, p), p), kv, p) };
                }
            }
        }
    })
}

/// The steps of args.cuh KsStepsArgs with whole transforms: the digits' in MIDDLE, before the dot, and with MD the special
/// rows' inverse after it. -1: row lists out of order, a step that does not fit the others.
pub extern "C" fn ks_steps<W: Hw>(a: *const KsStepsArgs, s: S) -> i32 {
    // SAFETY: the caller's argument struct, live for the call
    let a = unsafe { &*a };
    let has = |k: i32| a.steps & k != 0;
    if W::BITS != 32 || a.c.fwd.lazy < 1 {
        return -2;
    }
    if !has(ks_step::ASK) && std::env::var_os("PC_HOST_TRACE").is_some() {
        eprintln!("[pc-host] KsStepsArgs steps {} tops {}", a.steps, a.tops);
    }
    if has(ks_step::COLS | ks_step::ICOLS) {
        return 0; // with the whole transforms of MIDDLE
    }
    if has(ks_step::MIDDLE) {
        let k = &a.ks.ks;
        if has(ks_step::FIRST | ks_step::SLAB | ks_step::LAST) {
            return -1;
        }
        if k.k != 1 || k.r != 1 || k.ndig < 1 || k.ndig > 8 || a.ks.key.nregen != KEY_STORED || a.ks.key.bits != 0 {
            return -2;
        }
        if has(ks_step::ASK) {
            return 0;
        }
        let dot = |s| if a.ks.key.kb.is_null() { crate::ks::ks_dot::<W>(k, s) } else { crate::ks::ks_dot_key::<W>(&a.ks, s) };
        let rc = match crate::ntt::fwd::<W>(&a.c.fwd, s) {
            0 => dot(s),
            rc => rc,
        };
        if rc == 0 && a.tops > 0 {
            if k.c0_mode != 0 || k.c0.is_null() || !has(ks_step::MD) {
                return -1;
            }
            let rc = steps_tops::<W>(a, s);
            if rc != 0 {
                return rc;
            }
        }
        return if rc == 0 && has(ks_step::MD) { crate::ntt::inv::<W>(&a.md, s) } else { rc };
    }
    // SAFETY: the tables of `c`, live for the call
    if !unsafe { conv_ok::<W>(&a.c) } {
        return -1;
    }
    if has(ks_step::ASK) {
        return 0;
    }
    [ks_step::FIRST, ks_step::SLAB, ks_step::LAST].into_iter().filter(|&k| has(k)).map(|k| conv_step::<W>(&a.c, k, s)).find(|&rc| rc != 0).unwrap_or(0)
}
