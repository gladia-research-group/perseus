"""Rotations and products inside an attention head: heads of DH = 32 channels, 16 per block.

The sums S[a, b] = sum_j f(k_j)_a v_j,b of a linear attention are taken by diagonals: S_d[a] = S[a, a + d] (in-head
indices mod DH) = the lane sum of f(K) . V rotated by d channels in-head; the token sum over both halves rides one
product, Re(f(K) conj(V_d)) = f(K)_A V_A + f(K)_B V_B. Then num[b] = sum_d (f(q) S_d)[b - d]."""
from __future__ import annotations

import numpy as np

from perseus.settings import switch_on

from .layout import LANES, NCH, lane_vec
from .packed import lane_total

DH = 32

# SANA_LA_HOIST=1: the S sums' value side conjugated once per ciphertext (not once per diagonal: 465 key switches a
# block) and its 62 in-head rotations issued back to back, a rotation grid the compiler hoists (one ModUp). Exact. Its own
# switch: plans captured before it keep their op stream
LA_HOIST = switch_on("SANA_LA_HOIST", at_import=True)
# SANA_LA_NUM_SUM=1: la.num as q S_0 + sum_d rot(q) A_d + rot(q) B_d (num_rhs / num_lhs). Measured a LOSS on GPU 0 (1-block
# cut: +465 products at ~112 us each, the compiler's mult-sum fusion did not take the chain; rotations
# -372): kept for reference, off
LA_NUM_SUM = switch_on("SANA_LA_NUM_SUM", at_import=True)


def _ih_masks(shift):
    """(lo, hi) channel masks of an in-head rotation by `shift` channels to the left: lo where r % DH < DH - shift
    (a plain rotation by shift), hi elsewhere (rotation by shift - DH)."""
    r = np.arange(NCH) % DH
    lo = (r < DH - shift).astype(float)
    return lo, 1.0 - lo


def rotate_in_head(rt, x, shift, site):
    """y[r] = x[head(r) + (r + shift) % DH] on every lane: two rotations, one level."""
    ops = rt.ops
    shift %= DH
    if shift == 0:
        return x
    lo, hi = _ih_masks(shift)
    a = rt.mult_mask(ops.rotate(x, shift * LANES), (site, "ih.lo", shift), lambda: lane_vec(np.ones(LANES), lo))
    b = rt.mult_mask(ops.rotate(x, (shift - DH) * LANES), (site, "ih.hi", shift),
                     lambda: lane_vec(np.ones(LANES), hi))
    return ops.add(a, b)


def s_sums(rt, pairs, site, sigma, post=None):
    """[S_d for d < DH]: S_d = lane_total(Re sum_i a_i conj(rot_in_head(v_i, d))) over (a_i, v_i) in `pairs` (the
    per-ciphertext f(K) and V of one channel block); `post`: applied to each sum."""
    ops = rt.ops
    acc = [None] * DH
    if LA_HOIST:
        steps = [d * LANES for d in range(1, DH)] + [(d - DH) * LANES for d in range(1, DH)]
        for a, v in pairs:
            vc = ops.conjugate(v)
            rots = ops.rotate_many(vc, steps)
            for d in range(DH):
                if d == 0:
                    vd = vc
                else:
                    lo, hi = _ih_masks(d)
                    vd = ops.add(rt.mult_mask(rots[d - 1], (site + ".v", "ih.lo", d), lambda lo=lo: lane_vec(np.ones(LANES), lo)),
                                 rt.mult_mask(rots[DH - 1 + d - 1], (site + ".v", "ih.hi", d),
                                              lambda hi=hi: lane_vec(np.ones(LANES), hi)))
                p = ops.mult(a, vd)
                acc[d] = p if acc[d] is None else ops.add(acc[d], p)
        out = [lane_total(rt, ops.add(x, ops.conjugate(x)), site + ".S", 0.5 / sigma) for x in acc]
        return [post(s) for s in out] if post else out
    out = []                                 # the op stream of plans captured before SANA_LA_HOIST, unchanged
    for d in range(DH):
        x = None
        for a, v in pairs:
            vd = rotate_in_head(rt, v, d, site + ".v")
            p = ops.mult(a, ops.conjugate(vd))
            x = p if x is None else ops.add(x, p)
        s = lane_total(rt, ops.add(x, ops.conjugate(x)), site + ".S", 0.5 / sigma)
        out.append(post(s) if post else s)
    return out


def num_rhs(rt, Sk, site):
    """SANA_LA_HOIST's la.num right-hand sides of one channel block, shared by every pair: per d > 0 the in-head
    rotation by -d of S_d split into its two masked rotations, (lo(s) rot(S_d, s), hi(s) rot(S_d, -d)), s = DH - d."""
    ops = rt.ops
    out = [None]
    for d in range(1, DH):
        sh = DH - d
        lo, hi = _ih_masks(sh)
        a = rt.mult_mask(ops.rotate(Sk[d], sh * LANES), (site + ".num", "ih.lo", sh), lambda lo=lo: lane_vec(np.ones(LANES), lo))
        b = rt.mult_mask(ops.rotate(Sk[d], -d * LANES), (site + ".num", "ih.hi", sh), lambda hi=hi: lane_vec(np.ones(LANES), hi))
        out.append((a, b))
    return out


def num_products(rt, q, S, site):
    """num = sum_d rot_in_head(q S_d, -d), one product at a time."""
    num = None
    for d in range(DH):
        t = rotate_in_head(rt, rt.ops.mult(q, S[d]), -d, site + ".num")
        num = t if num is None else rt.ops.add(num, t)
    return num


def num_lhs(rt, q, S0, rhs):
    """num = sum_d rot_in_head(q S_d, -d) as q S_0 + sum_d rot(q, s) A_d + rot(q, -d) B_d: q's 62 rotations one grid,
    the 63 products one chain of sums (one relinearisation under PC_MULT_SUM). Exact; q's path one level shallower."""
    ops = rt.ops
    steps = [(DH - d) * LANES for d in range(1, DH)] + [-d * LANES for d in range(1, DH)]
    rots = ops.rotate_many(q, steps)
    # the 62 masked products first (one meta: msum::fuse chains them, one relinearisation), q S_0 (one level higher:
    # S_0 has no mask) added last on its own (starting the chain with it refused all 63)
    acc = None
    for d in range(1, DH):
        a, b = rhs[d]
        p = ops.mult(rots[d - 1], a)
        acc = p if acc is None else ops.add(acc, p)
        acc = ops.add(acc, ops.mult(rots[DH - 1 + d - 1], b))
    return ops.add(acc, ops.mult(q, S0))
