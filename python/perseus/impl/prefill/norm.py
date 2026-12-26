"""LayerNorm / RMSNorm of both halves of a ciphertext, one inverse-sqrt chain per half or one shared by all."""
from __future__ import annotations

import math

import numpy as np

from ..layout import lanes_mask, lanes_periodic
from ..poly import eval_chebyshev, im_cleanse, inv_sqrt_newton_d2, rotsum
from .chunks import Chunks, join


def shift_lanes(rt, X2, shift, ch: Chunks, c: int, d_real: int, scale: float = 1.0):
    """X2 + scale (shift + i shift) on every filled lane (the folded LayerNorm shift)."""
    d = rt.dims
    na, nb = len(ch.lanes(2 * c)), len(ch.lanes(2 * c + 1)) if ch.has(2 * c + 1) else 0
    sh = np.asarray(shift, dtype=np.float64).ravel()[:d_real]

    def build():
        out = np.zeros(d.N, dtype=np.complex128)
        idx = np.arange(sh.shape[0]) * d.t
        for lane in range(d.t):
            out[idx + lane] = scale * sh * ((1.0 if lane < na else 0.0) + (1j if lane < nb else 0.0))
        return out
    return rt.add_mask(X2, ("pf.shift", rt.values_key(shift), na, nb, scale), build)


def norm_pair(rt, X, cfg, ch: Chunks, c: int, norm_fn):
    """2 (LN(A) + i LN(B)) of X = A + i B; each half is cleansed so its imaginary noise stays out of the other."""
    ops = rt.ops
    nA = im_cleanse(ops, norm_fn(rt, X, cfg, ch.lanes(2 * c)))
    if not ch.has(2 * c + 1):
        return nA
    nB = im_cleanse(ops, norm_fn(rt, ops.mult_i(X), cfg, ch.lanes(2 * c + 1)))
    return join(ops, nA, ops.negate(nB))


def _region_mask(d, R, k, val):
    """val on the slots of region k (slot s: (s // t) % R == k), zero elsewhere."""
    return np.where((np.arange(d.N) // d.t) % R == k, val, 0.0)


def norm_all(rt, Xs, cfg, ch: Chunks, rms: bool = False, max_period: int = 512):
    """norm_pair on every ciphertext with ONE inverse-sqrt chain: chunk k's statistic goes to region k of an
    (R t)-periodic ciphertext (R t <= max_period) and is spread back by a log R ladder."""
    ops, d = rt.ops, rt.dims
    N, t, dr = d.N, d.t, d.dim
    halves = []                              # (ct, half, lane scales, input, statistic)
    for c, X in enumerate(Xs):
        for half in (0, 1):
            if not ch.has(2 * c + half):
                continue
            pos = ch.lanes(2 * c + half)
            cs = tuple(round(math.sqrt(cfg.c_eff_sq(p)), 12) for p in pos)
            x2 = im_cleanse(ops, X if half == 0 else ops.mult_i(X))      # 2 Re X, or 2 Re(iX) = -2 B
            xs = rt.mult_mask(x2, ("ln.center.L", cs), lambda cs=cs: lanes_mask(N, dr, t, [0.5 * c_ for c_ in cs]))
            if rms:
                S = ops.tag_reduce(rotsum(ops, ops.square(xs), t, N), t)
                halves.append((c, half, cs, xs, S))
            else:
                mean = ops.tag_reduce(rotsum(ops, xs, t, N), t)
                mean = rt.mult_mask(mean, ("ln.scalemask.L", len(cs)),
                                    lambda n=len(cs): lanes_mask(N, dr, t, [-1.0 / dr] * n))
                centered = ops.add(xs, mean)
                var = ops.tag_reduce(rotsum(ops, ops.square(centered), t, N), t)
                halves.append((c, half, cs, centered, var))
    per = max(1, max_period // t)
    outs = {}
    for g0 in range(0, len(halves), per):
        grp = halves[g0:g0 + per]
        R = 1 << (len(grp) - 1).bit_length()
        V = None
        eps = np.zeros(N)
        for k, (_c, _h, cs, _x, st) in enumerate(grp):
            sc = 1.0 if rms else 1.0 / dr
            m = rt.mult_mask(st, ("pf.nreg", R, k, sc), lambda R=R, k=k, sc=sc: _region_mask(d, R, k, sc))
            V = m if V is None else ops.add(V, m)
            e = [(dr if rms else 1.0) * cfg.epsilon * c_ * c_ for c_ in cs]
            lane_e = lanes_periodic(N, t, e, (dr if rms else 1.0) * 0.5 * (cfg.cheb_lo + cfg.cheb_hi)
                                    if cfg.cheb_coeffs else 1.0)
            eps += np.where((np.arange(N) // t) % R == k, lane_e, 0.0)
        for k in range(len(grp), R):         # empty regions: a value in the seed's band
            eps += _region_mask(d, R, k, (dr if rms else 1.0) * 0.5 * (cfg.cheb_lo + cfg.cheb_hi)
                                if cfg.cheb_coeffs else 1.0)
        V = rt.add_mask(V, ("pf.neps", rms, R, tuple(g[2] for g in grp), cfg.epsilon), lambda eps=eps: eps)
        V = ops.tag_reduce(V, R * t)
        lo, hi = (dr * cfg.cheb_lo, dr * cfg.cheb_hi) if rms else (cfg.cheb_lo, cfg.cheb_hi)
        if not (cfg.cheb_coeffs and ops.ln_cheb):
            raise ValueError("norm_all: needs the Chebyshev inverse-sqrt seed (LN_CHEB=1, cheb_* config)")
        init = eval_chebyshev(ops, V, cfg.cheb_coeffs, lo, hi)
        xsc = 1.0 / ((dr if rms else 1.0) * cfg.inv_out_scale * cfg.inv_out_scale)
        inv = inv_sqrt_newton_d2(ops, V, init, cfg.cheb_nr_iters, xsc)
        ops.bootstrap_hint(inv, ops.headroom(4))
        for k, (c, half, _cs, x, _st) in enumerate(grp):
            ik = rt.mult_mask(inv, ("pf.nreg", R, k, 1.0), lambda R=R, k=k: _region_mask(d, R, k, 1.0))
            if R > 1:
                ik = ops.rotate_and_sum(ik, t, R * t)
            outs[(c, half)] = im_cleanse(ops, ops.mult(x, ik))
    res = []
    for c in range(len(Xs)):
        nA = outs[(c, 0)]
        res.append(nA if (c, 1) not in outs else join(ops, nA, ops.negate(outs[(c, 1)])))
    return res
