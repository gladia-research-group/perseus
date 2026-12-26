"""The softmax on packed scores, its reciprocal seeded per lane by the key count."""
from __future__ import annotations

import math

import numpy as np

from perseus.settings import switch

from .. import smcheb
from ..attention import _recip_rounds, sink_only
from ..poly import eval_chebyshev, eval_chebyshev_masked, im_cleanse, rotsum, rotsum_neg
from .chunks import Chunks, split
from .lanes import _lane_vec
from .scores import (
    _hp_pair,
    _kcs_of,
    _kp_pair,
    _kp_sum,
    _kp_upper,
    _kp_win,
    _layout_tag,
    _pair_of,
    _periodic_valid,
    _upper_of,
    _valid_of,
)
from .switches import _JOINT_FORCE

_DBG = bool(switch("PF_DEBUG", at_import=True))


class _KcExtrapolated:
    """Softmax config whose kc_r scales by C / kc past the calibrated counts instead of holding the last r."""

    def __init__(self, cfg):
        self._c = cfg

    def __getattr__(self, name):
        return getattr(self._c, name)

    def kc_r(self, i, kc):
        r = self._c.kc_r(i, kc)
        if self._c.sm_kc_r and self._c.log2delta2 > 0:
            C = len(self._c.sm_kc_r) // self._c.log2delta2
            if kc > C and r < 1.0:
                r *= C / float(kc)
        return r


def recip_lanes(rt, D, a_vals, b_vals, iters: int, key, cheb=None, upper=None):
    """1 / D by Goldschmidt with per-lane seed a - b D; D and the reciprocal share one complex ciphertext.
    `cheb` = (per-step kappa lanes, mu lanes): SM_CHEB_GS's scaled steps (poly.goldschmidt_recip). `upper`: a packed
    pair's second-t-lanes slots (_lane_vec; PF_SM_KPACK)."""
    ops, d = rt.ops, rt.dims
    key = key if upper is None else key + ("kp",)

    def lv(v):
        return _lane_vec(d, v, upper=upper)
    av = np.asarray(a_vals, dtype=np.float64)
    bv = np.asarray(b_vals, dtype=np.float64)
    hb = rt.mult_mask(D, ("pf.rcp.hb",) + key, lambda: lv(0.5 * bv))
    G = rt.add_mask(hb, ("pf.rcp.ha",) + key, lambda: lv(-0.5 * av))
    if cheb is not None:
        kap, mu = cheb
        X = rt.add_mask(ops.mult_i(D), ("pf.rcp.mu",) + key, lambda: lv(mu))
        P = ops.negate(ops.mult_i(ops.mult(G, X)))
        for j in range(iters - 1):
            F = rt.add_mask(ops.add(P, ops.conjugate(P)), ("pf.rcp.kap", j) + key,
                            lambda j=j: lv(2.0 * np.asarray(kap[j])))
            P = ops.mult(P, F)
        return ops.mult_i(ops.sub(ops.conjugate(P), P))
    nb = rt.mult_mask(D, ("pf.rcp.nb",) + key, lambda: lv(-0.5 * bv))
    im = rt.add_mask(nb, ("pf.rcp.pa",) + key, lambda: lv(0.5 * av))
    P = ops.add(ops.mult(D, G), ops.mult_i(im))
    for _ in range(1, iters):
        P = ops.mult(P, ops.add(ops.add(P, ops.conjugate(P)), 2.0))
    return ops.mult_i(ops.sub(ops.conjugate(P), P))


def _sm_active(d, cfg, ch: Chunks, c: int, prefix: bool, m: int, valid, f: float = 1.0, periodic=None):
    """(key, build) of score ciphertext m's active mask: 0.5 / kc per lane on the valid slots, times f."""
    lane_scale = [f * (0.5 if cfg.shift_vec else 0.5 / kc) for kc in _kcs_of(ch, c)]
    key = ("pf.sm.active" + (".sh" if cfg.shift_vec else ""), c, m) + ch.key_tag + (prefix,) + ((f,) if f != 1.0 else ()) + \
        (("per",) if m == periodic else ()) + _layout_tag(ch)
    return key, (lambda: np.where(valid, _lane_vec(d, lane_scale, upper=_upper_of(d, ch, c)), 0.0))


def shift_keys(rt, K, cfg, ch: Chunks):
    """SoftmaxCfg.shift_vec: every chunk's keys minus the head's public vector a_h, so q.K^T returns s - q.a_h, a move of
    the whole row the softmax does not see. A plaintext sum: no level, no product (the slots of no real score are
    masked by the score placing)."""
    d = rt.dims
    a = np.asarray(cfg.shift_vec, dtype=np.float64).reshape(d.H_real, d.d_head_real)

    def build():
        full = np.zeros((d.d_head, d.H))
        full[:d.d_head_real, :d.H_real] = -a.T
        return np.resize(np.repeat(full.ravel(), d.t), d.N)
    key = ("pf.kshift", "%08x" % (hash(cfg.shift_vec) & 0xffffffff))
    return [None if k is None else rt.add_mask(k, key, build) for k in K]


def centre_keys(rt, K, ch: Chunks):
    """A softmax centred on key 0 (cfg.ref_keys): every chunk's keys minus key 0's (chunk 0, lane 0), so q.K^T returns
    s - s_0. Key 0 is selected by one plaintext product and copied over the t lanes by the replicate-right ladder (no
    level); the slots of no real score stay 0, since the score placing masks select the real ones."""
    ops, d = rt.ops, rt.dims
    k0 = rt.mult_mask(K[0], ("pf.kref0", ch.t), lambda: (np.arange(d.N) % ch.t == 0).astype(float))
    k0 = rotsum_neg(ops, k0, ch.t)
    return [None if k is None else ops.sub(k, k0) for k in K]


def _score_mean(d, cfg, c, mean: float, kcs):
    """(key part, value) taken off chunk c's real scores: the clip range's middle, plus on a shifted softmax the head's
    b_h + g_h ln kc (a head-packed pair: chunk c0 + 1's heads moved half a group up)."""
    if not cfg.shift_vec:
        return (), mean
    h = (np.arange(d.N) % d.tH) // d.t
    if _hp_pair(c) is not None:
        h = h % (d.H // 2)
    b, g = np.zeros(d.H), np.zeros(d.H)
    b[:d.H_real], g[:d.H_real] = cfg.shift_bias, cfg.shift_lnkc or 0.0
    tag = "%08x" % (hash((cfg.shift_bias, cfg.shift_lnkc)) & 0xffffffff)
    return ("sh", tag), mean + b[h] + g[h] * math.log(kcs[0])


def _sm_cheb(rt, S, cfg, ch: Chunks, c: int, prefix: bool, m0: int = 0, periodic=None):
    """Score masks and the exp's Chebyshev of chunk c's score ciphertexts m0, m0 + 1, ...: [(z, valid)].
    SoftmaxCfg.exp_mask_fold: the active mask's 2^log2delta1-th root rides the series (poly.eval_chebyshev_masked), and
    _sm_tail applies no mask: (p M^(1/2^s))^(2^s) = p^(2^s) M, a level less after the exp."""
    ops, d = rt.ops, rt.dims
    mean = (cfg.clip_hi + cfg.clip_lo) / 2.0
    sf = 2.0 ** (-cfg.log2delta1 - cfg.log2delta2)
    pw = 2 ** cfg.log2delta1
    kcs = _kcs_of(ch, c)
    if cfg.shift_vec and (prefix or len(set(kcs)) > 1):
        raise ValueError("a shifted softmax in the prefill: bidirectional prompts (one key count), no prefix key")
    tag, off = _score_mean(d, cfg, c, mean, kcs)
    out = []
    for m, s in enumerate(S, m0):
        per = m == periodic
        valid = _periodic_valid(d, ch, c) if per else _valid_of(d, ch, c, m, prefix)
        s = rt.add_mask(s, ("pf.sm.score", c, m, cfg.clip_lo, mean) + ch.key_tag + (prefix,) + (("per",) if per else ())
                        + _layout_tag(ch) + tag,
                        lambda valid=valid: np.where(valid, -off, cfg.clip_lo - mean))
        if cfg.exp_mask_fold:
            key, build = _sm_active(d, cfg, ch, c, prefix, m, valid, periodic=periodic)
            root = lambda sc, build=build: (lambda: sc * build() ** (1.0 / pw))
            z = eval_chebyshev_masked(
                ops, s, cfg.cheb_coeffs, cfg.cheb_a / sf, cfg.cheb_b / sf, None,
                lambda ct, sc, key=key: rt.mult_mask(ct, key + ("fold", pw, sc), root(sc)),
                lambda ct, sc, key=key: rt.add_mask(ct, key + ("fold+", pw, sc), root(sc)))
        else:
            z = eval_chebyshev(ops, s, cfg.cheb_coeffs, cfg.cheb_a / sf, cfg.cheb_b / sf)
        out.append((z, valid))
    return out


def _sm_tail(rt, zs, cfg, ch: Chunks, c: int, prefix: bool, factor=None, m0: int = 0, periodic=None):
    """Squarings, cleanse and active mask (0.5 / kc per lane, times factor[j]) of chunk c's exps (the mask folded
    into the series under exp_mask_fold: _sm_cheb)."""
    ops, d = rt.ops, rt.dims
    if cfg.exp_mask_fold and factor is not None:
        raise ValueError("exp_mask_fold: the joint exp refresh (PF_SM_JOINT) is not folded")
    Z = []
    for j, (z, valid) in enumerate(zs):
        m = m0 + j
        for _ in range(cfg.log2delta1):
            z = ops.square(z)
        z = im_cleanse(ops, z)
        if cfg.exp_mask_fold:
            Z.append(z)
            continue
        f = 1.0 if factor is None else factor[j]
        Z.append(rt.mult_mask(z, *_sm_active(d, cfg, ch, c, prefix, m, valid, f, periodic)))
    return Z


def _sm_joint(rt, za, zb, cfg):
    """A chunk pair's exp Chebyshevs joined into one refresh point and split back; returns the active masks' factors."""
    ops = rt.ops
    n = min(len(za), len(zb))
    fa, fb = [1.0] * len(za), [1.0] * len(zb)
    back = 2.0 ** (-(2 ** cfg.log2delta1))
    for m in range(n):
        X = ops.add(za[m][0], ops.mult_i(zb[m][0]))
        if _JOINT_FORCE:
            ops.bootstrap(X)            # binding under a plan
        else:
            ops.bootstrap_hint(X, ops.headroom(2), True)
        a, b = split(ops, X)
        za[m] = (a, za[m][1]); zb[m] = (b, zb[m][1])
        fa[m] = fb[m] = back
    return fa, fb


def prefill_softmax(rt, S, cfg, ch: Chunks, c: int, prefix: bool = False, Z=None, periodic=None,
                    beside: bool = False):
    """softmax_thor over chunk c's packed scores S with per-lane (kc-dependent) reciprocal seeds.
    `Z`: precomputed masked exps (the joint path). A config centred on key 0 takes scores whose keys came off key 0
    (prefill_attention's centre_keys). `beside`: (z, 1 / s) of the last round instead of their products."""
    sink_only(cfg, "prefill_softmax", shift=True)
    ops, d = rt.ops, rt.dims
    c0 = _pair_of(c)
    pos = ch.lanes(c if c0 is None else c0)
    kcs = _kcs_of(ch, c)
    kp = _kp_pair(c) is not None
    if kp and (len(S) != 1 or periodic is not None):
        raise ValueError("PF_SM_KPACK: one score ciphertext per chunk, no periodic prefix one")
    upper = _kp_upper(d, ch) if kp else None
    if Z is None:     # cheb then tail per score ct: the captured op order
        Z = []
        for m in range(len(S)):
            (zc,) = _sm_cheb(rt, [S[m]], cfg, ch, c, prefix, m0=m, periodic=periodic)
            Z += _sm_tail(rt, [zc], cfg, ch, c, prefix, m0=m, periodic=periodic)
    lean = ops.sm_gs_first
    cheb = getattr(ops, "sm_cheb_gs", False)
    per_lane = [smcheb.rounds(cfg, kc) if cheb else _recip_rounds(_KcExtrapolated(cfg), kc, lean) for kc in kcs]
    Y = Z
    for k in range(len(per_lane[0])):
        if k:
            Z = [ops.square(im_cleanse(ops, y)) for y in Y]
        Zr = [z for m, z in enumerate(Z) if m != periodic]
        D = Zr[0] if len(Zr) == 1 else ops.add(Zr[0], Zr[1])
        for z in Zr[2:]:
            ops.inplace_add(D, z)
        if kp:
            D = ops.tag_reduce(_kp_sum(rt, D, ch), _kp_win(d, ch) * d.tH)
        else:
            D = rotsum(ops, D, d.tH, d.N)
            if periodic is not None:
                D = ops.add(D, Z[periodic])
            D = ops.tag_reduce(D, d.tH)
        rnd = [pl[k] for pl in per_lane]
        iters = rnd[0][2]
        a_vals = [r[0] * r[3] for r in rnd]
        b_vals = [r[1] * r[3] * r[3] for r in rnd]
        cv = None if not cheb else ([[r[4][0][j] for r in rnd] for j in range(iters - 1)], [r[4][1] for r in rnd])
        R = recip_lanes(rt, D, a_vals, b_vals, iters,
                        (tuple(round(v, 12) for v in a_vals), tuple(round(v, 15) for v in b_vals)), cv, upper)
        if _DBG:
            hv = (np.arange(d.N) % d.tH) // d.t < d.H_real
            dvv = np.real(D.vec)[hv].reshape(-1)
            if k == 0:
                per = np.real(D.vec).reshape(-1, d.tH)[0].reshape(d.H, d.t)[:d.H_real, :len(pos)]
                print("      D>8 at (head,pos):", [(int(h), int(pos[l])) for h, l in zip(*np.nonzero(per > 8))][:20])
            print(f"      round {k} c={c} D [{dvv.min():.3g},{dvv.max():.3g}] a {min(a_vals):.3g}..{max(a_vals):.3g} b {min(b_vals):.3g}..{max(b_vals):.3g} iters {iters} R*D [{np.nanmin(np.real(R.vec*D.vec)[hv]):.3g},{np.nanmax(np.real(R.vec*D.vec)[hv]):.3g}]")
        if beside and k == len(per_lane[0]) - 1:
            return Z, R
        if getattr(ops, "pf_sm_recip_hint", 0) and k < len(per_lane[0]) - 1:
            ops.bootstrap_hint(R, ops.headroom(ops.pf_sm_recip_hint))
        Y = [ops.mult(z, R) for z in Z]
    return Y
