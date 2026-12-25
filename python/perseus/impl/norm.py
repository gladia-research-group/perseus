"""LayerNorm from primitives (src/algorithms/norm/norm.cu with the cachemir helpers of
src/packing/cachemir/cachemir_norm_utils.cu and the affine of src/model/layer_norm.cu)."""
from __future__ import annotations

import math

import numpy as np

from .config import NormCfg
from .layout import active_token_mask, lane_vec, lanes_mask, lanes_periodic, stride_mask
from .poly import (eval_chebyshev, eval_remez_31, eval_taylor_inv_sqrt, im_cleanse, inv_sqrt_newton,
                   inv_sqrt_newton_d2, rotsum, taylor_inv_sqrt_coeffs)


def _seed_mid(cfg: NormCfg, dr: float = 1.0) -> float:
    """A variance in the inverse-sqrt seed's band (for empty prefill lanes)."""
    if cfg.cheb_coeffs and cfg.cheb_hi > cfg.cheb_lo:
        return dr * 0.5 * (cfg.cheb_lo + cfg.cheb_hi)
    return dr * 1.0


def norm_lanes(rt, x, cfg: NormCfg, lanes):
    """norm() on every lane of a prefill chunk (`lanes`: absolute positions); empty lanes stay in the seed's band."""
    ops, d = rt.ops, rt.dims
    N, t, dr = d.N, d.t, d.dim
    cs = tuple(round(math.sqrt(cfg.c_eff_sq(p)), 12) for p in lanes)
    n = len(cs)
    x2 = im_cleanse(ops, x)
    xs = rt.mult_mask(x2, ("ln.center.L", cs), lambda: lanes_mask(N, dr, t, [0.5 * c for c in cs]))
    mean = ops.tag_reduce(rotsum(ops, xs, t, N), t)
    mean = rt.mult_mask(mean, ("ln.scalemask.L", n), lambda: lanes_mask(N, dr, t, [-1.0 / dr] * n))
    centered = ops.add(xs, mean)
    var = ops.square(centered)
    var = ops.tag_reduce(rotsum(ops, var, t, N), t)
    var = ops.mult(var, 1.0 / dr)
    var = rt.add_mask(var, ("ln.eps.L", cfg.epsilon, cs, _seed_mid(cfg)),
                      lambda: lanes_periodic(N, t, [cfg.epsilon * c * c for c in cs], _seed_mid(cfg)))
    if cfg.cheb_coeffs and ops.ln_cheb:
        init = eval_chebyshev(ops, var, cfg.cheb_coeffs, cfg.cheb_lo, cfg.cheb_hi)
        inv = inv_sqrt_newton_d2(ops, var, init, cfg.cheb_nr_iters,
                                 1.0 / (cfg.inv_out_scale * cfg.inv_out_scale))
    elif cfg.method == "remez":
        init = eval_remez_31(ops, var, cfg.Ncoeffs, cfg.Dcoeffs, cfg.lin_alpha, cfg.lin_beta, cfg.gs_iters)
        inv = inv_sqrt_newton(ops, var, init, cfg.nr_iters, 1.0 / (cfg.inv_out_scale * cfg.inv_out_scale))
    else:
        init = eval_taylor_inv_sqrt(ops, var, taylor_inv_sqrt_coeffs(cfg.taylor_z0), cfg.taylor_z0)
        inv = inv_sqrt_newton(ops, var, init, cfg.nr_iters, 1.0)
    ops.bootstrap_hint(inv, ops.headroom(4))
    return ops.mult(centered, inv)


def rms_norm_lanes(rt, x, cfg: NormCfg, lanes):
    """rms_norm() on every token lane of a prefill chunk (see norm_lanes)."""
    ops, d = rt.ops, rt.dims
    N, t, dr = d.N, d.t, d.dim
    if not cfg.cheb_coeffs:
        raise ValueError("rms_norm: the config has no Chebyshev seed (cheb_coeffs)")
    cs = tuple(round(math.sqrt(cfg.c_eff_sq(p)), 12) for p in lanes)
    x2 = im_cleanse(ops, x)
    xs = rt.mult_mask(x2, ("ln.center.L", cs), lambda: lanes_mask(N, dr, t, [0.5 * c for c in cs]))
    S = ops.tag_reduce(rotsum(ops, ops.square(xs), t, N), t)
    S = rt.add_mask(S, ("rms.eps.L", cfg.epsilon, cs, _seed_mid(cfg, dr)),
                    lambda: lanes_periodic(N, t, [dr * cfg.epsilon * c * c for c in cs], _seed_mid(cfg, dr)))
    init = eval_chebyshev(ops, S, cfg.cheb_coeffs, dr * cfg.cheb_lo, dr * cfg.cheb_hi)
    inv = inv_sqrt_newton_d2(ops, S, init, cfg.cheb_nr_iters,
                             1.0 / (dr * cfg.inv_out_scale * cfg.inv_out_scale))
    ops.bootstrap_hint(inv, ops.headroom(4))
    return ops.mult(xs, inv)


def _spru_consts(cfg: NormCfg, d):
    """(a, b, s, o) of _norm_spru: the Chebyshev's argument u = s var - o, var = m2 - mu^2 (+ eps c^2), from the
    refreshed slot mean a mu + i b m2 with 2 a = sqrt(s) and 2 b = s (so re^2 = s mu^2 and im = s m2 cost no
    constant product)."""
    s = 2.0 / (cfg.cheb_hi - cfg.cheb_lo)
    o = (cfg.cheb_hi + cfg.cheb_lo) / (cfg.cheb_hi - cfg.cheb_lo)
    return 0.5 * math.sqrt(s), 0.5 * s, s, o


def _spru_items(cfg: NormCfg, d, c: float):
    """The two position-scaled masks of _norm_spru: N/d (a, b) times c on the token's slots."""
    a, b, _s, _o = _spru_consts(cfg, d)
    k = d.N / d.dim
    return [(("ln.spru.a", c, a), lambda: active_token_mask(d.N, d.dim, d.t, 0.5 * c * k * a)),
            (("ln.spru.b", c, b), lambda: active_token_mask(d.N, d.dim, d.t, 0.5 * c * k * b))]


def _norm_spru(rt, x2, xs, cfg: NormCfg, c: float):
    """norm() with the token's statistics from ONE 1-slot refresh instead of the mean and variance ladders (22 + 35
    hoisted rotations): z = (N/d) (a xs + i b xs^2) on the token's slots, stamped one slot; that refresh (SPRU,
    bts/spru.rs) returns the slot mean of ANY input, Re and Im, so it lands as a mu + i b m2 in every slot (mu, m2
    the mean and mean square of xs = c x over the d real features). One conjugation splits it; var = m2 - mu^2.
    The hint fires at any level (threshold 0): the plan places that refresh (its landing and factor) and must route
    it on 1 slot."""
    ops, d = rt.ops, rt.dims
    N, t, dr = d.N, d.t, d.dim
    a, b, s, o = _spru_consts(cfg, d)
    (ka, fa), (kb, fb) = _spru_items(cfg, d, c)
    xa = rt.mult_mask(x2, ka, fa)                         # (N/d) a xs
    xb = rt.mult_mask(x2, kb, fb)                         # (N/d) b xs
    z = ops.add(xa, ops.mult_i(ops.mult(xs, xb)))         # (N/d) (a xs + i b xs^2)
    z = ops.tag_reduce(z, 1)
    ops.bootstrap_hint(z, 0)                              # -> a mu + i b m2 in every slot
    zc = ops.conjugate(z)
    re = ops.add(z, zc)                                   # sqrt(s) mu
    im = ops.mult_i(ops.sub(zc, z))                       # s m2
    u = ops.sub(im, ops.square(re))                       # s (m2 - mu^2)
    u = ops.add(u, s * cfg.epsilon * c * c - o)           # s (var + eps c^2) - o, in [-1, 1]
    init = eval_chebyshev(ops, u, cfg.cheb_coeffs, -1.0, 1.0)
    if cfg.cheb_nr_iters > 0:
        var = ops.add(ops.mult(u, 1.0 / s), o / s)
        inv = inv_sqrt_newton_d2(ops, var, init, cfg.cheb_nr_iters, 1.0 / (cfg.inv_out_scale * cfg.inv_out_scale))
    else:
        inv = init
    mean = rt.mult_mask(re, ("ln.spru.mu", a), lambda: stride_mask(N, dr, t, -0.5 / a))
    centered = ops.add(xs, mean)
    if getattr(ops, "realize_shared", False):
        ops.realize(centered)
    ops.bootstrap_hint(inv, ops.headroom(4))
    return ops.mult(centered, inv)


def _norm_zladder(rt, xs, cfg: NormCfg, c: float):
    """norm() with the token's sum and sum of squares on ONE complex ladder: z = alpha xs + i beta xs^2 summed over
    every slot (the stride-t ladder, then the t lanes: 22 + 10 hoisted rotations instead of the mean's 22 and the
    variance's 35), split by one conjugation; var = m2 - mu^2. alpha, beta (constant products, no plaintext) make
    the split's halves sqrt(s) mu and s m2, so the Chebyshev's argument u = im - re^2 + const costs no affine
    level; the centring reads the mean from the same split. The refreshes stay the plan's (var or inv)."""
    ops, d = rt.ops, rt.dims
    N, t, dr = d.N, d.t, d.dim
    _a, _b, s, o = _spru_consts(cfg, d)
    alpha, beta = 0.5 * math.sqrt(s) / dr, 0.5 * s / dr
    z = ops.add(ops.mult(xs, alpha), ops.mult_i(ops.mult(ops.square(xs), beta)))
    z = ops.tag_reduce(rotsum(ops, rotsum(ops, z, t, N), 1, t), 1)       # alpha S1 + i beta S2 in every slot
    zc = ops.conjugate(z)
    re = ops.add(z, zc)                                   # sqrt(s) mu
    im = ops.mult_i(ops.sub(zc, z))                       # s m2
    u = ops.sub(im, ops.square(re))                       # s (m2 - mu^2)
    u = ops.add(u, s * cfg.epsilon * c * c - o)           # s (var + eps c^2) - o, in [-1, 1]
    init = eval_chebyshev(ops, u, cfg.cheb_coeffs, -1.0, 1.0)
    if cfg.cheb_nr_iters > 0:
        var = ops.add(ops.mult(u, 1.0 / s), o / s)
        inv = inv_sqrt_newton_d2(ops, var, init, cfg.cheb_nr_iters, 1.0 / (cfg.inv_out_scale * cfg.inv_out_scale))
    else:
        inv = init
    mean = rt.mult_mask(re, ("ln.zl.mu", s), lambda: stride_mask(N, dr, t, -1.0 / math.sqrt(s)))
    centered = ops.add(xs, mean)
    if getattr(ops, "realize_shared", False):
        ops.realize(centered)
    ops.bootstrap_hint(inv, ops.headroom(4))
    return ops.mult(centered, inv)


def norm(rt, x, cfg: NormCfg, pos: int):
    """norm(): returns inv_out_scale * LN(x) on the lanes (no gamma/beta); pos is the
    absolute token position (capture_t) selecting center_scale_sq."""
    ops, d = rt.ops, rt.dims
    N, t, dr = d.N, d.t, d.dim
    c2 = cfg.c_eff_sq(pos)
    c = math.sqrt(c2)
    # im_cleanse + centering-scale mask (norm.cu)
    x2 = im_cleanse(ops, x)
    xs = rt.mult_mask(x2, ("ln.center", c), lambda: active_token_mask(N, dr, t, 0.5 * c))
    if cfg.spru and cfg.cheb_coeffs and ops.ln_cheb:
        return _norm_spru(rt, x2, xs, cfg, c)
    if cfg.zladder and cfg.cheb_coeffs and ops.ln_cheb:
        return _norm_zladder(rt, xs, cfg, c)
    # mean: mod-t class sum (cachemir_norm_utils.cu) times -1/d on the lanes (norm.cu)
    mean = ops.tag_reduce(rotsum(ops, xs, t, N), t)       # t-periodic (mod-t class sum)
    mean = rt.mult_mask(mean, "ln.scalemask", lambda: stride_mask(N, dr, t, -1.0 / dr))
    centered = ops.add(xs, mean)
    if getattr(ops, "realize_shared", False):
        ops.realize(centered)                             # read by the square and the final product only
    # biased variance broadcast to every slot (cachemir_norm_utils.cu) + eps*c^2.
    # FUSED_LN_VAR: the square may sit at the ceiling (no reactive refresh), the all-slot
    # ladder stops at the sparse slot count and the fold bootstrap finishes it and divides
    # by the real width in one refresh
    if ops.fused_ln_var:
        with ops.suppress_auto_bts():
            var = ops.square(centered)
        s_eff = ops.fold_slots_for(1)
        if s_eff > 1:
            var = rotsum(ops, var, 1, s_eff)
        ops.fold_bootstrap(var, s_eff, dr)
        var = ops.tag_reduce(var, 1)
    else:
        var = ops.square(centered)
        var = ops.tag_reduce(rotsum(ops, var, 1, N), 1)   # broadcast constant
        var = ops.mult(var, 1.0 / dr)
    var = ops.add(var, cfg.epsilon * c2)
    # inverse sqrt: init + Newton (norm.cu); under LN_CHEB a cheb_* config replaces the Remez
    # seed with a Chebyshev one on the data band
    if cfg.cheb_coeffs and ops.ln_cheb:
        init = eval_chebyshev(ops, var, cfg.cheb_coeffs, cfg.cheb_lo, cfg.cheb_hi)
        inv = inv_sqrt_newton_d2(ops, var, init, cfg.cheb_nr_iters,
                                 1.0 / (cfg.inv_out_scale * cfg.inv_out_scale))
        ops.bootstrap_hint(inv, ops.headroom(4))
        return ops.mult(centered, inv)
    if cfg.method == "remez":
        init = eval_remez_31(ops, var, cfg.Ncoeffs, cfg.Dcoeffs, cfg.lin_alpha, cfg.lin_beta,
                             cfg.gs_iters)
        nx_scale = 1.0 / (cfg.inv_out_scale * cfg.inv_out_scale)
    else:
        init = eval_taylor_inv_sqrt(ops, var, taylor_inv_sqrt_coeffs(cfg.taylor_z0), cfg.taylor_z0)
        nx_scale = 1.0
    inv = inv_sqrt_newton(ops, var, init, cfg.nr_iters, nx_scale)
    ops.bootstrap_hint(inv, ops.headroom(4))
    return ops.mult(centered, inv)


def _rms_spru(rt, x2, xs, cfg: NormCfg, c: float, xg=None):
    """rms_norm() with the token's mean square from ONE 1-slot refresh instead of the all-slot ladder (_norm_spru's
    rule for RMSNorm's one statistic): z = (N/d) b xs^2 on the token's slots, stamped one slot; the refresh (SPRU)
    returns its slot mean b m2 in every slot, one conjugation keeps the real part (2 b = s: s m2), and the Chebyshev
    seed runs on u = s (m2 + eps c^2) - o in [-1, 1], the normalised argument rms_norm's seed takes on S / d.
    `xg`: the input times its gamma (rms_norm's post-norm gamma), the product the inverse root scales (xs without)."""
    inv = _rms_inv_spru(rt, x2, xs, cfg, c)
    rt.ops.bootstrap_hint(inv, rt.ops.headroom(4))
    return rt.ops.mult(xs if xg is None else xg, inv)


def _rms_inv_spru(rt, x2, xs, cfg: NormCfg, c: float):
    """_rms_spru's inverse root."""
    ops, d = rt.ops, rt.dims
    _a, _b, s, o = _spru_consts(cfg, d)
    (_ka, _fa), (kb, fb) = _spru_items(cfg, d, c)
    z = ops.tag_reduce(ops.mult(xs, rt.mult_mask(x2, kb, fb)), 1)    # (N/d) b xs^2
    ops.bootstrap_hint(z, 0)                                           # -> b m2 in every slot
    u = ops.add(ops.add(z, ops.conjugate(z)), s * cfg.epsilon * c * c - o)
    init = eval_chebyshev(ops, u, cfg.cheb_coeffs, -1.0, 1.0)
    if cfg.cheb_nr_iters > 0:
        S = ops.add(ops.mult(u, d.dim / s), d.dim * o / s)             # sum (c x)^2 + d eps c^2, rms_norm's S
        return inv_sqrt_newton_d2(ops, S, init, cfg.cheb_nr_iters, 1.0 / (d.dim * cfg.inv_out_scale * cfg.inv_out_scale))
    return init


def rms_norm_late(rt, x, cfg: NormCfg, pos: int):
    """RMSNorm's two factors apart, (c x on the lanes, its inverse root): their product is rms_norm's output. A caller
    whose next step is linear applies the root, a broadcast constant, to the linear's outputs: the linear then waits
    neither for the mean square nor for the series. The mean square comes from one 1-slot refresh (_rms_spru, whatever
    cfg.spru says), so x itself may sit at the bottom of the chain."""
    ops, d = rt.ops, rt.dims
    if not (cfg.cheb_coeffs and ops.ln_cheb):
        raise ValueError("rms_norm_late: needs the config's Chebyshev seed (cheb_coeffs) and LN_CHEB=1")
    c = math.sqrt(cfg.c_eff_sq(pos))
    x2 = im_cleanse(ops, x)
    xs = rt.mult_mask(x2, ("ln.center", c), lambda: active_token_mask(d.N, d.dim, d.t, 0.5 * c))
    return xs, _rms_inv_spru(rt, x2, xs, cfg, c)


def _rms_fold(ops, cfg: NormCfg) -> bool:
    """RMS_AFFINE_FOLD=1 (off by default; only the seeds that take no Newton iteration, which reads the sum itself)."""
    return bool(getattr(ops, "rms_affine_fold", False)) and cfg.cheb_nr_iters <= 0


def _rms_inv_folded(rt, x2, cfg: NormCfg, c: float):
    """rms_norm's inverse root with the seed's input map folded into the mask in front of the square: the sum over
    (sqrt(s / d) c x)^2 is s m2, so u = s (m2 + eps c^2) - o reaches the series on [-1, 1] without its affine product (one
    level less on the norm's path). The final product keeps the plain mask (a second plaintext product at the same
    level).

    RMS_LANE0=1 (off by default): the squares are zero off token lane 0, so lane 0 is summed alone, one stage of the ladder
    less, and u has period t. On the empty lanes u = -o + .., a little below the band: the series is still 1 / sqrt there
    (at most 2.8 times its largest value in the band for the shipped configs) and meets the final product's zeros. The copy
    (`x + 0`, no launch under PC_DROP_CLONES) stands for the stage left out (LADDER_RADIX_BITS=3, t = 8), so a plan's names,
    levels and degrees hold."""
    ops, d = rt.ops, rt.dims
    _a, _b, s, o = _spru_consts(cfg, d)
    k = math.sqrt(s / d.dim)
    z = ops.square(rt.mult_mask(x2, ("ln.center.fold", c, k), lambda: active_token_mask(d.N, d.dim, d.t, 0.5 * c * k)))
    if getattr(ops, "rms_lane0", False) and d.t > 1:
        u = ops.tag_reduce(rotsum(ops, ops.copy(z), d.t, d.N), d.t)
    else:
        u = ops.tag_reduce(rotsum(ops, z, 1, d.N), 1)                  # broadcast constant
    inv = eval_chebyshev(ops, ops.add(u, s * cfg.epsilon * c * c - o), cfg.cheb_coeffs, -1.0, 1.0)
    ops.bootstrap_hint(inv, ops.headroom(4))
    return inv


def rms_norm(rt, x, cfg: NormCfg, pos: int, gamma=None, tag: str | None = None):
    """RMSNorm without its gamma (the next linear carries gamma / inv_out_scale):
    inv_out_scale * x / sqrt(mean(x^2) + eps) on the lanes. The norm() pipeline minus the mean:
    the centering scale c, the all-slot ladder of (c x)^2, and the Chebyshev seed + Newton
    inverse sqrt of z = c^2 (mean(x^2) + eps) (LN_CHEB's path; the config carries no Remez
    seed). The 1/d of the mean rides the seed's interval and the Newton constant, so the sum
    S = sum (c x)^2 + d eps c^2 enters both directly (examples/rmsnorm_from_primitives.py). ``gamma`` (per feature,
    `tag` names its mask): gamma / inv_out_scale applied here, for a norm no linear follows (Gemma-2's post norms), on
    a second product of the input beside the sum of squares (no level on the norm's path)."""
    ops, d = rt.ops, rt.dims
    N, t, dr = d.N, d.t, d.dim
    if not cfg.cheb_coeffs:
        raise ValueError("rms_norm: the config has no Chebyshev seed (cheb_coeffs)")
    c2 = cfg.c_eff_sq(pos)
    c = math.sqrt(c2)
    x2 = im_cleanse(ops, x)
    xs = rt.mult_mask(x2, ("ln.center", c), lambda: active_token_mask(N, dr, t, 0.5 * c))
    xg = xs
    if gamma is not None:
        if tag is None:
            raise ValueError("rms_norm: a gamma needs its mask tag")
        g = np.asarray(gamma, dtype=np.float64)
        xg = rt.mult_mask(x2, (tag, "gamma", c), lambda: lane_vec(0.5 * c * g, N, t))
    if cfg.spru and ops.ln_cheb:
        return _rms_spru(rt, x2, xs, cfg, c, xg)
    if _rms_fold(ops, cfg):
        return ops.mult(xg, _rms_inv_folded(rt, x2, cfg, c))
    S = ops.tag_reduce(rotsum(ops, ops.square(xs), 1, N), 1)       # broadcast constant
    S = ops.add(S, dr * cfg.epsilon * c2)
    init = eval_chebyshev(ops, S, cfg.cheb_coeffs, dr * cfg.cheb_lo, dr * cfg.cheb_hi)
    inv = inv_sqrt_newton_d2(ops, S, init, cfg.cheb_nr_iters,
                             1.0 / (dr * cfg.inv_out_scale * cfg.inv_out_scale))
    ops.bootstrap_hint(inv, ops.headroom(4))
    return ops.mult(xg, inv)


def _lane(rt, tag, part, v):
    """`lane_vec(v)` memoised per site. The slot plaintext behind it is encoded once, but the
    numpy lane vector was being rebuilt (a scatter over N slots) at every visit."""
    d = rt.dims
    if tag is None:
        return lane_vec(v, d.N, d.t)
    return rt.mask((tag, part), lambda: lane_vec(v, d.N, d.t))


def ln_affine(rt, normed, gamma_desc, beta, tag=None):
    """layer_norm.cu: normed * gamma + beta with the per-feature lane layout;
    gamma_desc is gamma / inv_out_scale (weight_loader.h)."""
    ops = rt.ops
    y = ops.mult_pt(normed, _lane(rt, tag, "gamma", gamma_desc),
                    key=None if tag is None else tag + ".gamma")
    return ops.add_pt(y, _lane(rt, tag, "beta", beta),
                      key=None if tag is None else tag + ".beta")


def ln_shift(rt, normed, shift, tag=None):
    """The folded form (layer_norm.cu): beta/gamma rides the normalized input."""
    return rt.ops.add_pt(normed, _lane(rt, tag, "shift", shift),
                         key=None if tag is None else tag + ".shift")


def layer_norm(rt, x, cfg: NormCfg, pos: int, *, shift=None, gamma_desc=None, beta=None, tag=None):
    """layer_norm.cu: folded (shift) or unfolded (gamma/beta)."""
    normed = norm(rt, x, cfg, pos)
    if shift is not None:
        return ln_shift(rt, normed, shift, tag)
    rt.ops.fhe.maybe_bootstrap(normed)
    return ln_affine(rt, normed, gamma_desc, beta, tag)


def norm_step_masks(rt, cfg: NormCfg, pos: int):
    """The per-step mask of a norm site: the centering scale of position `pos` (norm.cu;
    a run-constant mask when the config has no per-position center_scale_sq)."""
    d = rt.dims
    c = math.sqrt(cfg.c_eff_sq(pos))
    items = [(("ln.center", c), lambda: active_token_mask(d.N, d.dim, d.t, 0.5 * c))]
    if cfg.spru and cfg.cheb_coeffs and getattr(rt.ops, "ln_cheb", True):
        items += _spru_items(cfg, d, c)
    return items
