"""Single-refresh softmax for Llama decode. Constants come from an offline per-layer fit."""
import math
import numpy as np
from .. import smcheb
from ..layout import active_mask, hrs_pos0, real_head_half_mask
from ..poly import cheb_mask_scales_terms, eval_chebyshev_masked, goldschmidt_recip, im_cleanse, rotsum, rotsum_neg
from .score_layout import sm_periodic, _gp_scope, _gp_out
from .softmax_masks import sm_fold_affine, _softmax_mask_items


def _coefficients(cfg):
    """The mask collector and evaluation must see exactly the same scaled coefficients."""
    m, _, _, _, scale, *rest = cfg.single_refresh
    phi = rest[5+m:]
    shared = 1. if phi else scale
    power = 2 ** (cfg.log2delta1 - 1)
    primary = tuple(a * (shared / 2)**(1 / power) for a in cfg.cheb_coeffs)
    secondary = tuple(a * (scale / 2)**(1 / (cfg.log2delta1 - 1)) for a in phi)
    return primary, secondary


def _active(d, kc, per, sc):
    return ("sm.one", kc, per, sc), lambda: sc * 2 * kc * active_mask(d, kc, periodic=per)


def active_items(d, cfg, kc, per):
    return [_active(d, kc, per, sc) for coeff in _coefficients(cfg) if coeff
            for sc in cheb_mask_scales_terms(coeff)]


def single_refresh(rt, scores, cfg, kc, folded, beside):
    op, d = rt.ops, rt.dims
    per = sm_periodic(rt, kc)
    if not (folded and beside and cfg.shift_vec and cfg.exp_mask_fold == 2 and
            per and d.t == 8 and d.tH == 256 and 1 <= kc <= 512 and not cfg.log2delta2):
        raise ValueError("single_refresh needs shifted, folded, periodic 32-head decode with SM_PV_BESIDE")
    m, gain, xlo, lam, scale, b, c, rn, norm, *tail = cfg.single_refresh
    al = tail[:m+1]
    primary, phi = _coefficients(cfg)
    if m not in (3, 4) or cfg.log2delta1 not in (2, 3) or len(phi) not in (0, 15) or not 0 < xlo < 1:
        raise ValueError("invalid single-refresh fit")
    items = _softmax_mask_items(d, cfg, kc, per, sm_fold_affine(rt, cfg))
    x = rt.add_mask(scores, *items[0])

    def series(coeff):
        def mask(f, ct, sc):
            return f(ct, *_active(d, kc, per, sc))
        return eval_chebyshev_masked(op, x, coeff, -1., 1., None,
                                     lambda ct, sc: mask(rt.mult_mask, ct, sc),
                                     lambda ct, sc: mask(rt.add_mask, ct, sc), leaf_terms="budget")

    def total(v):
        with _gp_scope(rt, per):
            if per > 1:
                v = op.tag_reduce(rotsum(op, v, d.tH, per * d.tH), d.tH)
        return op.tag_reduce(_gp_out(rt, rotsum(op, v, 1, d.t)), d.tH)

    def mask(v, k):
        return rt.mult_mask(v, ("sm.one.lane", k), lambda: k * hrs_pos0(d))

    def const(v, k):
        return rt.add_mask(v, ("sm.one.shift", k), lambda: k * hrs_pos0(d))

    def double(v, times):
        for _ in range(times):
            v = op.add(v, v)
        return v

    # Route the driver's scale through its series. When shared, the full sum
    # and P.V gain the same factor, so only the payload normalizer changes.
    shared = 1. if phi else scale
    w = series(primary)
    for _ in range(cfg.log2delta1 - 1):
        w = op.square(w)
    w = im_cleanse(op, w)
    driver = w
    if phi:
        driver = series(phi)
        if cfg.log2delta1 == 3:
            driver = op.square(driver)
        driver = im_cleanse(op, driver)
    full = op.square(double(w, gain))
    u, S = total(driver), total(full)
    norm *= shared ** 2

    # D = u E / lam^3, R proportional to E. Normalize X at the second step.
    E = op.add(op.mult(u, op.add(u, b)), c)
    a0, b0 = smcheb.cheb_seed(xlo, 1.)
    kap, k0, _ = smcheb.step_consts(smcheb.z0_of(xlo, 1.), 9)
    # After the complex split D' = slope X. The reciprocal seed becomes
    # a0 k0 / slope - 4 D', so its slope needs only additions.
    slope = math.sqrt(b0 * k0 / 4)
    rho = math.sqrt(slope / (2 * norm))
    D = op.mult(mask(u, 1 / lam**3), E)
    Dr = op.mult(mask(u, rho / lam**3), E)
    split = m == 4
    R = mask(E, (2 * al[m-1] if split else 1.) / (2 * rn))
    T = op.mult(S, op.square(E))
    for j in range(m):
        F = const(op.negate(D), 2 * al[j])
        F2 = op.square(const(op.negate(Dr), 2 * al[j] * rho) if j == 1 else F)
        if j == 0:
            Dr = op.mult(Dr, F)
        if j < m - 1:
            D = op.mult(D, F)
        if split and j == m - 1:
            tail_factor = mask(F, 1 / (4 * al[j]))
        else:
            R = op.mult(R, F)
        T = op.mult(T, F2)
    if split:
        imag = op.add(R, op.rotate(tail_factor, -1))
        for step in (2, 4):
            imag = op.add(imag, op.rotate(imag, -step))
        packed = op.add(rotsum_neg(op, T, d.t), op.mult_i(imag))
    else:
        packed = rotsum_neg(op, op.add(T, op.mult_i(R)), d.t)
    packed = op.tag_reduce(packed, d.tH)
    conj = op.conjugate(packed)
    X = op.add(packed, conj)
    R = op.mult_i(op.sub(conj, packed))
    if split:
        R = op.mult(R, op.rotate(R, 1))
    # Read a replicated lane away from slot zero. Put the tok0 mask in
    # lane two for the packed seed, then rotate the final result back.
    k = max(0, round(math.log2(rn / math.sqrt(norm))))
    mu = slope * rn**2 / (norm * 4**k)
    recip = goldschmidt_recip(op, X, a0 * k0 / slope, 4., 9, Dh=op.add(X, X), cheb=(kap, mu),
          num=lambda ct, val: rt.add_mask(ct, ("sm.one.pv", val), lambda: val * np.roll(real_head_half_mask(d), 2)))
    recip = op.mult(recip, op.square(double(R, k)))
    return full, op.rotate(recip, 2)
