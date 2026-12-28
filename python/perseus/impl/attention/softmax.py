"""The THOR softmax: the masked exponentials and their division by the head sum."""
from __future__ import annotations

import math

from ..config import SoftmaxCfg
from ..layout import real_head_half_mask
from ..poly import eval_chebyshev, eval_chebyshev_masked, goldschmidt_inv_ndf, goldschmidt_recip, im_cleanse
from .head_pack import _hp
from .pair_heads import _pair
from .raises import _num_refresh
from .reciprocal import _recip_rounds_ops, _seed_site, first_iters, head_reduce_sum
from .score_layout import _general, _key_lanes, sm_periodic
from .softmax_masks import _exp_fold_scales, _softmax_mask_items, sm_fold_affine


def _thor_exp(rt, scores, cfg: SoftmaxCfg, kc: int, folded: bool = False):
    """The masked exponentials of softmax_thor, before its divisions."""
    ops, d = rt.ops, rt.dims
    affine = sm_fold_affine(rt, cfg) if folded else (1.0, 0.0)   # `folded`: q.K^T already applied alpha (mha)
    items = _softmax_mask_items(d, cfg, kc, sm_periodic(rt, kc), affine, _pair(rt, cfg, kc), _hp(rt))
    ct = rt.add_mask(scores, *items[0])
    sf = 2.0 ** (-cfg.log2delta1 - cfg.log2delta2)
    if not cfg.cheb_coeffs:
        raise ValueError("softmax: cfg.cheb_coeffs is empty (only the Chebyshev exp is ported)")
    # the scores arrive as alpha x - beta (SM_FOLD): the identity map costs no level
    a, b = (-1.0, 1.0) if affine != (1.0, 0.0) else (cfg.cheb_a / sf, cfg.cheb_b / sf)
    if cfg.exp_mask_fold:       # the active mask's root rides the series: (p M^(1/2^s))^(2^s) = p^(2^s) M
        fold = dict(zip(_exp_fold_scales(cfg), items[1:]))
        z = eval_chebyshev_masked(ops, ct, cfg.cheb_coeffs, a, b, None, lambda c, sc: rt.mult_mask(c, *fold[sc]),
                                  (lambda c, sc: rt.add_mask(c, *fold[sc])) if cfg.exp_mask_fold == 2 else None,
                                  leaf_terms="budget")
    else:
        z = eval_chebyshev(ops, ct, cfg.cheb_coeffs, a, b)
    refresh = _gs_num_refresh(ops, cfg) and _gs_num_first(cfg) == 0      # only when round 0 is folded
    for i in range(cfg.log2delta1):
        if refresh and i == cfg.log2delta1 - 1:
            z = _num_refresh(ops, z, 0)     # SoftmaxCfg.gs_num_refresh: before the last squaring
        if cfg.half_first and i == cfg.log2delta1 - 1:
            half = im_cleanse(ops, z)       # e^(s / 2) times sqrt(2)
            if cfg.half_first == 2:         # the full exponentials are never formed
                return None, half
        z = ops.square(z)
    z = im_cleanse(ops, z)
    if cfg.half_first:
        return z, half
    return z if cfg.exp_mask_fold else rt.mult_mask(z, *items[1])


def _gs_num_refresh(ops, cfg: SoftmaxCfg) -> bool:
    """SoftmaxCfg.gs_num_refresh: each round's numerator refreshed before its last squaring (gs_num only)."""
    return bool(int(getattr(cfg, "gs_num", 0) or 0)) and bool(int(getattr(cfg, "gs_num_refresh", 0) or 0)) \
        and ops.complex_payload and getattr(ops, "sm_cheb_gs", False)


def _gs_num_first(cfg: SoftmaxCfg) -> int:
    """SoftmaxCfg.gs_num_first: the first reciprocal round gs_num folds (earlier rounds keep their product)."""
    return int(getattr(cfg, "gs_num_first", 0) or 0)


def _pv_beside(rt, cfg: SoftmaxCfg, kc: int) -> bool:
    """SM_PV_BESIDE=1 where it applies: the packed Chebyshev-scaled reciprocal (a complex payload, SM_CHEB_GS,
    SM_DEN_RECIP) and the general periodic P.V of unpaired heads over full key blocks."""
    ops = rt.ops
    return (bool(getattr(ops, "pv_beside", False)) and ops.complex_payload and getattr(ops, "sm_cheb_gs", False)
            and ops.sm_den_recip and _general(rt) and bool(sm_periodic(rt, kc)) and not _pair(rt, cfg, kc)
            and _key_lanes(rt.dims, cfg, kc) in (0, rt.dims.t))


def _softmax_recip(rt, z, cfg: SoftmaxCfg, kc: int, beside: bool = False):
    """softmax_thor's divisions as z * (1/s) (SM_DEN_RECIP=1): the Goldschmidt iterations run
    on the head sum's own tH-periodic ciphertext (goldschmidt_recip), whose refreshes route
    sparse, and the scores take one product per round instead of one per iteration. The
    refinement scalar c leaves the scores, z / s = (c z) / (c s): it only calibrates the seed.
    Same arithmetic as the default path. `beside` (_pv_beside): the last round's scores z and M / s, M the tok0 half
    mask, instead of z / s: P.V reads z while the reciprocal runs."""
    ops = rt.ops
    fold = getattr(ops, "sm_fold", False) and not getattr(ops, "fused_sm_den", False)
    lanes = _key_lanes(rt.dims, cfg, kc)
    pair = _pair(rt, cfg, kc)
    # SoftmaxCfg.gs_num: each round's scores ride the reciprocal's packed recursion (poly.goldschmidt_recip num=):
    # no final product, and between rounds' starts the state is one ciphertext, so a refresh can sit inside a round
    gs_num = bool(int(getattr(cfg, "gs_num", 0) or 0))
    if gs_num and not (ops.complex_payload and getattr(ops, "sm_cheb_gs", False)):
        raise ValueError("gs_num needs a complex payload and SM_CHEB_GS=1")
    rounds = list(_recip_rounds_ops(ops, cfg, kc))
    twice = round(-math.log2(float(getattr(cfg, "recip_mu", 1.0) or 1.0)))      # SoftmaxCfg.recip_mu: y times 1 / mu
    if twice and (gs_num or 2.0 ** -twice != cfg.recip_mu or not getattr(ops, "sm_cheb_gs", False)):
        raise ValueError("recip_mu: a power of two under SM_CHEB_GS=1, not with gs_num")
    for k, (alpha, beta, iters, scale, cheb) in enumerate(rounds):
        fold_num = gs_num and k >= _gs_num_first(cfg)      # SoftmaxCfg.gs_num_first: earlier rounds keep the product
        if k:
            y = im_cleanse(ops, y)
            if fold_num and _gs_num_refresh(ops, cfg):
                y = _num_refresh(ops, y, k - _gs_num_first(cfg))     # SoftmaxCfg.gs_num_refresh: before the round's square
            z = ops.square(y)
        if fold:
            s, sh = head_reduce_sum(rt, z, s0_expected=2.0 / (alpha * scale), periodic=sm_periodic(rt, kc),
                                    seed=0.5 * beta * scale * scale, seed_site=_seed_site(cfg, k), lanes=lanes,
                                    pair=pair)
            if beside and k == len(rounds) - 1:
                recip = goldschmidt_recip(ops, s, alpha, beta, iters, scale, Dh=sh, cheb=cheb, num=lambda ct, mu: rt.add_mask(
                    ct, ("tok0.h.num", mu), lambda: mu * real_head_half_mask(rt.dims)))
                for _ in range(twice):      # before P.V, not after it: the noise of its product and ladder weighs 1 / mu less
                    z = ops.add(z, z)
                return z, recip
            if fold_num:
                y = goldschmidt_recip(ops, s, alpha, beta, iters, scale, Dh=sh, cheb=cheb, num=z)
            else:
                y = ops.mult(z, goldschmidt_recip(ops, s, alpha, beta, iters, scale, Dh=sh, cheb=cheb))
        else:
            s = head_reduce_sum(rt, z, s0_expected=2.0 / (alpha * scale), periodic=sm_periodic(rt, kc), lanes=lanes,
                                pair=pair)
            if fold_num:
                y = goldschmidt_recip(ops, s, alpha, beta, iters, scale, cheb=cheb, num=z)
            else:
                y = ops.mult(z, goldschmidt_recip(ops, s, alpha, beta, iters, scale, cheb=cheb))
        for _ in range(twice):
            y = ops.add(y, y)
    return y


def _softmax_half(rt, z, half, cfg: SoftmaxCfg, kc: int, beside: bool = False):
    """SoftmaxCfg.half_first: 1 / S = q / (S q), q = 1 / S_h^2, the scores untouched. Returns as _softmax_recip.
    half_first 2: y = e^(s / 2) / S_h first, then y^2 over its own sum. The same quotient, but no sum of the full
    exponentials, which can be as small as the ciphertext's noise."""
    ops = rt.ops
    if not (cfg.shift_vec and cfg.exp_mask_fold and ops.complex_payload and getattr(ops, "sm_cheb_gs", False)
            and getattr(ops, "sm_fold", False)) or cfg.log2delta2 or cfg.gs_num:
        raise ValueError("half_first: a shifted softmax with exp_mask_fold and no refine round, SM_CHEB_GS=1, SM_FOLD=1")
    total = lambda x, k, beta: head_reduce_sum(rt, x, periodic=sm_periodic(rt, kc), seed=0.5 * beta, seed_site=_seed_site(cfg, k),
                                               lanes=_key_lanes(rt.dims, cfg, kc), pair=_pair(rt, cfg, kc))
    (a, b, n, _, cheb), (a2, b2, n2, _, cheb2) = _recip_rounds_ops(ops, cfg, kc)
    s, sh = total(half, 0, b)
    q = goldschmidt_recip(ops, s, a, b, n, Dh=sh, cheb=cheb)
    norm = cfg.half_first == 2
    for _ in range(round(-math.log2(cfg.half_mu)) + (round(math.log2(cfg.half_gain)) if norm else 0)):
        q = ops.add(q, q)
    if norm:
        z = im_cleanse(ops, ops.square(ops.mult(half, q)))
    else:
        q = ops.square(q)
    s, sh = total(z, 1, b2)
    mask = {"num": lambda ct, mu: rt.add_mask(ct, ("tok0.h.num", mu), lambda: mu * real_head_half_mask(rt.dims))} if beside else {}
    if norm:
        r = goldschmidt_recip(ops, s, a2, b2, n2, Dh=sh, cheb=cheb2, **mask)
    else:
        r = ops.mult(goldschmidt_recip(ops, ops.mult(s, q), a2, b2, n2, Dh=ops.mult(sh, q), cheb=cheb2, **mask), q)
    for _ in range(round(-math.log2(cfg.recip_mu))):
        z = ops.add(z, z)
    return (z, r) if beside else ops.mult(z, r)


def softmax_thor(rt, scores, cfg: SoftmaxCfg, kc: int, folded: bool = False, beside: bool = False):
    """cachemir_attention.cu; with SM_DEN_RECIP=1 the divisions are _softmax_recip's. `folded`: the scores come from a
    q.K^T scaled by sm_fold_affine's alpha (SM_FOLD), the exp's input map rides the score mask. `beside`:
    _softmax_recip's (SM_PV_BESIDE)."""
    ops = rt.ops
    if cfg.single_refresh:
        from .single_refresh import single_refresh
        return single_refresh(rt, scores, cfg, kc, folded, beside)
    z = _thor_exp(rt, scores, cfg, kc, folded)
    if cfg.half_first:
        return _softmax_half(rt, *z, cfg, kc, beside)
    if ops.sm_den_recip:
        return _softmax_recip(rt, z, cfg, kc, beside)
    if _pair(rt, cfg, kc):
        raise ValueError("pair_heads needs SM_DEN_RECIP=1")
    if getattr(ops, "sm_cheb_gs", False):
        raise ValueError("SM_CHEB_GS=1 needs SM_DEN_RECIP=1")
    s = head_reduce_sum(rt, z, s0_expected=2.0 / cfg.init_alpha, periodic=sm_periodic(rt, kc))
    F_init = ops.mult(s, -cfg.init_beta)
    F_init = ops.add(F_init, cfg.init_alpha)
    y = goldschmidt_inv_ndf(ops, z, s, F_init, first_iters(cfg, ops.sm_gs_first))
    for i in range(cfg.log2delta2):
        y = im_cleanse(ops, y)
        z = ops.square(y)
        z = ops.mult(z, 0.5 * math.sqrt(kc) * 0.25)
        r = cfg.kc_r(i, kc)
        s = head_reduce_sum(rt, z, s0_expected=2.0 / (cfg.refine_alpha[i] * math.sqrt(r)),
                            periodic=sm_periodic(rt, kc))
        sa, sb = math.sqrt(r), r
        F_init = ops.mult(s, -cfg.refine_beta[i] * sb)
        F_init = ops.add(F_init, cfg.refine_alpha[i] * sa)
        y = goldschmidt_inv_ndf(ops, z, s, F_init, int(cfg.per_step_refine_iters[i]))
    return y
