"""The softmax's divisions: the constants and seed masks of each reciprocal round, the per-head sum they divide by."""
from __future__ import annotations

import math

from .. import smcheb
from ..config import SoftmaxCfg
from ..layout import hrs_pos0
from ..poly import im_cleanse, rotsum, rotsum_neg
from .head_pack import _hp
from .pair_heads import _pair_item
from .score_layout import _general, _gp_out, _gp_scope


def _recip_rounds(cfg: SoftmaxCfg, kc: int, lean: bool):
    """(alpha, beta, iters, scale) of each reciprocal round of _softmax_recip (`lean`: SM_GS_FIRST's first count)."""
    c = 0.5 * math.sqrt(kc) * 0.25
    rounds = [(cfg.init_alpha, cfg.init_beta, first_iters(cfg, lean), 1.0)]
    for i in range(cfg.log2delta2):
        r = cfg.kc_r(i, kc)
        rounds.append((cfg.refine_alpha[i] * math.sqrt(r), cfg.refine_beta[i] * r,
                       int(cfg.per_step_refine_iters[i]), c))
    return rounds


def _recip_rounds_ops(ops, cfg: SoftmaxCfg, kc: int):
    """(alpha, beta, iters, scale, cheb) of each reciprocal round under the session's switches: SM_CHEB_GS=1 takes the
    Chebyshev-scaled rounds of impl smcheb (cheb = (kappas, mu)), else _recip_rounds with cheb None."""
    if getattr(ops, "sm_cheb_gs", False):
        return smcheb.rounds(cfg, kc)
    return [r + (None,) for r in _recip_rounds(cfg, kc, getattr(ops, "sm_gs_first", False))]


def _seed_site(cfg: SoftmaxCfg, rnd: int) -> str:
    """The staging site of a reciprocal round's seed mask: one per (round, layer config), so a per-token seed is
    encoded only at the level its own block's round runs at (a shared site accumulates every block's level)."""
    tag = abs(hash((cfg.init_alpha, cfg.init_beta, tuple(cfg.refine_alpha), tuple(cfg.refine_beta)))) % 10 ** 8
    return f"hrs.seed{rnd}.{tag}"


def _hrs_seed_item(d, seed: float, site: str):
    return (site, seed), lambda: seed * hrs_pos0(d)


def _hrs_pack_item(d, seed: float, site: str, scale: float = 1.0):
    """SM_HRS_PACK: both head-sum masks on one ciphertext, the sum on the real part and seed * the sum on the
    imaginary part, halved so that z + conj(z) and i (conj(z) - z) return them unscaled. `scale`: the mask times it
    (0.5 on SM_HRS_CLEANSE's 2 Re input)."""
    key = (site + ".pk", seed) if scale == 1.0 else (site + ".pk", seed, scale)
    return key, lambda: scale * (0.5 + 0.5j * seed) * hrs_pos0(d)


def fold_sm_prescale(copies: float, s0_expected: float) -> float:
    """nonlinear.h fold_sm_prescale_for: land the folded denominator near 0.3 of the
    bootstrap's range; never amplifies."""
    if not (s0_expected > 0.0) or not math.isfinite(s0_expected) or copies <= 0.0:
        return 1.0
    return max(1e-6, min(1.0, 0.3 * copies / s0_expected))


def head_reduce_sum(rt, x, s0_expected: float = 0.0, periodic: bool = False, seed: float | None = None,
                    seed_site: str = "hrs.seed", lanes: int = 0, pair: bool = False):
    """cachemir_attention.cu: per-head total broadcast over the head's t slots and
    over the lane copies. With FUSED_SM_DEN the lane-copy ladder stops at the sparse slot
    count and a fold bootstrap finishes it (the denominator comes out refreshed);
    `s0_expected` sizes the fold's prescale. `periodic`: x is already tH-periodic (SM_PERIODIC), every lane copy
    holds the sum after the head ladder. `seed`: also return seed * the sum, from a second position mask on the same
    head ladder (SM_FOLD: the reciprocal's seed slope rides the mask instead of a ciphertext x constant product).
    SM_PERIODIC=2 past one group: the Gp groups' partial sums are added first (the rotations commute with the
    tH-periodic mask and the replicate), so the head ladder's named ops, and the refreshes a token-0 plan pins on
    them, hold the full tH-periodic sum at every cache length. Added after the ladder, those refreshes landed on the
    partial sums, which repeat only every Gp tH slots: the sparse refresh returned them wrong (Llama past 256 keys)."""
    ops, d = rt.ops, rt.dims
    lanes = lanes if (lanes and periodic == 1) else d.t   # `lanes`: the keys' window (_key_lanes)
    # `pair` (_pair): x is in the paired layout (tH/2-periodic, a head per t/2-lane half block): the head ladder and the
    # replicate run over the half block as they do over the key window, the position masks are the paired ones
    pi = (lambda it: _pair_item(d, it)) if pair else (lambda it: it)
    if pair and (periodic != 1 or 2 * lanes != d.t):
        raise ValueError("pair_heads: the head sum needs tH-periodic scores on a t/2-lane key window")
    per_t = getattr(rt, "gq_merge", 1) * d.tH // (2 if pair else 1)
    if periodic and _general(rt):
        with _gp_scope(rt, periodic):
            if periodic > 1:
                x = ops.tag_reduce(rotsum(ops, x, d.tH, int(periodic) * d.tH), d.tH)
    if periodic and _hp(rt):
        # SM_HEAD_PACK: the head's two halves added (tH-periodic: both halves then hold the head's sum)
        x = ops.add(x, ops.rotate(x, _hp(rt)))
    out = rotsum(ops, x, 1, lanes)
    if seed is not None and getattr(ops, "hrs_pack", False) and ops.complex_payload:
        if ops.fused_sm_den:
            raise ValueError("SM_FOLD=1 does not combine with FUSED_SM_DEN=1")
        # SM_HRS_PACK: one replicate ladder for both sums (the input is real), split by one conjugation
        if getattr(ops, "hrs_cleanse", False):
            # SM_HRS_CLEANSE: the seed lane holds seed * sum, ~1e-5 of the sum on the Llama decode's rounds; the
            # imaginary noise of a refresh planned after the caller's im_cleanse (the exponentials' or a round's
            # square, at the refresh's precision) swamps it (the Goldschmidt seed returns garbage). 2 Re of the input
            # here, the mask halved; the sub-step `hrs` (FORBID_STEPS .hrs) keeps refreshes off the pack until the
            # split (a refresh of either split output is relative to its own value)
            with rt.step("hrs"):
                z = rotsum_neg(ops, rt.mult_mask(im_cleanse(ops, out), *pi(_hrs_pack_item(d, seed, seed_site, 0.5))), lanes)
                cz = ops.conjugate(z)
            h = ops.mult_i(ops.sub(cz, z))
            out = ops.add(z, cz)
        else:
            z = rotsum_neg(ops, rt.mult_mask(out, *pi(_hrs_pack_item(d, seed, seed_site))), lanes)
            cz = ops.conjugate(z)
            h = ops.mult_i(ops.sub(cz, z))
            out = ops.add(z, cz)
    else:
        if seed is not None:
            tot = out
        out = rt.mult_mask(out, *pi(("hrs.pos0", lambda: hrs_pos0(d))))
        out = rotsum_neg(ops, out, lanes)
        if seed is not None:
            if ops.fused_sm_den:
                raise ValueError("SM_FOLD=1 does not combine with FUSED_SM_DEN=1")
            h = rotsum_neg(ops, rt.mult_mask(tot, *pi(_hrs_seed_item(d, seed, seed_site))), lanes)
    if seed is not None:
        if not periodic:
            h = rotsum(ops, h, d.tH, d.N)
        elif _general(rt):
            h = _gp_out(rt, h)
        h = ops.tag_reduce(h, per_t)
    if periodic:
        if ops.fused_sm_den:
            raise ValueError("SM_PERIODIC=1 does not combine with FUSED_SM_DEN=1")
        if _general(rt):     # the groups' partial sums were added before the head ladder
            out = _gp_out(rt, out)
    elif ops.fused_sm_den:
        s_eff = ops.fold_slots_for(d.tH)
        if s_eff > d.tH:
            out = rotsum(ops, out, d.tH, s_eff)
        p = fold_sm_prescale(d.N / s_eff, s0_expected)
        ops.fold_bootstrap(out, s_eff, 1, p)
    else:
        out = rotsum(ops, out, d.tH, d.N)
    # tH-periodic (G tH for merged GQA scores; tH/2 paired)
    out = ops.tag_reduce(out, per_t)
    return out if seed is None else (out, h)


def first_iters(cfg: SoftmaxCfg, lean: bool) -> int:
    """The first division's Goldschmidt count: the refine rounds renormalize after it, so
    SM_GS_FIRST runs it at the config's gs_iters_first when there is one."""
    return cfg.gs_iters_first if lean and cfg.gs_iters_first else cfg.gs_iters_scaled
