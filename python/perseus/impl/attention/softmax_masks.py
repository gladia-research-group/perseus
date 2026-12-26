"""The softmax's per-step masks: score and active masks, the exp's affine map folded into them (SM_FOLD), the seeds'."""
from __future__ import annotations

import math

import numpy as np

from ..config import SoftmaxCfg
from ..layout import active_mask, score_mask
from ..poly import cheb_mask_scales, cheb_mask_scales_terms
from .head_pack import _hp_slots
from .pair_heads import _pair, _pair_item
from .reciprocal import _hrs_pack_item, _hrs_seed_item, _recip_rounds_ops, _seed_site
from .reference import _ref_covers, _ref_score_mask, _ref_score_mask_pair, _ref_sink_only


def sm_fold_affine(rt, cfg: SoftmaxCfg):
    """(alpha, beta) of the exp's Chebyshev input map y = alpha x - beta when SM_FOLD=1 folds it into the q.K^T
    group masks (alpha) and the score mask (alpha mask - beta); (1, 0) otherwise."""
    if not getattr(rt.ops, "sm_fold", False):
        return 1.0, 0.0
    sf = 2.0 ** (-cfg.log2delta1 - cfg.log2delta2)
    a, b = cfg.cheb_a / sf, cfg.cheb_b / sf
    return 2.0 / (b - a), (a + b) / (b - a)


def _fold_mask_items(rt, cfg: SoftmaxCfg, kc: int):
    """The per-step masks SM_FOLD adds: one seed-scaled head-sum mask per reciprocal round."""
    if not (getattr(rt.ops, "sm_fold", False) and getattr(rt.ops, "sm_den_recip", False)
            and not getattr(rt.ops, "fused_sm_den", False)):
        return []
    item = _hrs_pack_item if getattr(rt.ops, "hrs_pack", False) else _hrs_seed_item
    items = [item(rt.dims, 0.5 * beta * scale * scale, _seed_site(cfg, k))
             for k, (_a, beta, _i, scale, _c) in enumerate(_recip_rounds_ops(rt.ops, cfg, kc))]
    return [_pair_item(rt.dims, i) for i in items] if _pair(rt, cfg, kc) else items


def _softmax_mask_items(d, cfg: SoftmaxCfg, kc: int, per: int, affine=(1.0, 0.0), pair: bool = False, hp: int = 0):
    if cfg.shift_vec:
        if hp:
            raise ValueError("SM_HEAD_PACK: no shifted softmax")
        return _shift_mask_items(d, cfg, kc, per, affine, pair)
    if hp:       # SM_HEAD_PACK: the score / active masks on the packed layout's active slots (0.5 / kc: the head's count)
        if pair or (cfg.ref_keys and _ref_covers(d, cfg, kc) and not _ref_sink_only(cfg)):
            raise ValueError("SM_HEAD_PACK: no paired heads, no self / previous-key centring")
        mean = (cfg.clip_hi + cfg.clip_lo) / 2.0
        al, be = affine
        act = lambda: _hp_slots(d, kc, per)
        score = (("sm.score.hp", cfg.clip_lo, mean, kc, int(per), al, be),
                 lambda: al * np.where(act() > 0, -mean, cfg.clip_lo - mean) - be)
        if not cfg.exp_mask_fold:
            return [score, (("sm.active.hp", kc, int(per)), lambda: (0.5 / kc) * act())]
        p = 2 ** cfg.log2delta1
        return [score] + [(("sm.activef.hp", kc, int(per), p, sc), lambda sc=sc: sc * (0.5 / kc) ** (1.0 / p) * act())
                          for sc in _exp_fold_scales(cfg)]
    if pair:
        # the paired layout: every item transformed, but the centred score mask, whose broadcast spill lands where
        # the paired ladder puts it (_ref_score_mask_pair)
        items = [_pair_item(d, i) for i in _softmax_mask_items(d, cfg, kc, per, affine)]
        if cfg.ref_keys and _ref_covers(d, cfg, kc):
            al, be = affine
            items[0] = (items[0][0][:-1] + ("pairref",), lambda: al * _ref_score_mask_pair(d, cfg, kc) - be)
        return items
    mean = (cfg.clip_hi + cfg.clip_lo) / 2.0
    sfx = (".p" if per == 1 else f".p{int(per)}") if per else ""
    al, be = affine
    if cfg.ref_keys and _ref_covers(d, cfg, kc):
        # the centred scores: the reference broadcast's spill slots take the active slots' constant too
        refs = "".join(str(r) for r in cfg.ref_keys)
        build = lambda: al * _ref_score_mask(d, cfg, kc, mean, per) - be
        score = (("sm.score.ref" + sfx, cfg.clip_lo, mean, kc, refs, cfg.ref_window, "affine", al, be), build)
    elif (al, be) == (1.0, 0.0):
        score = (("sm.score" + sfx, cfg.clip_lo, mean, kc), lambda: score_mask(d, cfg.clip_lo, mean, kc, periodic=per))
    else:
        score = (("sm.score" + sfx, cfg.clip_lo, mean, kc, "affine", al, be),
                 lambda: al * score_mask(d, cfg.clip_lo, mean, kc, periodic=per) - be)
    if not cfg.exp_mask_fold:
        return [score, (("sm.active" + sfx, kc), lambda: active_mask(d, kc, periodic=per))]
    # exp_mask_fold: the active mask's p-th root (p = 2^log2delta1, the exp's squarings) on the Chebyshev's giants and
    # last leaf, one item per scale cheb_mask_scales gives (a constant quotient rides its giant's mask)
    p = 2 ** cfg.log2delta1
    return [score] + [(("sm.activef" + sfx, kc, p, sc), lambda sc=sc: sc * active_mask(d, kc, periodic=per) ** (1.0 / p))
                      for sc in _exp_fold_scales(cfg)]


def _shift_mask_items(d, cfg: SoftmaxCfg, kc: int, per: int, affine, pair: bool = False):
    """The masks of a shifted softmax (SoftmaxCfg.shift_vec): every head's own constant b_h + g_h ln kc comes off its
    active slots with the score mask, and the active mask is 1/2 (2 Re's half; no 1 / kc: the bands are the row sum's)."""
    al, be = affine
    mean = (cfg.clip_hi + cfg.clip_lo) / 2.0
    c = np.zeros(d.H)
    c[:d.H_real] = np.asarray(cfg.shift_bias) + np.asarray(cfg.shift_lnkc or [0.0] * d.H_real) * math.log(kc)
    tag = "%08x" % (hash((cfg.shift_bias, cfg.shift_lnkc)) & 0xffffffff)
    per_head = lambda: c[(np.arange(d.N) % d.tH) // d.t]
    act = lambda: 2.0 * kc * active_mask(d, kc, periodic=per)
    items = [(("sm.score.sh", cfg.clip_lo, mean, kc, int(per), tag, al, be),
              lambda: al * np.where(act() > 0, -mean - per_head(), 0.0) - be)]    # empty slots: mid-domain, masked after
    if not cfg.exp_mask_fold:
        items.append((("sm.active.sh", kc, int(per)), lambda: 0.5 * act()))
    else:
        p = 2 ** cfg.log2delta1
        items += [(("sm.activef.sh", kc, int(per), p, sc), lambda sc=sc: sc * 0.5 ** (1.0 / p) * act())
                  for sc in _exp_fold_scales(cfg)]
    return [_pair_item(d, i) for i in items] if pair else items


def _exp_fold_scales(cfg: SoftmaxCfg):
    """exp_mask_fold 1: the masked series' scales; 2: also the leaves that take the mask term by term (their
    coefficients, added or multiplied: poly leaf_terms="budget"), so a series with no leaf slack keeps its depth."""
    if cfg.exp_mask_fold == 2:
        return cheb_mask_scales_terms(cfg.cheb_coeffs)
    return cheb_mask_scales(cfg.cheb_coeffs)
