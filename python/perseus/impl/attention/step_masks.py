"""The masks an attention step uses, listed ahead of it so that they are encoded while the token before runs."""
from __future__ import annotations

from ..config import SoftmaxCfg
from ..layout import complex_vlane_mask, vlane_mask
from .caches import v_fold
from .diagonal import _KDIAG_FROM, _kdiag_mask_items, kdiag_at
from .head_pack import _hp, _hp_group_item
from .pair_heads import _pack_items, _pair
from .push import _v_items
from .reference import _ref_step_items
from .score_layout import _group_mask_item, _odd_mask_item, sm_periodic
from .softmax_masks import _fold_mask_items, _softmax_mask_items, sm_fold_affine


def complex_attention_step_masks(rt, cfg: SoftmaxCfg, kc: int, pos_in_group: int | None, buckets: int | None = None,
                                 fold: int | None = None):
    """The per-step masks of the cachemir_complex attention at cache count `kc`: the softmax
    masks, the even / odd group masks of the complete K buckets plus the pending groups',
    and the V pair masks of the push at `pos_in_group` (None: no push, a cache filled once). `buckets`: the cache's
    K buckets (default: a pushed cache's, kc // 2t; a filled cache pairs every group, impl.cross_attention). `fold`: the
    period the pushed cache sums its V buckets over (its v_fold; default: the switch's, caches.v_fold)."""
    d = rt.dims
    per = sm_periodic(rt, kc)
    affine = sm_fold_affine(rt, cfg)
    pair = _pair(rt, cfg, kc)
    hp = _hp(rt)
    items = (_softmax_mask_items(d, cfg, kc, per, affine, pair, hp) + _fold_mask_items(rt, cfg, kc)
             + _ref_step_items(d, cfg, kc, affine[0], pair))
    if cfg.single_refresh:
        from .single_refresh import active_items
        items = [items[0]] + active_items(d, cfg, kc, per)
    if hp:      # SM_HEAD_PACK: the packed groups' masks (the V masks are built at the push)
        Gp_ = -(-kc // (2 * d.t))
        for pg in range(Gp_):
            items.append(_hp_group_item(d, kc, pg, per, affine[0], False))
            if pg % 2 and pg < 2 * (kc // (4 * d.t)):
                items.append(_hp_group_item(d, kc, pg, per, affine[0], True))
        return items
    kd = kdiag_at(rt, kc)
    Nb = kc // (2 * d.t) if buckets is None else buckets
    if kd:
        items += _kdiag_mask_items(d, kd, (kc - 1) // d.t)
        if kc == _KDIAG_FROM + 1:
            ng = _KDIAG_FROM // d.t           # the buckets' groups (split by conjugation: halved), then a pending one
            items += [it for g in range(ng) for it in _kdiag_mask_items(d, kd, g, 0.5 if g < ng // 2 * 2 else 1.0)]
        Nb = 0
    G = (kc + d.t - 1) // d.t if not kd else 0
    for gc in range(Nb):
        ge, go = 2 * gc, 2 * gc + 1
        n = min(d.t, kc - ge * d.t)
        items.append(_group_mask_item(d, n, ge, per, affine[0]))
        if go * d.t < kc:
            n = min(d.t, kc - go * d.t)
            items.append(_odd_mask_item(d, n, go, affine[0], per))
    for g in range(2 * Nb, G):
        n = min(d.t, kc - g * d.t)
        it = _group_mask_item(d, n, g, per, affine[0])
        items += _pack_items(d, it) if pair else [it]
    if pos_in_group is None:
        return items
    rr = pos_in_group
    c = (kc - 1) // d.t                     # the push's v_count // t
    return items + _v_items(d, c, rr, getattr(rt.ops, "kv_lanes", False), v_fold(d) if fold is None else fold)


def attention_step_masks(rt, cfg: SoftmaxCfg, kc: int, pos_in_group: int):
    """The per-step masks the attention of a token at cache count `kc` (after its own push)
    uses: the score / active masks of the softmax, the q.K^T group masks and the V lane masks
    of the push at `pos_in_group` = v_count % t (cachemir_kv_cache.cu / cachemir_attention.cu;
    the C++ step_mask_walk_block)."""
    d = rt.dims
    per = sm_periodic(rt, kc)
    affine = sm_fold_affine(rt, cfg)
    items = _softmax_mask_items(d, cfg, kc, per, affine) + _fold_mask_items(rt, cfg, kc)
    n_groups = (kc + d.t - 1) // d.t
    for g in range(n_groups):
        num_tok = min(d.t, kc - g * d.t)
        items.append(_group_mask_item(d, num_tok, g, per, affine[0]))
    rr = pos_in_group
    if rt.ops.complex_payload:
        for i in range(d.d_head_real):
            items.append((("v.lane.c", i, rr), lambda i=i: complex_vlane_mask(d, i, rr)))
    else:
        for i in range(d.d_head_real):
            items.append((("v.lane", i, rr), lambda i=i: vlane_mask(d, i, rr, 0.5)))
    return items
