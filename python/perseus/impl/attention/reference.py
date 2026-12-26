"""Reference-key centring of the scores (SoftmaxCfg.ref_keys), on the K side or after a score map."""
from __future__ import annotations

import math

import numpy as np

from ..config import REF_PREV, REF_SELF, REF_SINK, SoftmaxCfg, ref_key
from ..layout import active_mask, pair_pos, pair_tx, real_head_half_mask, real_head_tok0_mask, score_mask
from ..poly import im_cleanse, rotsum, rotsum_neg
from .head_pack import _hp, _hp_slots
from .pair_heads import _pack, _pack_items
from .score_layout import _gp_out, _gp_scope, _group_mask_item, sm_periodic

# The exp runs on u - U, u = s - s_r(h): every head's scores minus its reference key's, so the exponentials stay <= 1
# and the reference's own term keeps the head sum >= exp(-U / delta2) (the config's clip range is in u). Key 0 comes
# off on the K side: every key is pushed minus key 0 (k_ref, held from the first token), so q.K^T returns s_j - s_0
# and the empty key slots stay 0. The heads centred on their own key (REF_SELF) or the one before (REF_PREV) then
# subtract (s_r - s_0): a selector at the group mask's level picks it (no level more), a prev head's moved one slot
# up, and a forward ladder copies it down over ref_window slots. Below the head's first key they land on key slots
# kc + t - ref_window .. t - 1 of the head before, empty for every query of at most ref_window keys; the score mask
# gives those the active constant, so they carry the head's (s_0 - s_r), a value of the u range, and the active mask
# zeroes them after the exp. A config whose every head is centred on key 0 needs no broadcast: the K side alone
# centres every bucket and group, so it holds at any cache length up to its ref_window (the 512-key decodes).

def _ref_sink_only(cfg: SoftmaxCfg) -> bool:
    return all(r == REF_SINK for r in cfg.ref_keys)


def _ref_limit(d, cfg: SoftmaxCfg) -> int:
    return cfg.ref_window if _ref_sink_only(cfg) else min(cfg.ref_window, d.t)


def _ref_covers(d, cfg: SoftmaxCfg, kc: int) -> bool:
    return 0 < kc <= _ref_limit(d, cfg)


def _ref_check(d, cfg: SoftmaxCfg, kc: int):
    """A centred config holds for at most ref_window keys (its U and bands are fitted to them): a longer cache takes
    another plan. Only the computation checks; the masks staged one step ahead of the last token are never read."""
    if not _ref_covers(d, cfg, kc):
        raise ValueError(f"reference-key centring covers 1..{_ref_limit(d, cfg)} keys, not {kc}")


def sink_only(cfg, where: str, shift: bool = False):
    """A path whose keys come off key 0 on the K side (the CCMM prefill's BOS key) takes a config centred on key 0;
    the self / previous-key references stay the complex-packed decode's. `shift`: the path takes SoftmaxCfg.shift_vec."""
    if getattr(cfg, "shift_vec", ()) and not shift:
        raise ValueError(f"{where}: a shifted softmax needs the complex-packed decode")
    if getattr(cfg, "half_first", 0) and where != "attention_paged":
        raise ValueError(f"{where}: half_first runs on the paged CCMM prefill and the complex-packed decode")
    if getattr(cfg, "ref_keys", ()) and not _ref_sink_only(cfg):
        raise ValueError(f"{where}: reference-key centring on the self / previous key needs the complex-packed decode")


def uncentred_only(cfg, where: str):
    """The softmax paths that do not centre (all but the complex-packed decode's complex_qkt) refuse a centred config:
    its exp domain and bands are in centred units."""
    if getattr(cfg, "ref_keys", ()) or getattr(cfg, "shift_vec", ()):
        raise ValueError(f"{where}: reference-key centring needs the complex-packed decode (complex_qkt)")


def _ref_heads(d, cfg: SoftmaxCfg, kind: int):
    return [h for h in range(d.H_real) if cfg.ref_keys[h] == kind]


def _ref_top(cfg: SoftmaxCfg, kind: int, kc: int) -> int:
    """The key slot a self / prev head's reference sits at once the selectors are summed (prev: one slot up)."""
    return ref_key(kind, kc) + (1 if kind == REF_PREV else 0)


def _ref_score_mask(d, cfg: SoftmaxCfg, kc: int, mean: float, per):
    _ref_check(d, cfg, kc)
    out = score_mask(d, cfg.clip_lo, mean, kc, periodic=per)
    blk = np.arange(0, d.N, d.tH)
    for kind in (REF_SELF, REF_PREV):
        for h in _ref_heads(d, cfg, kind):
            top = h * d.t + _ref_top(cfg, kind, kc)
            for j in range(cfg.ref_window):
                out[(blk + (top - j) % d.tH)] = -mean
    return out


def _ref_score_mask_pair(d, cfg: SoftmaxCfg, kc: int):
    """_ref_score_mask in the paired layout: the forward ladder copies a reference down over ref_window slots of the
    paired period, spilling onto key slots kc.. of the half block before (empty: their score takes the active
    constant, the active mask zeroes them after the exp)."""
    _ref_check(d, cfg, kc)
    mean = (cfg.clip_hi + cfg.clip_lo) / 2.0
    out = pair_tx(d, score_mask(d, cfg.clip_lo, mean, kc, periodic=1))
    P = d.tH // 2
    blk = np.arange(0, d.N, P)
    for kind in (REF_SELF, REF_PREV):
        for h in _ref_heads(d, cfg, kind):
            top = pair_pos(d, h, _ref_top(cfg, kind, kc))
            for j in range(cfg.ref_window):
                out[blk + (top - j) % P] = -mean
    return out


def _ref_push_item(d, kc: int, half: bool = False):
    """The K push's copy of key 0 into k_ref: the push mask at the first token, zero after (`half`: the push without
    KV_LANES, whose K arrives doubled)."""
    if kc == 1:
        if half:
            return ("kpush.ref0h", 1), lambda: real_head_half_mask(d)
        return ("kpush.ref0", 1), lambda: real_head_tok0_mask(d)
    return ("kpush.ref0" + ("h" if half else ""), 0), lambda: np.zeros(d.N)


def _ref_push(rt, kv, raw, K, half: bool = False):
    """K minus key 0 for a centred cache, kv.k_ref collecting key 0 from `raw` (the push's unmasked K) at the first
    token."""
    ops = rt.ops
    r = rt.mult_mask(raw, *_ref_push_item(rt.dims, kv.k_count + 1, half))
    if kv.k_count == 0:
        kv.k_ref = ops.copy(r)
    else:
        ops.inplace_add(kv.k_ref, r)
    return ops.sub(K, kv.k_ref)


def _ref_sel_item(d, cfg: SoftmaxCfg, kc: int, kind: int, scale: float):
    """The selector of the `kind` heads' reference slot, at the group mask's value (periodic scores)."""
    heads = tuple(_ref_heads(d, cfg, kind))
    def build():
        out = np.zeros(d.tH)
        out[[h * d.t + ref_key(kind, kc) for h in heads]] = scale * 0.5 / math.sqrt(d.d_head_real)
        return np.tile(out, d.N // d.tH)
    return ("qkt.ref", kind, kc, heads, scale), build


def _ref_broadcast(rt, result, cfg: SoftmaxCfg, kc: int, scale: float):
    """(s_r - s_0) of the self / prev heads over their key slots (None when every head is centred on key 0).
    `result` a dict {k: rotate(raw, k)}: the paired layout (the selectors packed)."""
    ops, d = rt.ops, rt.dims
    x = None
    for kind in (REF_SELF, REF_PREV):
        if not _ref_heads(d, cfg, kind):
            continue
        item = _ref_sel_item(d, cfg, kc, kind, scale)
        sel = _pack(rt, result, item) if isinstance(result, dict) else rt.mult_mask(result, *item)
        if kind == REF_PREV:
            sel = ops.rotate(sel, -1)
        x = sel if x is None else ops.add(x, sel)
    return None if x is None else rotsum(ops, x, 1, cfg.ref_window)


def _ref_step_items(d, cfg: SoftmaxCfg, kc: int, scale: float, pair: bool = False):
    if not cfg.ref_keys or not _ref_covers(d, cfg, kc):
        return []
    items = [_ref_push_item(d, kc)]
    for kind in (REF_SELF, REF_PREV):
        if _ref_heads(d, cfg, kind):
            it = _ref_sel_item(d, cfg, kc, kind, scale)
            items += _pack_items(d, it) if pair else [it]
    return items


# ── centring on key 0 after a score map (Gemma-2's logit soft-cap) ──
# A score map f that is not shift-invariant (cap tanh(s / cap)) leaves the K-side centring (s_j - s_0 from K minus key 0)
# unusable: the softmax needs f(s_j) - f(s_0). The scores stay raw, complex_qkt hands key 0's score s_0 of every head
# alone (its selector rides group 0's mask), a ladder copies it over the head's t lanes and the Gp blocks of the
# scores' period, and f runs on that copy with the active mask riding its series (poly.eval_chebyshev_masked): f(s_0)
# on every active slot, 0 elsewhere, at the level of f(s). Their difference is the centred score; the empty slots
# keep f(0) = 0 (an odd map, unshifted) as under the K-side centring. Rotations only past the map's own depth.

def _map_in_scale(score_map, alpha: float) -> float:
    """The scale the q.K^T group masks give the scores: a score map's own input scale (block.softcap_map.in_scale: its
    series' interval folded in, no affine level), else the SM_FOLD alpha."""
    f = getattr(score_map, "in_scale", None)
    return alpha if f is None else f(alpha)


def _centre_mask_item(d, kc: int, per: int, s: float, hp: int = 0):
    if hp:
        return ("sm.ref0.act.hp", kc, int(per), s), lambda: s * _hp_slots(d, kc, per)
    return ("sm.ref0.act", kc, int(per), s), lambda: s * (2.0 * kc) * active_mask(d, kc, periodic=per)


def _ref0_score(rt, q, k0, kc: int, scale: float, key):
    """Key 0's scores alone (each head's, on group 0's lane 0, at the group mask's value, as complex_qkt places them):
    the prepared query (qkt_query) times key 0's K, which is public (the BOS: `k0`, its slot vector as the cache holds
    it, named `key`), summed over each head's features like a K group's product. Its own step: the q.K^T step's names
    are the cache's shape, so nothing outside it may read them; these ops are the same at every position."""
    ops, d = rt.ops, rt.dims
    per = sm_periodic(rt, kc)
    x = rt.mult_mask(q, key, lambda: np.asarray(k0))
    x = ops.tag_reduce(rotsum(ops, x, d.tH, d.N), d.tH)
    return im_cleanse(ops, rt.mult_mask(x, *_group_mask_item(d, 1, 0, per, scale)))


def _centre_mapped(rt, mapped, r0, score_map, affine, kc: int):
    """f(s) - f(s_0) on the active slots, f(s) on the others (`mapped` = f(s), `r0` = key 0's scores alone
    (_ref0_score), `score_map` = f under the SM_FOLD `affine`)."""
    ops, d = rt.ops, rt.dims
    per = sm_periodic(rt, kc)
    if not per:
        raise ValueError("centring after a score map needs tH-periodic scores (SM_PERIODIC)")
    b = rotsum_neg(ops, r0, d.t)                       # lane 0 over the head's t lanes
    with _gp_scope(rt, per):                           # block 0 over the Gp blocks of the period (left rotations)
        b = rotsum(ops, b, d.tH, per * d.tH) if per > 1 else ops.add(b, 0.0)
    b = _gp_out(rt, b)                                 # every Gp: the same ops outside the sub-step
    hp = _hp(rt)
    if hp:
        b = ops.add(b, ops.rotate(b, d.N - hp))        # SM_HEAD_PACK: key 0's score on the upper half too
    mask = lambda ct, s: rt.mult_mask(ct, *_centre_mask_item(d, kc, per, s, hp))
    add_mask = lambda ct, s: rt.add_mask(ct, *_centre_mask_item(d, kc, per, s, hp))
    ref = score_map(rt, b, *affine, mask=(mask, add_mask))
    return ops.sub(mapped, ref)
