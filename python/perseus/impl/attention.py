"""Decode attention from primitives: the K/V cache pushes
(src/packing/cachemir/cachemir_kv_cache.cu), q.K^T, the THOR softmax with its head-wise
reductions and P.V (src/algorithms/attention/cachemir/cachemir_attention.cu), and the MHA
sublayer order with its bootstrap hints (src/model/mha.cu)."""
from __future__ import annotations

import contextlib
import math
import os
import re

import numpy as np

from .config import REF_PREV, REF_SELF, REF_SINK, SoftmaxCfg, ref_key
from .layout import Dims
from .layout import (active_mask, complex_vlane_mask, hrs_pos0, pair_offsets, pair_pack_mask, pair_pos, pair_tx,
                     qkt_complex_odd_mask, qkt_group_mask, real_head_half_mask, real_head_tok0_mask,
                     rearrange_qkv_biases, score_mask,
                     stride_mask, vlane_mask, vpair_mask_complex)
from .linear import linear, linear_multi
from . import kv_homes, smcheb
from .poly import (cheb_mask_scales, cheb_mask_scales_terms, eval_chebyshev, eval_chebyshev_masked, goldschmidt_inv_ndf,
                   goldschmidt_recip, im_cleanse, rotsum, rotsum_neg)


# ── head-half pack (SM_HEAD_PACK=1; Gemma-2-2B: 8 heads in 16 head slots) ──
# K group c of the cache sits on the head slots of half c % 2 (heads h + (c % 2) H_real), packed group c // 2: the K / V
# cache ciphertexts and the scores hold two groups where they held one, so q.K^T, the score refreshes and P.V run on
# half the groups. The upper half is a virtual head h + H_real of real head h over the odd groups: the halves share
# the head sums (one rotation adds them), the key-0 reference (one rotation copies it up) and the output (one rotation
# folds it down). The query is copied onto the upper half once.

def _hp(rt) -> int:
    """The upper half's slot shift (H_real t) under SM_HEAD_PACK=1 with the model's heads in at most half the head
    slots; 0 otherwise."""
    d = rt.dims
    if os.environ.get("SM_HEAD_PACK", "0") in ("", "0") or not (0 < d.H_real and 2 * d.H_real <= d.H):
        return 0
    return d.H_real * d.t


def _hp_counts(d, kc: int):
    """(keys of the even groups, keys of the odd groups) at kc keys: the halves' key counts (each a prefix of its
    half's packed groups)."""
    t = d.t
    G = -(-kc // t) if kc > 0 else 0
    return (sum(min(t, kc - g * t) for g in range(0, G, 2)), sum(min(t, kc - g * t) for g in range(1, G, 2)))


def _hp_slots(d, kc: int, per):
    """The packed layout's active slots at kc keys (both halves, the Gp period tiled), as a 0/1 vector."""
    from .layout import _tile_tH
    ka, kb = _hp_counts(d, kc)
    out = np.zeros(d.N)
    lane = np.arange(d.t)
    for half, k in ((0, ka), (1, kb)):
        for pg in range(-(-k // d.t)):
            n = min(d.t, k - pg * d.t)
            for h in range(d.H_real):
                out[pg * d.tH + (h + half * d.H_real) * d.t + lane[:n]] = 1.0
    return _tile_tH(d, out, per)


def _hp_group_item(d, kc: int, pg: int, per: int, scale: float, odd: bool):
    """complex_qkt's mask of packed group pg (groups 2 pg on the lower half, 2 pg + 1 on the upper) at kc keys: the even
    / odd group mask of each half on its own head slots, the odd one on the negative imaginary axis."""
    sh = d.H_real * d.t
    na, nb = (max(0, min(d.t, kc - (2 * pg + j) * d.t)) for j in (0, 1))
    key = ("qkt.gmask.hp", na, nb, pg, int(per), odd) + (() if scale == 1.0 else ("x", scale))

    def build():
        m = qkt_group_mask(d, na, pg, periodic=per) + np.roll(qkt_group_mask(d, nb, pg, periodic=per), sh)
        return scale * (-1j * m if odd else m)
    return key, build


def sm_periodic(rt, kc: int) -> int:
    """The scores' period in tH blocks, Gp (0: not periodic). SM_PERIODIC=1 while every cached token fits one group
    (kc <= t): q.K^T keeps the score of (h, tok) in every tH block instead of block 0 only, so the THOR softmax and
    its head sums run on tH-periodic ciphertexts (their refreshes route sparse, the head sum needs no lane-copy
    ladder) and P.V is one product with the summed V. SM_PERIODIC=2 carries this past one group: group g's scores sit
    in every block b with b % Gp == g, Gp the power of two >= the group count."""
    ops, d = rt.ops, rt.dims
    if not getattr(ops, "sm_periodic", False) or getattr(ops, "fused_sm_den", False):
        return 0                                     # FUSED_SM_DEN=1 keeps its block-0 ladder + fold
    if _hp(rt):
        kc = _hp_counts(d, kc)[0]                    # the packed groups: the even half's count
    if kc <= d.t:
        return 1
    if getattr(ops, "sm_periodic_general", False):
        gp = 1 << ((kc + d.t - 1) // d.t - 1).bit_length()
        return gp if gp * d.tH <= d.N else 0
    return 0


def _general(rt) -> bool:
    return bool(getattr(rt.ops, "sm_periodic_general", False))


def _key_lanes(d, cfg, kc: int) -> int:
    """The lanes the attention's lane ladders cover at kc keys: cfg.key_lanes (a power of two below t) while every key
    fits it (the keys sit on lanes 0..kc-1 and every other lane of the scores, z and P is zero, so a shorter window
    sums the same), else t. Only on tH-periodic scores of one group (sm_periodic 1: SM_PERIODIC=1, or SM_PERIODIC=2 while
    Gp is 1, the same layout), so on a 512-token config the levers act at the first key_lanes positions only."""
    w = int(getattr(cfg, "key_lanes", 0) or 0) if cfg is not None else 0
    if w and w < d.t and (w & (w - 1)) == 0 and 0 < kc <= w:
        return w
    return d.t


def _pair(rt, cfg, kc: int) -> bool:
    """SoftmaxCfg.pair_heads at kc keys: the key window is t/2 lanes (_key_lanes) on tH-periodic scores of one group
    (SM_PERIODIC=1), so two heads share a t-lane block (layout.pair_src) and the softmax runs tH/2-periodic. complex_qkt
    packs its scores into that layout (no level: the pack's selectors ride the group mask), the softmax's masks are
    the paired ones, and complex_softmax_v pairs the summed V the same way and unpacks its output to the tok0 slots."""
    if cfg is None or not int(getattr(cfg, "pair_heads", 0) or 0) or getattr(rt, "gq_merge", 1) > 1:
        return False
    if getattr(cfg, "shift_quad", ()):          # the query's quadratic form is a tH-layout value
        return False
    d = rt.dims
    return sm_periodic(rt, kc) == 1 and d.H % 2 == 0 and 2 * _key_lanes(d, cfg, kc) == d.t


def _pair_item(d, item):
    """A tH-layout mask item in the paired layout."""
    key, build = item
    return (key + ("pair",) if isinstance(key, tuple) else (key, "pair")), lambda: pair_tx(d, build())


def _pack_items(d, item):
    """The pack terms of a tH-layout mask item applied to a tH-periodic ciphertext: one per pair_offsets step."""
    key, build = item
    base = key if isinstance(key, tuple) else (key,)
    return [(base + ("pk", k), lambda k=k: pair_pack_mask(d, build(), k)) for k in pair_offsets(d)]


def _pack(rt, rots, item):
    """sum_k pack_k(mask) * rotate(x, k) over rots = {k: rotate(x, k)}: x times the mask, in the paired layout."""
    items = _pack_items(rt.dims, item)
    ks = list(pair_offsets(rt.dims))
    return rt.mult_mask_sum([rots[k] for k in ks], [i[0] for i in items], [i[1] for i in items])


def _pack_rots(rt, x):
    """{k: rotate(x, k)} for the pack's steps (one hoisted decomposition)."""
    ks = [k for k in pair_offsets(rt.dims) if k]
    out = dict(zip(ks, rt.ops.rotate_many(x, ks)))
    out[0] = x
    return out


def _gp_scope(rt, per: int):
    """SM_PERIODIC=2: the ops whose count depends on Gp run in a sub-step keyed by it, so every name a plan pins is
    the same at every cache length (one token-0 plan binds throughout; plan with FORBID_STEPS .gp)."""
    return rt.step("gp", shape=f"p{int(per)}")


def _gp_out(rt, x):
    """The sub-step's result named in the enclosing step (an identity add)."""
    return rt.ops.add(x, 0.0)


def sm_fold_affine(rt, cfg: SoftmaxCfg):
    """(alpha, beta) of the exp's Chebyshev input map y = alpha x - beta when SM_FOLD=1 folds it into the q.K^T
    group masks (alpha) and the score mask (alpha mask - beta); (1, 0) otherwise."""
    if not getattr(rt.ops, "sm_fold", False):
        return 1.0, 0.0
    sf = 2.0 ** (-cfg.log2delta1 - cfg.log2delta2)
    a, b = cfg.cheb_a / sf, cfg.cheb_b / sf
    return 2.0 / (b - a), (a + b) / (b - a)


def _group_mask_item(d, num_tok: int, g: int, per: int, scale: float = 1.0):
    if per:
        key = ("qkt.gmask.p", num_tok, g) + ((int(per),) if per > 1 else ())
        build = lambda: qkt_group_mask(d, num_tok, g, periodic=per)
    else:
        key, build = ("qkt.gmask", num_tok, g), lambda: qkt_group_mask(d, num_tok, g)
    if scale == 1.0:
        return key, build
    return key + ("x", scale), lambda: scale * build()


def _odd_mask_item(d, num_tok: int, g: int, scale: float = 1.0, per: int = 0):
    key = ("qkt.gmask.c", num_tok, g) + ((int(per),) if per else ())
    build = lambda: qkt_complex_odd_mask(d, num_tok, g, per)
    if scale == 1.0:
        return key, build
    return key + ("x", scale), lambda: scale * build()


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


def shift_slots(d, cfg: SoftmaxCfg):
    """SoftmaxCfg.shift_vec as the K push's slot vector: head h's a_h on its features, token lane 0."""
    a = np.asarray(cfg.shift_vec, dtype=np.float64).reshape(-1, d.d_head_real)
    if a.shape[0] != d.H_real:
        raise ValueError(f"shift_vec: {a.shape[0]} heads, the model has {d.H_real}")
    full = np.concatenate([a.ravel(), np.zeros((d.H - d.H_real) * d.d_head_real)])
    out = np.zeros(d.N)
    out[np.arange(d.hid) * d.t] = rearrange_qkv_biases(full, d.H)
    return out


def _shift_quad(rt, scores, q, cfg: SoftmaxCfg, kc: int, scale: float):
    """SoftmaxCfg.shift_quad: minus the head's sum_j w_j (q_j^2 + q_(j + d_head/2)^2) / d_head, on every slot of the head
    (`q`: qkt_query's copy without a scale; `scale`: the scores' own). A mask, a product and the head-dimension ladder:
    the level of q.K^T's scores."""
    ops, d = rt.ops, rt.dims
    def build():
        w = np.asarray(cfg.shift_quad, dtype=np.float64).reshape(d.H_real, -1)
        full = np.zeros((d.H, d.d_head_real))
        full[:d.H_real] = np.concatenate([w, w], axis=1) * (-scale / d.d_head_real)
        return np.repeat(rearrange_qkv_biases(full.ravel(), d.H), d.t)
    tag = "%08x" % (hash(cfg.shift_quad) & 0xffffffff)
    x = ops.mult(q, rt.mult_mask(q, ("sm.shift.quad", tag, scale), build))
    x = ops.tag_reduce(rotsum(ops, x, d.tH, d.N), d.tH)
    return ops.tag_reduce(ops.add(scores, x), max(sm_periodic(rt, kc), 1) * d.tH)


def _shift_check(cfg, kv, kc: int):
    on = bool(getattr(cfg, "shift_vec", ()))
    if on != (getattr(kv, "shift", None) is not None):
        raise ValueError("softmax shift: the softmax config and the K cache disagree")
    if on and not 0 < kc <= cfg.ref_window:
        raise ValueError(f"the shifted softmax covers 1..{cfg.ref_window} keys, not {kc}")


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


# ── reference-key centring (cfg.ref_keys) ──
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


class Rope:
    """Rotary position embedding (RoPE, the rotate-half convention of HF Llama) on the
    head-interleaved cachemir layout. Feature r = lane * H + h sits at slot r * t, so lane j of
    every head lives in the slot block [j tH, (j + 1) tH) and its rotary partner, lane j +- d_head/2,
    is exactly N/2 slots away: rope(x) = x cos + rotate(x, N/2) sin', with sin' = -sin on the
    first half of the lanes and +sin on the second. The cos / sin' vectors fold into the selection
    mask the site multiplies by anyway (the q tok0 mask, the K push mask), so RoPE costs one
    rotation and one plaintext product, no level. `inv_freq`: the d_head/2 frequencies (HF's
    rotary_emb.inv_freq, scaling included)."""

    def __init__(self, inv_freq):
        self.inv_freq = tuple(float(f) for f in inv_freq)

    def lane_cs(self, d, pos: int):
        if d.d_head_real != d.d_head or 2 * len(self.inv_freq) != d.d_head:
            raise ValueError(f"RoPE needs unpadded heads and d_head/2 frequencies "
                             f"(d_head={d.d_head}, real {d.d_head_real}, {len(self.inv_freq)} freqs)")
        ang = pos * np.asarray(self.inv_freq)
        c, sn = np.cos(ang), np.sin(ang)
        return np.concatenate([c, c]), np.concatenate([-sn, sn])

    def slot_vecs(self, d, pos: int):
        """(cos, sin') per slot: lane j = slot // tH."""
        c, sn = self.lane_cs(d, pos)
        return np.repeat(c, d.tH), np.repeat(sn, d.tH)


def _rope_items(rt, rope, pos, site, base_build):
    d = rt.dims
    def build(k):
        return lambda: rope.slot_vecs(d, pos)[k] * base_build()
    return [((site + ".rope.c", pos), build(0)), ((site + ".rope.s", pos), build(1))]


def rope_mask(rt, x, site, base_build, rope=None, pos=None):
    """rt.mult_mask(x, site, base_build), with RoPE at position `pos` folded in when `rope` is
    given: x (base cos) + rotate(x, N/2) (base sin')."""
    if rope is None:
        return rt.mult_mask(x, site, base_build)
    (kc, bc), (ks, bs) = _rope_items(rt, rope, pos, site, base_build)
    a = rt.mult_mask(x, kc, bc)
    b = rt.mult_mask(rt.ops.rotate(x, rt.dims.N // 2), ks, bs)
    return rt.ops.add(a, b)


def rope_step_masks(rt, rope, pos: int, packing: str = "cachemir"):
    """The per-step RoPE masks of position `pos`: the q.K^T query mask and the K push mask of
    `packing` ("cachemir" on a complex payload pushes K + iV; "cachemir_complex"; "real")."""
    d = rt.dims
    if packing == "cachemir_complex" and getattr(rt.ops, "kv_lanes", False):
        packing = "cachemir_complex.lanes"
    push = {"cachemir_complex": ("kpush.tok0h", lambda: real_head_half_mask(d)),
            "cachemir_complex.lanes": ("kpush.tok0", lambda: real_head_tok0_mask(d)),
            "cachemir": ("kpush.tok0h.c", lambda: 0.5 * real_head_half_mask(d)),
            "real": ("kpush.tok0h", lambda: real_head_half_mask(d))}[packing]
    push = _rope_items(rt, rope, pos, *push)
    return _rope_items(rt, rope, pos, "tok0", lambda: real_head_tok0_mask(d)) + push


def _hrs_pack_item(d, seed: float, site: str, scale: float = 1.0):
    """SM_HRS_PACK: both head-sum masks on one ciphertext, the sum on the real part and seed * the sum on the
    imaginary part, halved so that z + conj(z) and i (conj(z) - z) return them unscaled. `scale`: the mask times it
    (0.5 on SM_HRS_CLEANSE's 2 Re input)."""
    key = (site + ".pk", seed) if scale == 1.0 else (site + ".pk", seed, scale)
    return key, lambda: scale * (0.5 + 0.5j * seed) * hrs_pos0(d)


class KVCache:
    """One block's caches: K accumulated t tokens per group ciphertext, V scattered over
    d_head lane ciphertexts (cachemir_kv_cache.cu)."""

    def __init__(self, d_head: int):
        self.k_groups = []
        self.v_lanes = [None] * d_head
        self.k_count = 0
        self.v_count = 0

    def reset(self):
        self.k_groups.clear()
        self.v_lanes = [None] * len(self.v_lanes)
        self.k_count = self.v_count = 0

    def cts(self, prefix: str):
        """(ciphertexts, slot keys) of everything the cache holds: the residency ring parks
        them in the pinned KV arena between blocks (driver.py)."""
        cts, keys = [], []
        for i, g in enumerate(self.k_groups):
            cts.append(g); keys.append(f"{prefix}k.{i}")
        for i, v in enumerate(self.v_lanes):
            if v is not None:
                cts.append(v); keys.append(f"{prefix}v.{i}")
        return cts, keys


# ── the diagonal K cache (SM_KDIAG) ──
# The scores of token group g sit in every tH block b with b % P == g, so key group g is only ever summed over the
# feature blocks for those blocks. Stored by diagonal, D_d[b] = K_{(b - d) mod P}[b], one sum serves every group:
#   sum_{g} [b % P == g] sum_j rot_j(q K_g)  =  (1 + rot_P + ..) sum_{d < P} rot_d(q D_d)
# with rot_j a rotation by j blocks: diagonals 2j and 2j + 1 on the two axes of one ciphertext, baby-step giant-step over
# j = a + B b (the K babies rotated at the push, the q ones hoisted). While only the first P' < P groups hold keys, D_d
# and D_(d + P') never fill the same slot, so the ciphertexts of equal b mod P' / 2B add up to the narrower cache of
# period P' (at least 2B): the read has P' / 2 products whatever P is, and widening costs nothing.
# The key arrives as in the buckets (RoPE's mask, minus key 0, on its token lane: the group ciphertext); a second mask
# deals it to the diagonals, the same 2 P / 2B block masks at every position. That level is the one the scores' own mask
# took: a slot no key has taken is 0 in every diagonal, and the softmax's scale rides the query. Up to _KDIAG_FROM keys the
# buckets are cheaper: they stay, and the first push past them deals them over.
_KDIAG_B = 8
_KDIAG_FROM = 40


def kdiag(rt) -> int:
    """SM_KDIAG=<P>: past _KDIAG_FROM keys the K cache by diagonal, P token groups (P t keys at most; Llama-3-8B: 64 groups
    of 8 keys), kept in P / 2 ciphertexts of the same names at every position. 0 (default): the K groups in buckets
    (_pack_k_pair)."""
    v = int(os.environ.get("SM_KDIAG", "0") or 0)
    if not v:
        return 0
    d = rt.dims
    if v & (v - 1) or v < 2 * _KDIAG_B or v * d.tH > d.N:
        raise ValueError(f"SM_KDIAG={v}: a power of two from {2 * _KDIAG_B} to N / tH = {d.N // d.tH}")
    if _hp(rt):
        raise ValueError("SM_KDIAG: no SM_HEAD_PACK")
    if kv_homes.devices():
        raise ValueError("SM_KDIAG: one device's K cache only (PC_KV_HOMES splits the buckets)")
    return v


def kdiag_at(rt, kc: int) -> int:
    """kdiag's P when a cache of kc keys is held by diagonal, else 0."""
    return kdiag(rt) if kc > _KDIAG_FROM else 0


def _kdiag_mask_item(d, P: int, h: int, scale: float = 1.0):
    """A group ciphertext's part of a stored one: the blocks h (mod P) on the real axis, h + 1 on the imaginary one."""
    def build():
        blk = np.arange(d.N) // d.tH % P
        return scale * ((blk == h) + 1j * (blk == (h + 1) % P))
    return ("kpush.diag", P, h) + (() if scale == 1.0 else (scale,)), build


def _kdiag_mask_items(d, P: int, g: int, scale: float = 1.0):
    return [_kdiag_mask_item(d, P, (g + 2 * _KDIAG_B * b) % P, scale) for b in range(P // 2 // _KDIAG_B)]


def _kdiag_deal(rt, kv, K, g: int, P: int, scale: float = 1.0):
    """Group g's ciphertext K (its keys on their lanes, times 1 / scale) into the diagonals: one hoisted rotation group,
    one mask per stored ciphertext."""
    ops, d, B = rt.ops, rt.dims, _KDIAG_B
    items, G = _kdiag_mask_items(d, P, g, scale), P // 2 // B
    K = _rescaled(ops, K)                                                 # one rescale, not one per rotation
    new = not kv.k_buckets
    parts = [None] * (B * G)
    for a, r in enumerate([K] + ops.rotate_many(K, [2 * a * d.tH for a in range(1, B)])):
        for b, m in enumerate(rt.mult_masks(r, [i[0] for i in items], [i[1] for i in items])):
            if new:
                parts[b * B + a] = ops.copy(m)
            else:
                ops.inplace_add(kv.k_buckets[b * B + a], m)
    if new:
        kv.k_buckets = parts


def _rescaled(ops, x):
    """`x`, a pending rescale paid now (a recorded op, unlike ops.realize); nothing on plain slot vectors."""
    return ops.level_to(x, ops.level(x) + ops.unit) if hasattr(ops, "level_to") and ops.noise_deg(x) == 2 else x


def _kdiag_scope(rt, first: bool):
    """The deal's step (nothing on plain slot vectors: prefix.PlainOps)."""
    return rt.step("kdiag", shape="first" if first else "deal") if hasattr(rt.ops, "inf") else contextlib.nullcontext()


def _kdiag_push(rt, kv, K, P: int):
    """The new key (K: the group ciphertext the buckets would take) into every diagonal; the first push past the
    buckets deals their groups over first."""
    ops, d = rt.ops, rt.dims
    n = kv.k_count
    if n >= P * d.t:
        raise ValueError(f"SM_KDIAG={P} holds {P * d.t} keys")
    if n == _KDIAG_FROM:
        old, pend = kv.k_buckets, kv.k_pend
        kv.k_buckets, kv.k_pend = [], []
        for c, x in enumerate(old):
            conj = ops.conjugate(x)                                       # 2 K_2c, 2 K_2c+1
            _kdiag_deal(rt, kv, ops.add(x, conj), 2 * c, P, 0.5)
            _kdiag_deal(rt, kv, ops.mult_i(ops.sub(conj, x)), 2 * c + 1, P, 0.5)
        for j, x in enumerate(pend):
            _kdiag_deal(rt, kv, x, 2 * len(old) + j, P)
    _kdiag_deal(rt, kv, K, n // d.t, P)


def _kdiag_scale(d, scale: float) -> float:
    """What the query of a diagonal cache carries for the scores' mask it has not (qkt_group_mask's value)."""
    return scale * 0.5 / math.sqrt(d.d_head_real)


def _kdiag_qkt(rt, kv, q):
    """complex_qkt on the diagonal cache, `q` times _kdiag_scale."""
    ops, d, kc = rt.ops, rt.dims, kv.k_count
    per = sm_periodic(rt, kc)
    if not per:
        raise ValueError("SM_KDIAG needs SM_PERIODIC=2 (periodic scores at every length)")
    B, G = _KDIAG_B, max(1, per // 2 // _KDIAG_B)
    P = 2 * B * G                                                         # the period read, up to the stored one
    qb = [q] + ops.rotate_many(q, [2 * a * d.tH for a in range(1, B)])
    z = None
    for b in range(G):
        cs = kv.k_buckets[b * B:(b + 1) * B]
        for f in range(b + G, len(kv.k_buckets) // B, G):
            cs = [ops.add(c, x) for c, x in zip(cs, kv.k_buckets[f * B:(f + 1) * B])]
        x = ops.mult(qb[0], cs[0])
        ops.mult_add_many(x, cs[1:], qb[1:])
        if b:
            x = ops.rotate(x, 2 * b * B * d.tH)
        z = x if z is None else ops.add(z, x)
    conj = ops.conjugate(z)
    im = ops.mult_i(ops.sub(conj, z))                                     # 2 Im z
    s = ops.add(ops.add(z, conj), ops.rotate(im, d.tH))
    s = rotsum(ops, s, P * d.tH, d.N)                                     # the other feature blocks
    if per < P:                                                           # fewer groups than P: the shorter period
        with _gp_scope(rt, per):
            s = rotsum(ops, s, per * d.tH, P * d.tH)
    # no mask here to tell it: the sparse refreshes down the softmax route by this period
    return ops.tag_reduce(s, per * d.tH)


class ComplexKVCache:
    """The cachemir_complex caches (cachemir_complex_kv_cache.cu): K groups paired into
    complex buckets (group 2c on the real axis, 2c+1 on the imaginary axis; up to two real
    groups pending), V lanes paired into d_head/2 buckets (lane 2p real, 2p+1 imaginary)."""

    def __init__(self, d_head: int, centre: bool = False, shift=None):
        self.k_buckets = []
        self.k_pend = []
        # the level the V states are pushed and kept at, 0 = the refresh's own (a planned run: driver.v_state_levels)
        self.v_level = 0
        self.v_buckets = [None] * (d_head // 2)
        # reference-key centring: every key is pushed minus key 0, held in k_ref (token lane 0) from the first token
        self.centre = centre
        self.k_ref = None
        # (mask key, slot vector): the public biases of K, V and Q, added to the push's payload after its refresh
        # (token lanes 0, 1 and 2)
        self.bias = None
        # SoftmaxCfg.shift_vec: (name, slot vector) of the public vector every key is pushed minus (shift_slots)
        self.shift = shift
        if centre and shift is not None:
            raise ValueError("a K cache is centred on key 0 or shifted by a public vector, not both")
        self.k_count = 0
        self.v_count = 0

    def reset(self):
        self.k_buckets.clear(); self.k_pend.clear()
        self.v_buckets = [None] * len(self.v_buckets)
        self.k_ref = None
        self.k_count = self.v_count = 0

    def cts(self, prefix: str):
        cts, keys = [], []
        for i, g in enumerate(self.k_buckets):
            cts.append(g); keys.append(f"{prefix}{kv_homes.K_BUCKET}{i}")
        for i, g in enumerate(self.k_pend):
            cts.append(g); keys.append(f"{prefix}kp.{i}")
        for i, v in enumerate(self.v_buckets):
            if v is not None:
                cts.append(v); keys.append(f"{prefix}vb.{i}")
        if self.k_ref is not None:
            cts.append(self.k_ref); keys.append(f"{prefix}kref")
        return cts, keys


def _vpair_item(d, i_re: int, i_im: int, rr: int, kv_lanes: bool):
    """The V pair selector of a push: on 2 V_raw (scale 0.5), or on V_raw itself under KV_LANES (scale 1)."""
    if kv_lanes:
        return ("v.cpc.l", i_re, i_im, rr), lambda: vpair_mask_complex(d, i_re, i_im, rr, 1.0)
    return ("v.cpc", i_re, i_im, rr), lambda: vpair_mask_complex(d, i_re, i_im, rr)


class QPad:
    """mha's Q when it rides K's padding heads in the fused K + iV linear (weights.q_pad_heads): the push takes it out
    of the refreshed payload, `heads` head slots down."""
    def __init__(self, heads: int):
        self.heads = int(heads)


def _kv_bts_scope():
    """IMPL_STC_FIRST_KV=0: the K/V push refresh takes the shipped order under FIDESLIB_BTS_STC_FIRST (its payload is
    small in the slots but tiny in the coefficients, where the shipped order is ~4 bits more precise)."""
    if os.environ.get("IMPL_STC_FIRST_KV", "1") not in ("", "0"):
        return contextlib.nullcontext()
    from perseus.impl import bootstrap as _pyb
    return _pyb.stc_first(False)


def cache_kv_push_packed_complex(rt, kv: ComplexKVCache, P_in, q=None, rope=None, pos=None):
    """cache_kv_push_packed_complex: the fused K + iV linear output refreshed by ONE
    bootstrap, split by conjugation (2K on the real axis, -2iV on the imaginary one), K
    masked and bucketed (odd groups packed by the monomial i), V realified (times i, the
    monomial: no level) and scattered into the pair buckets.
    `q` (KV_LANES + QKV_LANES): the Q linear output rides the same real payload on token lane
    2 and comes back refreshed, on lane 0 (the one refresh serves Q, K and V).
    A centred cache (kv.centre) takes K minus key 0, held in kv.k_ref from the first token."""
    ops, d = rt.ops, rt.dims
    kvl = getattr(ops, "kv_lanes", False)
    kd = kdiag_at(rt, kv.k_count + 1)
    q_out = None
    qpad = q if isinstance(q, QPad) else None
    if qpad is not None:
        if not kvl:
            raise ValueError("Q on K's padding heads needs KV_LANES (one refresh for K, V and Q)")
        q = None
    if kv.bias is not None and (not kvl or isinstance(q, list)):
        raise ValueError("Q / K / V biases need KV_LANES + QKV_LANES (one refresh for K, V and Q)")
    if kvl:
        # KV_LANES: realify first (both halves fill every token lane), keep K on lane 0 and V on lane 1, and refresh
        # that real payload by the real route; the K mask and the V pair masks below select the two lanes
        conj = ops.conjugate(P_in)
        Kc = rt.mult_mask(ops.add(P_in, conj), "kv.lane0", lambda: stride_mask(d.N, d.hid, d.t, 0.5))   # K_raw
        Vc = rt.mult_mask(ops.mult_i(ops.sub(conj, P_in)), "kv.lane0", lambda: stride_mask(d.N, d.hid, d.t, 0.5))
        X = ops.add(Kc, ops.rotate(Vc, -1))
        qs = None if q is None else (q if isinstance(q, list) else [q])
        if qs is not None:
            # QKV_LANES: Q (real; 2 Re by its conjugate, the lane mask's 0.5) on lane 2 of the same payload. The
            # three masks sit at one level, so the refresh input is the linear output plus one unit, as without Q;
            # a list (GQA, pre-rotated per query head) rides lanes 2, 3, ...
            for i, qi in enumerate(qs):
                Qc = rt.mult_mask(ops.add(qi, ops.conjugate(qi)), "kv.lane0",
                                  lambda: stride_mask(d.N, d.hid, d.t, 0.5))
                X = ops.add(X, ops.rotate(Qc, -2 - i))
        with _kv_bts_scope():
            ops.bootstrap_real(X)
        if kv.bias is not None:
            X = rt.add_mask(X, *kv.bias)
        if qpad is not None:
            # Q rode K's padding heads through the linear and this refresh (lane 0): its heads back down; complex_qkt's
            # tok0 mask keeps the real heads' lane 0
            q_out = ops.rotate(X, qpad.heads * d.t)
        if qs is not None:
            # lane 2 (+ i) back to lane 0; complex_qkt's tok0 mask drops the K / V lanes
            q_out = [ops.rotate(X, 2 + i) for i in range(len(qs))]
            if not isinstance(q, list):
                q_out = q_out[0]
        K = rope_mask(rt, X, "kpush.tok0", lambda: real_head_tok0_mask(d), rope, pos)
        if kv.centre:
            K = _ref_push(rt, kv, X, K)
    else:
        P = ops.copy(P_in)
        with _kv_bts_scope():
            ops.bootstrap(P)
        conj = ops.conjugate(P)
        K2 = ops.add(P, conj)                              # 2 K_raw
        V = ops.sub(conj, P)                               # -2i V_raw, realified by the monomial i
        K = rope_mask(rt, K2, "kpush.tok0h", lambda: real_head_half_mask(d), rope, pos)
        if kv.centre:
            K = _ref_push(rt, kv, K2, K, half=True)
    if kv.shift is not None:
        # SoftmaxCfg.shift_vec: s_j - q.a on every key, a shift of the whole row the softmax does not see; no level
        K = rt.add_mask(K, ("kpush.shift", kv.shift[0]), lambda: -kv.shift[1])
    hp = _hp(rt)
    if hp and kv.centre:
        raise ValueError("SM_HEAD_PACK: an uncentred K cache only")
    if hp:
        # SM_HEAD_PACK: an odd group's K on the upper head slots, in the lane rotation (one op for every group: the
        # push's names stay the same at every position)
        K = ops.rotate(K, (-(kv.k_count % d.t) - ((kv.k_count // d.t) % 2) * hp) % d.N)
    else:
        K = ops.rotate(K, -(kv.k_count % d.t))
    # bucket_k_complex (SM_HEAD_PACK: a pending ciphertext holds a packed group, two groups)
    if kd:
        # a step of its own: every other name of the push is the buckets', so their plans bind
        with _kdiag_scope(rt, kv.k_count == _KDIAG_FROM):
            _kdiag_push(rt, kv, K, kd)
    elif kv.k_count % (2 * d.t if hp else d.t) == 0:
        kv.k_pend.append(ops.copy(K))
    else:
        ops.inplace_add(kv.k_pend[-1], K)
    kv.k_count += 1
    # with step-scoped names the pair pack (2 ops, every 2t tokens) runs last, so it cannot move
    # the names of the V half below
    late_pack = getattr(rt, "scoped_names_requested", False)
    if not late_pack:
        _pack_k_pair(ops, kv, d, hp)
    rr = kv.v_count % d.t
    c = kv.v_count // d.t
    half = c % 2 if hp else 0
    up = half * hp                                     # SM_HEAD_PACK: an odd group's V on the upper head slots
    # past the masks' own level and short of the reactive ceiling (a stored state there is no planned state)
    if kvl and kv.v_level and X.level + ops.unit < kv.v_level < ops.level_limit():
        X = ops.level_to(ops.copy(X), kv.v_level)
    elif kd and kvl and kv.v_level:
        X = ops.copy(X)         # V kept where the refresh lands: the copy still counts, so the names below stay the buckets' plan's
    if kvl:
        if hp:
            v = ops.rotate(X, (1 - rr - up) % d.N)        # one rotation at every position (the push's names)
        else:
            v = ops.rotate(X, 1 - rr) if rr != 1 else ops.copy(X)   # V_raw, lane 1 -> lane rr
    else:
        if hp:
            v = ops.rotate(V, (-rr - up) % d.N)
        else:
            v = ops.rotate(V, -rr) if rr else ops.copy(V)
        v = ops.mult_i(v)                                  # 2 V_raw, no level
    # bucket_v_complex
    if hp:      # packed group c // 2; an odd group's masks on the upper head slots
        c //= 2
    keys, builds, lanes = [], [], []
    for p in range(d.d_head_real // 2):
        i_re = ((c - 2 * p) % d.d_head + d.d_head) % d.d_head
        i_im = ((c - 2 * p - 1) % d.d_head + d.d_head) % d.d_head
        key, build = _vpair_item(d, i_re, i_im, rr, kvl)
        if half:
            key, build = key + ("hp",), (lambda b=build: np.roll(b(), hp))
        keys.append(key); builds.append(build)
    tmps = rt.mult_masks(v, keys, builds)
    for p, tmp in enumerate(tmps):
        if kv.v_buckets[p] is None:
            kv.v_buckets[p] = ops.copy(tmp)
        else:
            ops.inplace_add(kv.v_buckets[p], tmp)
    kv.v_count += 1
    if late_pack:
        _pack_k_pair(ops, kv, d, hp)
    return q_out


def _pack_k_pair(ops, kv: ComplexKVCache, d, hp: int = 0):
    """Pack the two pending K groups into one complex bucket (even + i odd, the monomial) once
    both are complete (SM_HEAD_PACK: two packed groups, four groups)."""
    if len(kv.k_pend) == 2 and kv.k_count % (2 * d.t if hp else d.t) == 0:
        kv.k_buckets.append(ops.add(kv.k_pend[0], ops.mult_i(kv.k_pend[1])))
        kv.k_pend.clear()


def qkt_query(rt, query, cfg, kc: int, rope=None, pos=None, scale: float = 1.0):
    """complex_qkt's query: RoPE folded into the tok0 head mask, then copied over the key lanes. `scale`: times it, a level."""
    d = rt.dims
    q = rope_mask(rt, query, "tok0", lambda: real_head_tok0_mask(d), rope, pos)
    if scale != 1.0:
        q = _rescaled(rt.ops, rt.ops.mult(q, scale))     # one rescale, not one per rotation of it
    if _hp(rt):
        q = rt.ops.add(q, rt.ops.rotate(q, d.N - _hp(rt)))   # SM_HEAD_PACK: the query on the upper half too
    lanes = _key_lanes(d, cfg, kc) if sm_periodic(rt, kc) == 1 else d.t   # GQA's merged heads too: same key lanes
    return rotsum_neg(rt.ops, q, lanes)


def complex_qkt(rt, kv: ComplexKVCache, query, scale: float = 1.0, rope=None, pos=None, merge=None, cfg=None,
                ref0: bool = False, prepared: bool = False):
    """complex_qkt (cachemir_complex_attention.cu): one product per K bucket serves two
    token groups; the even group's scores come out of 2 Re, the odd group's out of the
    imaginary axis through the odd mask; pending real groups run the real q.K^T.
    `cfg` with ref_keys: the scores come out centred on each head's reference key (_ref_broadcast).
    `ref0` (a softmax centred on key 0 after a score map, _centre_mapped): the scores stay raw under the centred
    config (the K cache is not centred). `prepared`: `query` is qkt_query's already (mha runs it in a step of its own,
    whose names do not depend on the cache's shape: _ref0_score reads it)."""
    ops, d = rt.ops, rt.dims
    kc = kv.k_count
    _shift_check(cfg, kv, kc)
    kd = kdiag_at(rt, kc)
    ks = _kdiag_scale(d, scale) if kd else 1.0
    quad = bool(getattr(cfg, "shift_quad", ()))
    if prepared:
        q = ops.mult(query, ks) if kd else query
        if quad:        # mha's own steps make the query and take the quadratic part (_shift_quad) off
            q, quad = _rescaled(ops, q), False
    elif quad:
        if merge or not sm_periodic(rt, kc):
            raise ValueError("shift_quad: the periodic scores of unmerged heads only")
        q1 = qkt_query(rt, query, cfg, kc, rope, pos)
        q = _rescaled(ops, ops.mult(q1, ks)) if kd else q1
    else:
        q = qkt_query(rt, query, cfg, kc, rope, pos, ks)
    # PC_KV_HOMES: the scores summed per device that holds the buckets (kv_homes.k_bucket_home), the sums added at the
    # end; one sum (device 0's) otherwise, the op stream as it always was. The additions are exact: the same scores.
    homes = kv_homes.devices()
    parts, home = {}, 0
    def accum(r):
        if home in parts:
            ops.inplace_add(parts[home], r)
        else:
            parts[home] = r
    per = sm_periodic(rt, kc)
    # merge = (G, g): head g's group c goes to blocks b % (G Gp) == g Gp + c, so G heads share one ciphertext
    per_m, g0 = (merge[0] * per, merge[1] * per) if merge else (per, 0)
    centred = cfg is not None and bool(cfg.ref_keys) and not ref0
    pair = _pair(rt, cfg, kc) and not merge
    hp = _hp(rt)
    if hp and (merge or pair or centred):
        raise ValueError("SM_HEAD_PACK: no merged GQA heads, no paired heads, no K-side centring")
    if kd:
        if merge or pair or (centred and not _ref_sink_only(cfg)):
            raise ValueError("SM_KDIAG: no merged GQA heads, no paired heads, centring on key 0 only")
        if centred != kv.centre:
            raise ValueError("reference-key centring: the softmax config and the K cache disagree")
        if centred:
            _ref_check(d, cfg, kc)
        attn = _kdiag_qkt(rt, kv, q)
        return _shift_quad(rt, attn, q1, cfg, kc, scale) if quad else attn
    sh = _qkt_share(rt) if not (merge or centred or pair or hp) else 0
    def bucket_scores(gc, result):
        g_even, g_odd = 2 * gc, 2 * gc + 1
        conj = ops.conjugate(result)
        res_e = ops.add(result, conj)
        if hp:      # packed groups 2 gc (real axis) and 2 gc + 1 (imaginary), each two groups over the head halves
            accum(rt.mult_mask(res_e, *_hp_group_item(d, kc, g_even, per_m, scale, False)))
            if 2 * g_odd * d.t < kc:
                accum(rt.mult_mask(ops.sub(result, conj), *_hp_group_item(d, kc, g_odd, per_m, scale, True)))
            return
        n_even = min(d.t, kc - g_even * d.t)
        accum(rt.mult_mask(res_e, *_group_mask_item(d, n_even, g0 + g_even, per_m, scale)))
        if g_odd * d.t < kc:
            res_o = ops.sub(result, conj)
            n_odd = min(d.t, kc - g_odd * d.t)
            accum(rt.mult_mask(res_o, *_odd_mask_item(d, n_odd, g0 + g_odd, scale, per_m)))
    for gc in range(len(kv.k_buckets)):
        if sh and gc % 2:
            continue
        home = kv_homes.k_bucket_home(gc, homes)
        result = ops.mult(q, kv.k_buckets[gc])
        two = sh and gc + 1 < len(kv.k_buckets)
        if two:      # SM_QKT_SHARE: the next bucket's product on the zero padding heads, one head-dimension sum for both
            result = ops.add(result, ops.rotate(ops.mult(q, kv.k_buckets[gc + 1]), d.N - sh))
        result = rotsum(ops, result, d.tH, d.N)
        if per:
            result = ops.tag_reduce(result, d.tH)
        bucket_scores(gc, result)
        if two:
            bucket_scores(gc + 1, ops.rotate(result, sh))     # its heads back down; the group masks keep the real ones
    if centred != kv.centre:
        raise ValueError("reference-key centring: the softmax config and the K cache disagree")
    if centred:
        _ref_check(d, cfg, kc)
        if not _ref_sink_only(cfg) and (per != 1 or merge or kv.k_buckets):
            raise ValueError("reference-key centring on the self / previous key needs one pending K group of "
                             "tH-periodic scores")
    if pair and (kv.k_buckets or len(kv.k_pend) != 1):
        raise ValueError("pair_heads needs one pending K group")
    def pend_scores(j, result):
        g = 2 * len(kv.k_buckets) + j
        n = min(d.t, kc - g * d.t)
        raw = _pack_rots(rt, result) if pair else result
        item = _hp_group_item(d, kc, g, per_m, scale, False) if hp else _group_mask_item(d, n, g0 + g, per_m, scale)
        result = _pack(rt, raw, item) if pair else rt.mult_mask(result, *item)
        if centred:
            ref = _ref_broadcast(rt, raw, cfg, kc, scale)
            if ref is not None:
                result = ops.sub(result, ref)
        accum(im_cleanse(ops, result))
    home = 0
    for j, pend in enumerate(kv.k_pend):
        if sh and j % 2:
            continue
        result = ops.mult(q, pend)
        two = sh and j + 1 < len(kv.k_pend)
        if two:      # SM_QKT_SHARE: the two pending groups share the head-dimension sum as the buckets above
            result = ops.add(result, ops.rotate(ops.mult(q, kv.k_pend[j + 1]), d.N - sh))
        result = rotsum(ops, result, d.tH, d.N)
        if per:
            result = ops.tag_reduce(result, d.tH)             # the ladder's output is tH-periodic
        pend_scores(j, result)
        if two:
            pend_scores(j + 1, ops.rotate(result, sh))
    attn = None
    for h in sorted(parts):
        if attn is None:
            attn = parts[h]
        else:
            ops.inplace_add(attn, parts[h])
    if pair:
        attn = ops.tag_reduce(attn, d.tH // 2)                  # the paired scores repeat every tH/2 slots
    return _shift_quad(rt, attn, q1, cfg, kc, scale) if quad else attn


def _qkt_share(rt) -> int:
    """SM_QKT_SHARE=1 with the model's heads in at most half the head slots (Gemma-2-2B: 8 of 16): the slot shift
    (H_real heads up) that puts a second K bucket's q.K^T product on the first's zero padding heads, so the two share
    one head-dimension rotation sum (8 rotations at tH = 128 of 32768); 0 otherwise."""
    d = rt.dims
    if os.environ.get("SM_QKT_SHARE", "0") in ("", "0") or not (0 < d.H_real and 2 * d.H_real <= d.H):
        return 0
    return d.H_real * d.t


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


def _pair_v(rt, vs):
    """The summed V (tH layout) paired: vs + rotate(vs, H/2 t - t/2), no mask, no level. V is zero off the key window
    (lanes t/2..t-1) and on the padded heads, so on the first tH/2 slots of every tH block the sum is exactly the paired
    V (head h + H/2 lands on lanes t/2.. of block h); the second tH/2 slots hold heads H/2.. of the tH layout, whose
    products with P only reach the lane-0 slots of blocks H/2.., which the output unpack's masks leave out."""
    d = rt.dims
    return rt.ops.add(vs, rt.ops.rotate(vs, (d.H // 2) * d.t - d.t // 2))


def _unpair_items(d):
    """{k: the tok0 half mask of the heads whose paired output slot sits k slots past their tok0 slot}, k = src - dst."""
    out = {}
    for h in range(d.H_real):
        src = pair_pos(d, h, 0)
        m = out.setdefault(src - h * d.t, np.zeros(d.N))
        m[np.arange(d.d_head_real) * d.tH + src] = 0.5
    return out


def _unpair_out(rt, res):
    """The paired P.V output (lane 0 of each half block) moved to the tok0 slots, at the tok0 half mask's value: one
    mask per offset at the mask's level, the moved terms rotated after it."""
    ops, d = rt.ops, rt.dims
    out = None
    for k in sorted(_unpair_items(d), key=abs):
        x = rt.mult_mask(res, ("tok0.h.pair", k), lambda k=k: _unpair_items(d)[k])
        if k:
            x = ops.rotate(x, k)
        out = x if out is None else ops.add(out, x)
    return out


def pv_product_name(block: int) -> str:
    """The step-scoped graph name of block `block`'s P.V product on the SM_PERIODIC=2 path (complex_softmax_v's `res`,
    the one product that reads the V states): the fifth value of the block's softmax_v step (copy, rotate, mult_i,
    sub, then it; the class sums run in the gp sub-step)."""
    return f"sc_blk{block}_softmaxv_5"


def complex_softmax_v(rt, kv: ComplexKVCache, probs, lanes: int = 0, pair: bool = False, recip=None):
    """complex_softmax_v: pair the scores of lanes 2j and 2j+1 as s_2j - i s_2j+1, so one
    product with the V pair bucket sums both lanes on the real axis; hoisted rotations feed
    the pair products, then the token ladder, 2 Re and the tok0 half mask.
    `pair` (_pair): P is in the paired layout; the summed V is paired the same way (_pair_v), the output unpacked.
    `recip` (SM_PV_BESIDE): `probs` are the scores before their division and this the reciprocal of their sum times the
    tok0 half mask: it takes the mask's place in the last product."""
    ops, d = rt.ops, rt.dims
    n_pairs = d.d_head_real // 2
    per = sm_periodic(rt, kv.k_count)
    if pair and per != 1:
        raise ValueError("pair_heads needs tH-periodic scores of one group")
    # SM_PERIODIC=2 at Gp = 1 is the one-group layout: with a key window or paired heads it takes that path (the
    # classes' product is the summed buckets' one); without them the op stream stays the general one
    narrowed = per == 1 and (pair or 0 < int(lanes or 0) < d.t)
    if per and _general(rt) and not narrowed:
        # SM_PERIODIC=2 (every Gp, 1 included): pair j's rotation 2j tH only matters mod Gp, so the buckets of each
        # class are summed and each class takes one product
        scores_b = ops.copy(probs)
        rot1 = ops.rotate(scores_b, d.tH)
        conj_S_all = ops.sub(scores_b, ops.mult_i(rot1))   # s_2j - i s_2j+1 (monomial)
        with _gp_scope(rt, per):
            classes = {}
            for j in range(n_pairs):
                r = (2 * j) % per
                if r in classes:
                    ops.inplace_add(classes[r], kv.v_buckets[j])
                else:
                    classes[r] = ops.copy(kv.v_buckets[j])
            rs = sorted(classes)
        res = ops.mult(classes[rs[0]], conj_S_all)
        with _gp_scope(rt, per):
            if len(rs) > 1:
                ops.mult_add_many(res, [classes[r] for r in rs[1:]],
                                  ops.rotate_many(conj_S_all, [r * d.tH for r in rs[1:]]))
        res = _gp_out(rt, res)
        res = rotsum(ops, res, 1, d.t)
        res = im_cleanse(ops, res)
        if _hp(rt):
            res = ops.add(res, ops.rotate(res, _hp(rt)))   # SM_HEAD_PACK: the upper half's output folded down
        if recip is not None:
            return ops.mult(res, recip)
        return rt.mult_mask(res, "tok0.h", lambda: real_head_half_mask(d))
    if recip is not None:
        raise ValueError("SM_PV_BESIDE: P.V on the SM_PERIODIC=2 path only")
    if _hp(rt):
        raise ValueError("SM_HEAD_PACK: P.V on the SM_PERIODIC=2 path only")
    if per == 1:
        # tH-periodic scores: every pair's rotated score vector is (1 - i) P, so the pair products collapse into
        # one with the summed buckets; Re((V_re + i V_im)(1 - i) P) puts V P on both lanes of every pair
        vs = ops.copy(kv.v_buckets[0])
        for b in kv.v_buckets[1:n_pairs]:
            ops.inplace_add(vs, b)
        if pair:
            vs = _pair_v(rt, vs)
        res = ops.mult(vs, ops.sub(probs, ops.mult_i(probs)))
        res = rotsum(ops, res, 1, lanes or d.t)          # `lanes`: the keys' window (_key_lanes)
        res = im_cleanse(ops, res)
        if pair:
            return _unpair_out(rt, res)
        return rt.mult_mask(res, "tok0.h", lambda: real_head_half_mask(d))
    scores_b = ops.copy(probs)
    rot1 = ops.rotate(scores_b, d.tH)
    conj_S_all = ops.sub(scores_b, ops.mult_i(rot1))       # s_2j - i s_2j+1 (monomial)
    pair_scores = ops.rotate_many(conj_S_all, [2 * j * d.tH for j in range(1, n_pairs)])
    res = ops.mult(kv.v_buckets[0], conj_S_all)
    if n_pairs > 1:
        ops.mult_add_many(res, kv.v_buckets[1:n_pairs], pair_scores)
    res = rotsum(ops, res, 1, d.t)
    res = im_cleanse(ops, res)
    return rt.mult_mask(res, "tok0.h", lambda: real_head_half_mask(d))


def cache_k_push(rt, kv: KVCache, key, rope=None, pos=None):
    """cachemir_kv_cache.cu: mask, rotate, bootstrap, im_cleanse, accumulate."""
    ops, d = rt.ops, rt.dims
    m = rope_mask(rt, key, "kpush.tok0h", lambda: real_head_half_mask(d), rope, pos)
    # the C++ rotates unconditionally (a rotation by 0 at the first token of a group), which
    # keeps the op sequence, hence the graph variable names a plan pins, identical per token
    r = ops.rotate(m, -(kv.k_count % d.t))
    ops.bootstrap(r)
    r = im_cleanse(ops, r)
    if kv.k_count % d.t == 0:
        kv.k_groups.append(ops.copy(r))      # the C++ clones: one recorded op either way,
    else:                                    # so token 0 and later tokens share a graph shape
        ops.inplace_add(kv.k_groups[-1], r)
    kv.k_count += 1


def cache_v_push(rt, kv: KVCache, value):
    """cachemir_kv_cache.cu."""
    ops, d = rt.ops, rt.dims
    rr = kv.v_count % d.t
    v = ops.rotate(value, -rr) if rr else ops.copy(value)
    ops.bootstrap(v)
    v = im_cleanse(ops, v)
    keys = [("v.lane", i, rr) for i in range(d.d_head_real)]
    tmps = rt.mult_masks(v, keys, [lambda i=i: vlane_mask(d, i, rr, 0.5) for i in range(d.d_head_real)])
    for i, tmp in enumerate(tmps):
        lane = ((kv.v_count // d.t) - i + d.d_head) % d.d_head
        if kv.v_lanes[lane] is None:
            kv.v_lanes[lane] = ops.copy(tmp)  # clone on first write (cachemir_kv_cache.cu)
        else:
            ops.inplace_add(kv.v_lanes[lane], tmp)
    kv.v_count += 1


def cache_kv_push_pair(rt, kv: KVCache, key, value, rope=None, pos=None):
    """cachemir_kv_cache.cu, the complex-payload arm (CKKS_COMPLEX=1, "Mode-A"): K
    and V are packed as K + iV, refreshed by ONE bootstrap and split by conjugation. The K
    mask carries an extra 0.5 (its 2 Re doubling happens before the pack), the V lanes are
    selected on the imaginary axis (2i V times -0.5 i = V)."""
    ops, d = rt.ops, rt.dims
    m = rope_mask(rt, key, "kpush.tok0h.c", lambda: 0.5 * real_head_half_mask(d), rope, pos)
    r = ops.rotate(m, -(kv.k_count % d.t))
    rr = kv.v_count % d.t
    v = ops.rotate(value, -rr) if rr else ops.copy(value)
    r = im_cleanse(ops, r)
    v = im_cleanse(ops, v)
    P = ops.add(r, ops.mult_i(v))                      # K + i V (monomial)
    ops.bootstrap(P)
    conj = ops.conjugate(P)
    r = ops.add(P, conj)                               # 2 Re(P) = K   (the mask was x0.5)
    v = ops.sub(P, conj)                               # 2i Im(P) = 2i V
    if kv.k_count % d.t == 0:
        kv.k_groups.append(ops.copy(r))
    else:
        ops.inplace_add(kv.k_groups[-1], r)
    kv.k_count += 1
    keys = [("v.lane.c", i, rr) for i in range(d.d_head_real)]
    tmps = rt.mult_masks(v, keys, [lambda i=i: complex_vlane_mask(d, i, rr) for i in range(d.d_head_real)])
    for i, tmp in enumerate(tmps):
        lane = ((kv.v_count // d.t) - i + d.d_head) % d.d_head
        if kv.v_lanes[lane] is None:
            kv.v_lanes[lane] = ops.copy(tmp)
        else:
            ops.inplace_add(kv.v_lanes[lane], tmp)
    kv.v_count += 1


def qkt(rt, kv: KVCache, query, scale: float = 1.0, rope=None, pos=None):
    """cachemir_attention.cu: scores at slot g*tH + h*t + tok%t."""
    ops, d = rt.ops, rt.dims
    q = rope_mask(rt, query, "tok0", lambda: real_head_tok0_mask(d), rope, pos)
    q = rotsum_neg(ops, q, d.t)
    attn = None
    per = sm_periodic(rt, kv.k_count)
    for g, kg in enumerate(kv.k_groups):
        num_tok = min(d.t, kv.k_count - g * d.t)
        res = ops.mult(q, kg)
        res = rotsum(ops, res, d.tH, d.N)
        if per:
            res = ops.tag_reduce(res, d.tH)
        res = rt.mult_mask(res, *_group_mask_item(d, num_tok, g, per, scale))
        res = im_cleanse(ops, res)
        if attn is None:
            attn = res
        else:
            ops.inplace_add(attn, res)
    return attn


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


def _num_refresh(ops, x, n: int):
    """A numerator refresh of gs_num_refresh, the block's `n`-th: the scores are real (im_cleanse right before),
    so it takes the real route (one EvalMod chain)."""
    d = _num_raise(ops, n)
    if not d:
        return ops.bootstrap_real(x)
    fhe = ops.fhe
    old, fhe.raise_drop = getattr(fhe, "raise_drop", 0), d
    try:
        return ops.bootstrap_real(x)
    finally:
        fhe.raise_drop = old


# SM_NUM_RAISE="6:0:4,31:1:5": those numerator refreshes (block:which of the block's:d) raise d composite levels below the
# top, as KV_PUSH_RAISE does for the K/V push: they land 2 d levels deeper, where the rounds after them have the slack
# (PLAN_RAISE_DELIB's probe, scripts/utils/delib_drops.py)
def _num_raise(ops, n: int) -> int:
    spec = os.environ.get("SM_NUM_RAISE", "")
    if not spec:
        return 0
    b = _block_of(ops.fhe)
    for e in filter(None, spec.split(",")):
        eb, en, ed = (int(v) for v in e.split(":"))
        if (eb, en) == (b, n):
            return ed
    return 0


def _block_of(fhe) -> int:
    """The block of the step under way (the scope `blk<b>`), -1 outside one."""
    for st in getattr(fhe, "steps", None) or ():
        m = re.fullmatch(r"blk(\d+)", str(st))
        if m:
            return int(m.group(1))
    return -1


def _gs_num_first(cfg: SoftmaxCfg) -> int:
    """SoftmaxCfg.gs_num_first: the first reciprocal round gs_num folds (earlier rounds keep their product)."""
    return int(getattr(cfg, "gs_num_first", 0) or 0)


def first_iters(cfg: SoftmaxCfg, lean: bool) -> int:
    """The first division's Goldschmidt count: the refine rounds renormalize after it, so
    SM_GS_FIRST runs it at the config's gs_iters_first when there is one."""
    return cfg.gs_iters_first if lean and cfg.gs_iters_first else cfg.gs_iters_scaled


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


def softmax_v(rt, kv: KVCache, probs):
    """cachemir_attention.cu: sum_i V_lane_i * rotate(P, i*tH), token reduction,
    im_cleanse and the tok0 half mask."""
    ops, d = rt.ops, rt.dims
    per = sm_periodic(rt, kv.k_count)
    if per and _general(rt):
        # SM_PERIODIC=2 (every Gp): the lanes of each class i mod Gp summed, one product per class
        with _gp_scope(rt, per):
            vs = [None] * per
            for i, lane in enumerate(kv.v_lanes[:d.d_head_real]):
                r = i % per
                if vs[r] is None:
                    vs[r] = ops.copy(lane)
                else:
                    ops.inplace_add(vs[r], lane)
        res = ops.mult(vs[0], probs)
        with _gp_scope(rt, per):
            if per > 1:
                ops.mult_add_many(res, vs[1:], ops.rotate_many(probs, [r * d.tH for r in range(1, per)]))
        res = _gp_out(rt, res)
        res = rotsum(ops, res, 1, d.t)
        res = im_cleanse(ops, res)
        return rt.mult_mask(res, "tok0.h", lambda: real_head_half_mask(d))
    if per:
        # tH-periodic scores: every rotate(P, i tH) is P, so the lane products collapse into one with the summed lanes
        vs = ops.copy(kv.v_lanes[0])
        for lane in kv.v_lanes[1:d.d_head_real]:
            ops.inplace_add(vs, lane)
        res = ops.mult(vs, probs)
        res = rotsum(ops, res, 1, d.t)
        res = im_cleanse(ops, res)
        return rt.mult_mask(res, "tok0.h", lambda: real_head_half_mask(d))
    res = ops.mult(kv.v_lanes[0], probs)
    shifted = ops.rotate_many(probs, [i * d.tH for i in range(1, d.d_head_real)])  # hoisted
    ops.mult_add_many(res, kv.v_lanes[1:d.d_head_real], shifted)                   # one relin
    res = rotsum(ops, res, 1, d.t)
    res = im_cleanse(ops, res)
    return rt.mult_mask(res, "tok0.h", lambda: real_head_half_mask(d))


# KV_PUSH_RAISE="4:1,5:1": the K/V push refresh of those blocks raises d composite levels below the top (the dense
# route's raise variant; FIDESLIB_BTS_RAISE_DROPS must list d): it lands 2 d levels deeper, where the attention has the
# slack (the planner's deliberate-drop probe, PLAN_RAISE_DELIB). The capture lands it there too (CapFhe.raise_drop)
# (read at the call: the served handler exports the plan's runtime line after importing this module)
def _kv_raise(rt) -> int:
    spec = os.environ.get("KV_PUSH_RAISE", "")
    if not spec:
        return 0
    table = {int(b): int(d) for b, d in (e.split(":") for e in spec.split(",") if e)}
    return table.get(_block_of(rt.ops.fhe), 0)


def kv_push(rt, kv, payload, q=None, rope=None, pos=None):
    d = _kv_raise(rt)
    if not d:
        return _kv_push(rt, kv, payload, q, rope=rope, pos=pos)
    fhe = rt.ops.fhe
    old = getattr(fhe, "raise_drop", 0)
    fhe.raise_drop = d
    try:
        return _kv_push(rt, kv, payload, q, rope=rope, pos=pos)
    finally:
        fhe.raise_drop = old


def _kv_push(rt, kv, payload, q=None, rope=None, pos=None):
    """Push one token into the caches: `payload` is the fused K + iV linear output (a ComplexKVCache) or (k, v).
    `q` (QKV_LANES): the Q linear output riding the same refresh; the refreshed Q is returned (else None).
    A cache with a `payload_log` list (the fake's prefix run) also keeps a copy of the payload's slot vectors, to
    replay the pushes on another session (driver.ImplModel.replay_kv_pushes; a replay pushes without Q, which
    leaves the K / V lanes and their levels as they are). `rope` / `pos`: RoPE of K at position `pos`."""
    ops = rt.ops
    log = getattr(kv, "payload_log", None)
    if log is not None:
        import numpy as np
        vec = lambda c: np.array(getattr(c, "vec", c))
        log.append(vec(payload) if isinstance(kv, ComplexKVCache) else tuple(vec(c) for c in payload))
    if isinstance(kv, ComplexKVCache):
        return cache_kv_push_packed_complex(rt, kv, payload, q, rope=rope, pos=pos)
    elif ops.complex_payload:
        cache_kv_push_pair(rt, kv, *payload, rope=rope, pos=pos)   # one bootstrap for K and V
    else:
        cache_k_push(rt, kv, payload[0], rope=rope, pos=pos)
        cache_v_push(rt, kv, payload[1])


def mha(rt, x, w, kv, sm_cfg: SoftmaxCfg, rope: Rope | None = None, pos: int | None = None,
        pre_linear=None, pre_out=None, score_map=None, k0=None):
    """src/model/mha.cu: qkv -> cache push -> attention core -> out projection.
    ``w`` has .q .k .v .out (EncodedLinear), or .kv (the fused K + iV linear) and .q for
    the cachemir_complex packing, whose ``kv`` is a ComplexKVCache. ``rope``: rotary position
    embedding of q and K at position ``pos`` (folded into their selection masks). ``pre_linear``:
    called on the qkv projection's input after its refresh hint (e.g. a level drop that runs the
    projection at the bottom of the chain), ``pre_out`` on the out projection's. ``score_map(rt, scores, alpha,
    beta, mask=None)``: applied to the scores before the softmax, which come as alpha s under SM_FOLD (Gemma-2's logit
    soft-cap); it needs real scores, so not with pair_heads. A softmax centred on key 0 under a score map centres
    after it (_centre_mapped): the K cache stays raw, and `k0` = (name, key 0's K slot vector: public, the BOS) gives
    key 0's scores (_ref0_score)."""
    if rope is not None and pos is None:
        raise ValueError("mha: RoPE needs the token position")
    rp = dict(rope=rope, pos=pos)
    ops = rt.ops
    tap = getattr(rt, "tap", None) or (lambda name, ct: None)     # debug hook (the model's taps)
    cplx = isinstance(kv, ComplexKVCache)
    if not cplx:
        uncentred_only(sm_cfg, "mha on the real packing")
        if getattr(sm_cfg, "pair_heads", 0):
            raise ValueError("pair_heads needs the complex-packed decode (complex_qkt)")
    qkvl = cplx and getattr(ops, "kv_lanes", False) and getattr(ops, "qkv_lanes", False)
    with rt.step("qkv"):
        # QKV_LANES: the hint fires only past the session limit; at or under it the linear runs on the LayerNorm
        # output as is and its output, K, V and Q on three token lanes, is what the push refreshes (one unit deeper:
        # the lane masks), at the top of the envelope
        ops.bootstrap_hint(x, ops.headroom(0 if qkvl else 1), True)
        if pre_linear is not None:
            x = pre_linear(x)
        if cplx and w.q is None:          # Q rides K's padding heads (weights.q_pad_heads): one linear
            if not qkvl:
                raise ValueError("mha: Q on K's padding heads needs KV_LANES + QKV_LANES")
            P, q = linear(rt, x, w.kv), QPad(w.q_pad)
        elif cplx:
            P, q = linear_multi(rt, x, [w.kv, w.q])
        else:
            k, v, q = linear_multi(rt, x, [w.k, w.v, w.q])
    if not isinstance(q, QPad):
        tap("attn.q", q)
    tap("attn.kv", P if cplx else k)
    with rt.step("kv_push"):
        if qkvl:
            q = kv_push(rt, kv, P, q, **rp)
        else:
            kv_push(rt, kv, P if cplx else (k, v), **rp)
    return attend(rt, q, kv, w, sm_cfg, rope, pos, pre_out, score_map, k0)


def attend(rt, q, kv, w, sm_cfg: SoftmaxCfg, rope: Rope | None = None, pos: int | None = None, pre_out=None,
           score_map=None, k0=None):
    """mha's attention core on the query `q` (its linear's output) and the cache `kv`: q.K^T -> (score map) ->
    softmax -> P.V -> out projection (w.out). mha runs it after the push; a cross-attention (impl.cross_attention) on
    a cache the encoder filled."""
    rp = dict(rope=rope, pos=pos)
    ops = rt.ops
    tap = getattr(rt, "tap", None) or (lambda name, ct: None)
    cplx = isinstance(kv, ComplexKVCache)
    # the q.K^T issues one product per cache group: its op count is the cache's shape
    shape = (f"{len(kv.k_buckets)}x{len(kv.k_pend)}" if cplx else f"{len(kv.k_groups)}") \
        if getattr(rt, "scoped_names", False) else None
    if shape and cplx and kdiag_at(rt, kv.k_count):     # by diagonal: the period read (_kdiag_qkt)
        shape = f"d{max(sm_periodic(rt, kv.k_count), 2 * _KDIAG_B)}"
    post = score_map is not None and bool(getattr(sm_cfg, "ref_keys", ()))      # centred after the map
    if post and not (cplx and _ref_sink_only(sm_cfg) and k0 is not None):
        raise ValueError("mha: centring after a score map needs the complex-packed decode, key 0 (sink) only and "
                         "key 0's K (k0)")
    sq = cplx and bool(getattr(sm_cfg, "shift_quad", ()))
    if sq and (post or not sm_periodic(rt, kv.k_count)):
        raise ValueError("shift_quad: periodic scores, no centring after a score map")
    if post or sq:
        with rt.step("qprep"):             # the query outside the shape-named q.K^T step (_ref0_score, _shift_quad read it)
            q = qkt_query(rt, q, sm_cfg, kv.k_count, rope, pos)
    with rt.step("qkt", shape=shape):
        a = _map_in_scale(score_map, sm_fold_affine(rt, sm_cfg)[0])
        if post:
            _ref_check(rt.dims, sm_cfg, kv.k_count)
            scores = complex_qkt(rt, kv, q, a, cfg=sm_cfg, ref0=True, prepared=True, **rp)
        else:
            scores = complex_qkt(rt, kv, q, a, cfg=sm_cfg, prepared=sq, **rp) if cplx else qkt(rt, kv, q, a, **rp)
        folded = bool(getattr(ops, "sm_fold", False))
    if sq:
        with rt.step("qshift"):
            scores = _shift_quad(rt, scores, q, sm_cfg, kv.k_count, a)
    if post:
        with rt.step("ref0"):              # key 0's scores, outside the shape-named q.K^T step
            r0 = _ref0_score(rt, q, k0[1], kv.k_count, a, ("sm.ref0.k0", k0[0]))
    tap("attn.q_pushed", q)
    tap("attn.scores", scores)
    if score_map is not None:
        if cplx and _pair(rt, sm_cfg, kv.k_count):
            raise ValueError("mha: a score map needs unpaired scores (pair_heads = 0)")
        with rt.step("score_map"):
            affine = sm_fold_affine(rt, sm_cfg)
            scores = score_map(rt, scores, *affine)
            if post:
                scores = _centre_mapped(rt, scores, r0, score_map, affine, kv.k_count)
        tap("attn.scores_mapped", scores)
    beside = cplx and folded and _pv_beside(rt, sm_cfg, kv.k_count)
    with rt.step("softmax"):
        probs = softmax_thor(rt, scores, sm_cfg, kv.k_count, folded, beside)
        probs, recip = probs if beside else (probs, None)
        if getattr(sm_cfg, "probs_refresh", 0) and not beside:
            # SoftmaxCfg.probs_refresh: the probabilities (real, at most 1) refreshed, the out projection and the next
            # RMSNorm then fit the window after it
            ops.bootstrap_real(probs)
    tap("attn.probs", probs)
    with rt.step("softmax_v"):
        x = complex_softmax_v(rt, kv, probs, _key_lanes(rt.dims, sm_cfg, kv.k_count),
                              pair=_pair(rt, sm_cfg, kv.k_count), recip=recip) if cplx else softmax_v(rt, kv, probs)
    tap("attn.pv", x)
    with rt.step("out_proj"):
        ops.bootstrap_hint(x, ops.headroom(1), True)
        if pre_out is not None:
            x = pre_out(x)
        return linear(rt, x, w.out)


_GQA_MERGE = os.environ.get("LLAMA_GQA_MERGE", "1") not in ("", "0")


def _gqa_psel(d: Dims, G: int, g: int):
    """tH blocks b with b % G == g (query head g of a merged GQA softmax)."""
    return ((np.arange(d.N) // d.tH) % G == g).astype(np.float64)


def gqa_dims(d: Dims, G: int) -> Dims:
    """Un-expanded K / V geometry for G query groups: hid / G channels, G times the token lanes."""
    return Dims(d.N, d.hid // G, d.dim // G, d.H // G, d.H_real // G, d.E, d.E_real, head_real=d.head_real)


def mha_gqa(rt, sub, G: int, x, w, kv, sm_cfg: SoftmaxCfg, rope: Rope | None = None, pos: int | None = None,
            pre_linear=None, pre_out=None, score_map=None):
    """mha on an un-expanded (GQA) K / V cache held by the sub-runtime `sub` (gqa_dims). A softmax centred on key 0
    takes the K side's centring (each query head's scores minus its own key-0 score); the self / previous-key
    references need the expanded cache."""
    if score_map is not None and getattr(sm_cfg, "ref_keys", ()):
        raise ValueError("mha_gqa: a softmax centred after a score map runs on mha (expanded K / V)")
    if getattr(sm_cfg, "ref_keys", ()) and not _ref_sink_only(sm_cfg):
        raise ValueError("mha_gqa: reference-key centring on the self / previous key needs the expanded cache")
    if rope is not None and pos is None:
        raise ValueError("mha: RoPE needs the token position")
    rp = dict(rope=rope, pos=pos)
    ops, d = rt.ops, rt.dims
    qkvl = getattr(ops, "kv_lanes", False) and getattr(ops, "qkv_lanes", False)
    with rt.step("qkv"):
        ops.bootstrap_hint(x, ops.headroom(0 if qkvl else 1), True)
        if pre_linear is not None:
            x = pre_linear(x)
        P, q = linear_multi(rt, x, [w.kv, w.q])
    qs = [q] + [ops.rotate(q, g * d.t) for g in range(1, G)]
    with rt.step("kv_push"):
        if qkvl:
            qs = kv_push(sub, kv, P, qs, **rp)
        else:
            kv_push(sub, kv, P, **rp)
    a = _map_in_scale(score_map, sm_fold_affine(sub, sm_cfg)[0])
    folded = bool(getattr(ops, "sm_fold", False))
    outs = []
    per = sm_periodic(sub, kv.k_count)
    if _GQA_MERGE and per == 1 and G * sub.dims.tH <= sub.dims.N:
        # one softmax for all G heads (tH block b: head b % G, tags G tH-periodic); P split per head for P.V
        shape = f"{len(kv.k_buckets)}x{len(kv.k_pend)}" if getattr(rt, "scoped_names", False) else None
        with rt.step("qkt", shape=shape):
            scores = None
            for g in range(G):
                s_g = complex_qkt(sub, kv, qs[g], a, merge=(G, g), cfg=sm_cfg, **rp)
                scores = s_g if scores is None else ops.add(scores, s_g)
            scores = ops.tag_reduce(scores, G * sub.dims.tH)
        if score_map is not None:       # mha's score map (the soft-cap), on the merged scores
            with rt.step("score_map"):
                scores = score_map(sub, scores, *sm_fold_affine(sub, sm_cfg))
        sub.gq_merge = G
        try:
            with rt.step("softmax"):
                probs = softmax_thor(sub, scores, sm_cfg, kv.k_count, folded)
        finally:
            sub.gq_merge = 1
        for g in range(G):
            with rt.step(f"g{g}"):
                with rt.step("softmax_v"):
                    d_s = sub.dims
                    p = sub.mult_mask(probs, ("gqa.psel", G, g), lambda g=g: _gqa_psel(d_s, G, g))
                    p = ops.tag_reduce(rotsum(ops, p, d_s.tH, G * d_s.tH), d_s.tH)
                    outs.append(complex_softmax_v(sub, kv, p, _key_lanes(d_s, sm_cfg, kv.k_count)))
        G_loop = 0
    else:
        G_loop = G
    for g in range(G_loop):
        with rt.step(f"g{g}"):
            shape = f"{len(kv.k_buckets)}x{len(kv.k_pend)}" if getattr(rt, "scoped_names", False) else None
            with rt.step("qkt", shape=shape):
                scores = complex_qkt(sub, kv, qs[g], a, cfg=sm_cfg, **rp)
            if score_map is not None:
                with rt.step("score_map"):
                    scores = score_map(sub, scores, *sm_fold_affine(sub, sm_cfg))
            with rt.step("softmax"):
                probs = softmax_thor(sub, scores, sm_cfg, kv.k_count, folded)
            with rt.step("softmax_v"):
                outs.append(complex_softmax_v(sub, kv, probs, _key_lanes(sub.dims, sm_cfg, kv.k_count),
                                              pair=_pair(sub, sm_cfg, kv.k_count)))
    with rt.step("gather"):
        x = outs[0]
        for g in range(1, G):
            ops.inplace_add(x, ops.rotate(outs[g], -g * d.t))
    with rt.step("out_proj"):
        ops.bootstrap_hint(x, ops.headroom(1), True)
        if pre_out is not None:
            x = pre_out(x)
        return linear(rt, x, w.out)


def complex_attention_step_masks(rt, cfg: SoftmaxCfg, kc: int, pos_in_group: int | None, buckets: int | None = None):
    """The per-step masks of the cachemir_complex attention at cache count `kc`: the softmax
    masks, the even / odd group masks of the complete K buckets plus the pending groups',
    and the V pair masks of the push at `pos_in_group` (None: no push, a cache filled once). `buckets`: the cache's
    K buckets (default: a pushed cache's, kc // 2t; a filled cache pairs every group, impl.cross_attention)."""
    d = rt.dims
    per = sm_periodic(rt, kc)
    affine = sm_fold_affine(rt, cfg)
    pair = _pair(rt, cfg, kc)
    hp = _hp(rt)
    items = (_softmax_mask_items(d, cfg, kc, per, affine, pair, hp) + _fold_mask_items(rt, cfg, kc)
             + _ref_step_items(d, cfg, kc, affine[0], pair))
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
    for p in range(d.d_head_real // 2):
        i_re = ((c - 2 * p) % d.d_head + d.d_head) % d.d_head
        i_im = ((c - 2 * p - 1) % d.d_head + d.d_head) % d.d_head
        items.append(_vpair_item(d, i_re, i_im, rr, getattr(rt.ops, "kv_lanes", False)))
    return items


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
