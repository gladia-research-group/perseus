"""q.K^T on the K caches (src/algorithms/attention/cachemir/cachemir_attention.cu)."""
from __future__ import annotations

import os

from .. import kv_homes
from ..layout import real_head_tok0_mask
from ..poly import im_cleanse, rotsum, rotsum_neg
from .caches import ComplexKVCache, KVCache
from .diagonal import _kdiag_qkt, _kdiag_scale, _rescaled, kdiag_at
from .head_pack import _hp, _hp_group_item
from .pair_heads import _pack, _pack_rots, _pair
from .reference import _ref_broadcast, _ref_check, _ref_sink_only
from .rope import rope_mask
from .score_layout import _group_mask_item, _key_lanes, _odd_mask_item, sm_periodic
from .shift import _shift_check, _shift_quad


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
