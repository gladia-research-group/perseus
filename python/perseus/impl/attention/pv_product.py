"""P.V on the V caches (src/algorithms/attention/cachemir/cachemir_attention.cu)."""
from __future__ import annotations

from ..layout import real_head_half_mask
from ..poly import im_cleanse, rotsum
from .caches import ComplexKVCache, KVCache
from .head_pack import _hp
from .pair_heads import _pair_v, _unpair_out
from .score_layout import _general, _gp_out, _gp_scope, sm_periodic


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
    n_pairs = len(kv.v_buckets) if kv.v_fold else d.d_head_real // 2
    per = sm_periodic(rt, kv.k_count)
    if kv.v_fold and not 1 <= per <= kv.v_fold:
        raise ValueError(f"KV_V_FOLD={kv.v_fold}: V summed over that period, the scores' is {per or 'none'} (SM_PERIODIC=2)")
    if pair and per != 1:
        raise ValueError("pair_heads needs tH-periodic scores of one group")
    # SM_PERIODIC=2 at Gp = 1 is the one-group layout: with a key window or paired heads it takes that path (the
    # classes' product is the summed buckets' one); without them the op stream stays the general one
    narrowed = per == 1 and (pair or 0 < int(lanes or 0) < d.t)
    if per and _general(rt) and not narrowed:
        # SM_PERIODIC=2 (every Gp, 1 included): pair j's rotation 2j tH only matters mod Gp, so the buckets of each
        # class are summed and each class takes one product (KV_V_FOLD: the pushes did the sums of the widest period)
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
