"""The K/V cache pushes (src/packing/cachemir/cachemir_kv_cache.cu): refresh, masks, rotation to the
token's lane, bucketing."""
from __future__ import annotations

import contextlib
import os

import numpy as np

from ..layout import (
    complex_vlane_mask,
    qkv_axis_mask,
    real_head_half_mask,
    real_head_tok0_mask,
    stride_mask,
    vlane_mask,
    vpair_mask_complex,
)
from ..poly import im_cleanse
from .caches import ComplexKVCache, KVCache
from .diagonal import _KDIAG_FROM, _kdiag_push, _kdiag_scope, kdiag_at
from .head_pack import _hp
from .raises import _kv_raise
from .reference import _ref_push
from .rope import rope_mask


def _vpair_item(d, i_re: int, i_im: int, rr: int, kv_lanes: bool):
    """The V pair selector of a push: on 2 V_raw (scale 0.5), or on V_raw itself under KV_LANES (scale 1)."""
    if kv_lanes:
        return ("v.cpc.l", i_re, i_im, rr), lambda: vpair_mask_complex(d, i_re, i_im, rr, 1.0)
    return ("v.cpc", i_re, i_im, rr), lambda: vpair_mask_complex(d, i_re, i_im, rr)


def _vfold_item(d, c: int, p: int, rr: int, P: int, kv_lanes: bool):
    """The selector of the summed V bucket p (caches.v_fold): the pair selectors of p, p + P / 2, .. as one mask over their
    number F = d_head / P, on V times F (_vfold_in). Their blocks are N / F slots apart, so the encodings of the pair
    selectors agree on every F-th coefficient and cancel, rounded, on the others: F times the encoding of this mask is the sum of
    theirs, word for word."""
    F = d.d_head // P

    def build():
        i = c - 2 * p
        return sum(_vpair_item(d, (i - f * P) % d.d_head, (i - 1 - f * P) % d.d_head, rr, kv_lanes)[1]() for f in range(F)) / F
    return ("v.cpf.l" if kv_lanes else "v.cpf", (c - 2 * p) % P, P, rr), build


def _v_items(d, c: int, rr: int, kv_lanes: bool, fold: int):
    """The selectors of a push into group c on lane rr, one a V bucket (`fold`: caches.v_fold's period)."""
    if fold:
        return [_vfold_item(d, c, p, rr, fold, kv_lanes) for p in range(fold // 2)]
    return [_vpair_item(d, (c - 2 * p) % d.d_head, (c - 2 * p - 1) % d.d_head, rr, kv_lanes)
            for p in range(d.d_head_real // 2)]


def _vfold_in(rt, v, P: int):
    """V (the push's own ciphertext) times F = d_head / P by doublings (no level), in a step of its own: the push's other
    names stay the plan's. A pending rescale is paid first (the selector products pay it either way): the rescale of a
    double rounds differently, and every residue of a summed bucket is the sum of the buckets it replaces. The refresh
    lands with one (a deliberate refresh is not realized); a planned V level (level_to) pays it before, and nothing is
    added there."""
    ops, F = rt.ops, rt.dims.d_head // P
    with rt.step("vfold") if hasattr(ops, "inf") else contextlib.nullcontext():
        if getattr(ops, "noise_deg", lambda a: 1)(v) == 2:
            # Capture must record the level change. Eager backends pay it directly.
            v = ops.level_to(v, ops.level(v) + ops.unit) if hasattr(ops.fhe, "level_to") else ops.realize(v)
        while F > 1:
            v, F = ops.add(v, v), F // 2
    return v


class QPad:
    """mha's Q when it rides K's padding heads in the fused K + iV linear (weights.q_pad_heads): the push takes it out
    of the refreshed payload, `heads` head slots down."""
    def __init__(self, heads: int):
        self.heads = int(heads)


class QAxis:
    """mha's Q when it is the real axis of one fused Q + i (K, V) linear (weights.fuse_qkv), K on the odd and V on the even
    ones of every group of `G` query heads that share a K / V head."""
    def __init__(self, G: int):
        self.G = int(G)


def _split_qkv(rt, P):
    """The fused Q + i (K, V) output as the push's real payload: K on token lane 0, V on 1, Q on 2, K and V on every query
    head. -i P / 2 = (K, V) / 2 - i Q / 2 is masked to its odd heads (K) and its even ones (V); K comes up from head h + 1,
    V goes down to it, and Q is what the imaginary axes of both hold. ONE conjugation at the end takes twice the real part:
    every imaginary leftover goes there, right before the refresh. One level, as the unfused split, and only rotations the
    push and the linears already have: V's move by a head and a lane, -t - 1, is -2 (which Q needs too) then -(t - 1)."""
    ops, d = rt.ops, rt.dims
    K, V = rt.mult_masks(ops.mult_i(P), [("kv.axis", 1), ("kv.axis", 0)],
                         [lambda: qkv_axis_mask(d, True, -0.5), lambda: qkv_axis_mask(d, False, -0.5)])
    K_up, K2 = ops.rotate_many(K, [d.t, -2])
    V1, V2 = ops.rotate_many(V, [-1, -2])
    X = ops.add(K, K_up)
    X = ops.add(X, V1)
    X = ops.add(X, ops.rotate(V2, 1 - d.t))
    X = ops.add(X, ops.mult_i(ops.add(K2, V2)))
    return ops.add(X, ops.conjugate(X))


def _split_kv(rt, P):
    """The fused K + iV output as the push's real payload: K on token lane 0, V on lane 1."""
    ops, d = rt.ops, rt.dims
    conj = ops.conjugate(P)
    Kc = rt.mult_mask(ops.add(P, conj), "kv.lane0", lambda: stride_mask(d.N, d.hid, d.t, 0.5))   # K_raw
    Vc = rt.mult_mask(ops.mult_i(ops.sub(conj, P)), "kv.lane0", lambda: stride_mask(d.N, d.hid, d.t, 0.5))
    return ops.add(Kc, ops.rotate(Vc, -1))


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
    2 and comes back refreshed, on lane 0 (the one refresh serves Q, K and V). A QAxis: `P_in` holds Q too (_split_qkv).
    A centred cache (kv.centre) takes K minus key 0, held in kv.k_ref from the first token."""
    ops, d = rt.ops, rt.dims
    kvl = getattr(ops, "kv_lanes", False)
    kd = kdiag_at(rt, kv.k_count + 1)
    q_out = None
    axis = q if isinstance(q, QAxis) else None
    if axis is not None:
        if not kvl:
            raise ValueError("Q on the real axis of the K, V linear needs KV_LANES (one refresh for K, V and Q)")
        q = None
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
        if axis is not None:
            X = _split_qkv(rt, P_in)
        else:
            X = _split_kv(rt, P_in)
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
        if axis is not None:
            q_out = ops.rotate(X, 2)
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
    keys, builds = [], []
    if kv.v_fold:
        # the fold's period counts the groups a bucket index walks: packed ones under SM_HEAD_PACK (c // 2 above, two groups
        # each on their own head slots), whose scores' period (sm_periodic over the even half) reaches it at twice the keys
        cap = kv.v_fold * d.t * (2 if hp else 1)
        if kv.v_count >= cap:
            raise ValueError(f"KV_V_FOLD={kv.v_fold} holds {cap} keys")
        v = _vfold_in(rt, v, kv.v_fold)
    for key, build in _v_items(d, c, rr, kvl, kv.v_fold):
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
        if isinstance(q, QAxis):
            raise ValueError("a replayed push has no Q: not from a fused Q + i (K, V) payload")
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
