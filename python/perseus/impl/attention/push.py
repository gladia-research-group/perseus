"""The K/V cache pushes (src/packing/cachemir/cachemir_kv_cache.cu): refresh, masks, rotation to the
token's lane, bucketing."""
from __future__ import annotations

import contextlib
import os

import numpy as np

from ..layout import (
    complex_vlane_mask,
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
