"""The diagonal K cache (SM_KDIAG): masks, the push into it and its q.K^T."""
from __future__ import annotations

import contextlib
import math
import os

import numpy as np

from .. import kv_homes
from ..poly import rotsum
from .head_pack import _hp
from .score_layout import _gp_scope, sm_periodic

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
