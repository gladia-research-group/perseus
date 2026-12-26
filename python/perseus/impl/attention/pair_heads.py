"""Two heads per t-lane block (SoftmaxCfg.pair_heads): the paired layout of the scores, their masks and the summed V."""
from __future__ import annotations

import numpy as np

from ..layout import pair_offsets, pair_pack_mask, pair_pos, pair_tx
from .score_layout import _key_lanes, sm_periodic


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
