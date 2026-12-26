"""Rotary position embedding folded into the selection masks of q and K."""
from __future__ import annotations

import numpy as np

from ..layout import real_head_half_mask, real_head_tok0_mask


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
