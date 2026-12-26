"""Head-half pack (SM_HEAD_PACK=1; Gemma-2-2B: 8 heads in 16 head slots): two key groups per head-slot block."""
from __future__ import annotations

import os

import numpy as np

from ..layout import qkt_group_mask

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
    from ..layout import _tile_tH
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
