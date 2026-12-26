"""Per-lane moves and masks: cyclic lane rotations, RoPE at each lane's position, per-lane values."""
from __future__ import annotations

import numpy as np

from ..layout import lanes_mask, lanes_periodic


def lane_rotate(rt, x, e: int, site: str):
    """Lane i <- lane (i - e) mod t in every feature group (one level)."""
    ops, d = rt.ops, rt.dims
    if e == 0:
        return x
    N, t = d.N, d.t
    hi = rt.mult_mask(ops.rotate(x, -e), (site + ".hi", e),
                      lambda: lanes_mask(N, N // t, t, [1.0 if i >= e else 0.0 for i in range(t)]))
    lo = rt.mult_mask(ops.rotate(x, t - e), (site + ".lo", e),
                      lambda: lanes_mask(N, N // t, t, [1.0 if i < e else 0.0 for i in range(t)]))
    return ops.add(hi, lo)


def lane_rotate_all(rt, x, site, batch: int):
    """lane_rotate(x, e) for e = 1 .. t - 1, `batch` offsets per hoisted rotation call: {e: ct}."""
    ops, d = rt.ops, rt.dims
    N, t = d.N, d.t
    out = {}
    for e0 in range(1, t, batch):
        es = list(range(e0, min(t, e0 + batch)))
        rots = ops.rotate_many(x, [-e for e in es] + [t - e for e in es])
        for i, e in enumerate(es):
            hi = rt.mult_mask(rots[i], (site + ".hi", e),
                              lambda e=e: lanes_mask(N, N // t, t, [1.0 if j >= e else 0.0 for j in range(t)]))
            lo = rt.mult_mask(rots[len(es) + i], (site + ".lo", e),
                              lambda e=e: lanes_mask(N, N // t, t, [1.0 if j < e else 0.0 for j in range(t)]))
            out[e] = ops.add(hi, lo)
    return out


def rope_lanes(rt, x, rope, positions, site, perm=None):
    """RoPE of every lane at its own position: x cos + rotate(x, N/2) sin' (one level). `perm`: x's slot order as
    source slots of the dims-major layout (sinc.half_perm_slots: the CCMM's half-head view; partners still N/2 apart)."""
    ops, d = rt.ops, rt.dims
    pos = tuple(int(p) for p in positions)

    def vec(k):
        def build():
            out = np.zeros((d.d_head, d.H, d.t))
            for lane, p in enumerate(pos):
                out[:, :, lane] = rope.lane_cs(d, p)[k][:, None]
            v = out.reshape(-1)
            return v if perm is None else v[perm]
        return build
    hv = () if perm is None else ("hv",)
    a = rt.mult_mask(x, (site + ".c", pos) + hv, vec(0))
    b = rt.mult_mask(ops.rotate(x, d.N // 2), (site + ".s", pos) + hv, vec(1))
    return ops.add(a, b)


def _lane_vec(d, vals, fill=0.0, upper=None):
    """A per-query-lane value on every slot (t-periodic); 2t values: the second t on the second half of the heads
    (PF_SM_HPACK) or on the `upper` slots (PF_SM_KPACK: _kp_upper)."""
    if len(vals) <= d.t:
        return lanes_periodic(d.N, d.t, vals, fill)
    lo, hi = lanes_periodic(d.N, d.t, vals[:d.t], fill), lanes_periodic(d.N, d.t, vals[d.t:], fill)
    return np.where(_upper_heads(d) if upper is None else upper, hi, lo)


def _upper_heads(d):
    """(N,) bool: the slots of the second half of a group's heads."""
    return (np.arange(d.N) % d.tH) // d.t >= d.H // 2


def prefill_rot_steps(dims) -> set[int]:
    """Rotations the prefill adds to the decode band."""
    steps = set()
    for k in range(1, dims.t):
        steps |= {k, -k, dims.t - k}
    for k in range(1, dims.tp_E):
        steps |= {k, -k}
    r = dims.t
    while r < 512:                           # norm_all's region spread ladder
        steps.add(-r)
        r *= 2
    return {s % dims.N for s in steps if s % dims.N}
