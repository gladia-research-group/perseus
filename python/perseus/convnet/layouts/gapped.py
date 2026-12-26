"""One channel a block of slots, a strided conv leaving gaps (maps/gapped.py): ResNet-20 with the composite-sign ReLU."""
from __future__ import annotations

import numpy as np

from ..maps.gapped import GRID, ConvSpec, Geom, S, channel_sum, conv2d, head_geoms
from .base import Layout


class Gapped(Layout):
    def __init__(self, arch, slots=1 << 15, baby_steps=None):
        """`baby_steps` of every conv over the channel offsets (maps/gapped.ConvSpec.m; None: about their square root)."""
        super().__init__(arch, slots)
        if arch.size > GRID or arch.pool or arch.stem.stride != 1:
            raise ValueError(f"the gapped layout holds maps of at most {GRID} x {GRID} pixels, without a max pool")
        self.baby_steps = baby_steps
        self.geoms = {"input": Geom(arch.colours, arch.size, 1, slots)}
        self.geoms.update({s: Geom(C, H, g, slots) for s, (C, H, g) in arch.shapes().items()})

    def geom(self, site):
        return self.geoms[site]

    def conv(self, Wb, src, dst, stride, name):
        g = self.geoms[src]
        m = None if self.baby_steps is None else min(self.baby_steps, g.cpc)
        return ConvSpec.encode(*Wb, g, stride, m=m, name=name, go=self.geoms[dst])

    def head(self, W, b, s, empty):
        g = self.geoms[self.arch.sites[-1]]
        if np.any(empty):           # the sum runs over a channel's whole block
            b = b - W @ np.broadcast_to((S - g.H ** 2) / g.H ** 2 * np.asarray(empty), (g.C,))
        pooled, _ = head_geoms(g.C, len(b), self.slots)
        # one value of the scale for every channel, or one a channel (columns of W)
        m = None if self.baby_steps is None else min(self.baby_steps, pooled.cpc)
        self.fc = ConvSpec.encode(W[:, :, None, None] * (np.reshape(s, (1, -1, 1, 1)) / g.H ** 2), b, pooled, m=m, name="fc")

    def constant(self, site, v):
        g = self.geoms[site]
        return g.pack(np.broadcast_to(np.reshape(v, (-1, 1, 1)), (g.C, g.H, g.H)))

    def rotations(self):
        return set(self.fc.rotations()) | {1 << i for i in range(S.bit_length() - 1)}

    def encode(self, x):
        return self.geoms["input"].pack(x)

    def logits(self, vals):
        return self.fc.go.unpack(vals[:self.fc.go.n_ct])[:, 0, 0]

    def apply(self, ops, conv, xs):
        return conv2d(ops, xs, conv)

    def run_head(self, ops, xs):
        return conv2d(ops, channel_sum(ops, xs), self.fc)
