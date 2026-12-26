"""Sixteen images a run, two to a complex ciphertext and every ciphertext full at every resolution (maps/batch.py): one
plaintext product, and one refresh, serve all the images of a ciphertext."""
from __future__ import annotations

import numpy as np

from ..maps.batch import BGeom, apply_lanes, batch_conv_map
from ..maps.linear import triples_map
from ..maps.pairs import join, split
from .base import Layout, step


class Batch(Layout):
    half = 2.0              # the split into the real and imaginary parts doubles
    batch = 16

    def __init__(self, arch, slots=1 << 15):
        super().__init__(arch, slots)
        self.P, self.geoms = self.batch // 2, {}
        for s, (C, H, g) in arch.shapes().items():
            pairs = min(self.P, slots // (C * H * H))           # a ciphertext's
            self.geoms[s] = BGeom(self.P, C, H, g, ppc=pairs, pair_sub=min(pairs, g * g), grid=arch.size, slots=slots)
        self.geoms["input"] = BGeom(self.P, arch.colours, arch.size, 1, ppc=self.geoms["stem"].ppc, grid=arch.size, slots=slots)

    def geom(self, site):
        return self.geoms[site]

    def conv(self, Wb, src, dst, stride, name):
        return batch_conv_map(*Wb, self.geoms[src], self.geoms[dst], stride, name=name)

    def head(self, W, b, s, empty):
        """Every pair's pixel sums at its channels' pixel (0, 0), then the fc to the first blocks, the pair's place kept.
        A full grid: no slot is without a pixel."""
        g, O = self.geoms[self.arch.sites[-1]], len(b)
        self.sums = [g.g * k * r for k in (1 << i for i in range(g.H.bit_length() - 1)) for r in (1, g.grid)]
        p, o, c = (a.reshape(-1) for a in np.meshgrid(np.arange(self.P), np.arange(O), np.arange(g.C), indexing="ij"))
        self.out = g.pos(np.arange(self.P)[:, None], np.arange(O)[None, :])     # (pair, class) -> slot
        bias = np.zeros(self.slots, dtype=np.complex128)
        bias[self.out] = (1 + 1j) * np.asarray(b)[None, :]
        W = W * (np.reshape(s, (1, -1)) if np.ndim(s) else s) / g.H ** 2
        self.fc = triples_map(self.out[p, o], g.pos(p, c), W[o, c], self.slots, name="fc", bias=bias)

    def constant(self, site, v):        # the images are alike: one plaintext for every ciphertext
        g = self.geoms[site]
        return g.pack(np.broadcast_to(np.reshape(v, (-1, 1, 1)), (self.batch, g.C, g.H, g.H)))[0]

    def head_maps(self):
        return [self.fc]

    def rotations(self):
        return set(self.fc.rotations()) | set(self.sums) | {1 << i for i in range(10)}

    def encode(self, x):
        return self.geoms["input"].pack(x)

    def logits(self, vals):
        z = np.asarray(vals[0])[self.out]
        return np.stack([z.real, z.imag], 1).reshape(self.batch, -1)

    def apply(self, ops, conv, xs):
        return apply_lanes(ops, conv, xs)

    def activate(self, ops, xs, site, act, gain, shift, last=False):
        with step(ops, "relu"):         # split and join too, so every refresh is on a complex ciphertext
            ys = [y for x in xs for y in join(ops, act(ops, split(ops, x), site, gain, geom=self.geoms[site]))]
            return ys if shift is None else [ops.add_pt(y, shift, key=f"relu.{site}") for y in ys]

    def run_head(self, ops, xs):
        x = xs[0]
        for s in self.sums:
            x = ops.add(x, ops.rotate(x, s))
        return self.fc.apply(ops, [x])
