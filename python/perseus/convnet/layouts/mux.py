"""One image, one ciphertext at every resolution (maps/multiplexed.py), the copies of a map sharing the products of a conv: the
shipped ResNet-20. At gap 1 a block's inner activations run on copies shifted against each other (maps/copies.copy_map); from the
first strided stage on an activation keeps one copy, which rotations spread again (`table_map`), so every conv shares;
the imaginary part is one more reader everywhere (`FoldedMap`)."""
from __future__ import annotations

import numpy as np

from ..maps.copies import FoldedMap, copy_map, spread, table_map
from ..maps.geometry import MGeom, SkewGeom
from ..maps.linear import triples_map
from ..maps.multiplexed import conv_map
from .base import Layout, step

SPREAD = {4: (5, 10), 8: (9,)}      # channel blocks of a map -> the block steps that spread one copy to 4 / 2


class Mux(Layout):
    def __init__(self, arch, slots=1 << 15):
        super().__init__(arch, slots)
        grid, shapes, last, src = arch.size, arch.shapes(), arch.sites[-1], "stem"
        self.geoms = {"input": MGeom(arch.colours, arch.size, 1, grid, slots)}
        self.geoms.update({s: MGeom(C, H, g, grid, slots) for s, (C, H, g) in shapes.items()})
        # {site: the value its one copy is written at}: a block's end is halved, `FoldedMap.core` being half a conv
        self.one = {s: 0.5 for s in self.ends if shapes[s][2] >= 2 and s != last}
        for b in arch.blocks:
            for s in b.sites[:-1]:
                if src in self.one:
                    self.one[s] = 1.0
                else:
                    self.geoms[s] = SkewGeom(*shapes[s], grid, slots)
            src = b.sites[-1]

    def geom(self, site):
        return self.geoms[site]

    def conv(self, Wb, src, dst, stride, name):
        (W, b), g, go = Wb, self.geoms[src], self.geoms[dst]
        if src in self.one:
            return FoldedMap(table_map(W / self.one[src], b, g, spread(g.nb, SPREAD[g.nb], g.Q), go, stride, name=name))
        if isinstance(g, SkewGeom):
            return FoldedMap(copy_map(W, b, g, go, name=name))
        return FoldedMap(conv_map(W, b, g, go, stride, name=name))

    def head(self, W, b, s, empty):
        """Pixel sums by rotations (a full grid: no slot without a pixel), then the fc straight to slots 0 .. O-1."""
        g, O = self.geoms[self.arch.sites[-1]], len(b)
        self.sums = [g.g * k * r for k in (1 << i for i in range(g.H.bit_length() - 1)) for r in (1, g.grid)]
        q, u, v = g.chan_pos(np.arange(g.C))
        bias = np.zeros(self.slots)
        bias[:O] = b
        W = W * (np.reshape(s, (1, -1)) if np.ndim(s) else s) / g.H ** 2
        self.fc = FoldedMap(triples_map(np.repeat(np.arange(O), g.C), np.tile(q * g.S + u * g.grid + v, O), W.reshape(-1),
                                        self.slots, name="fc", bias=bias))

    def constant(self, site, v):
        g = self.geoms[site]
        return g.pack(np.broadcast_to(np.reshape(v, (-1, 1, 1)), (g.C, g.H, g.H)))

    def head_maps(self):
        return [self.fc]

    def rotations(self):
        sp = {-t * g.S % self.slots for g in (self.geoms[s] for s in self.one) for t in SPREAD[g.nb]}
        return sp | set(self.fc.rotations()) | set(self.sums) | {1 << i for i in range(10)}

    def encode(self, x):
        return self.geoms["input"].pack(x)

    def logits(self, vals):
        return np.real(np.asarray(vals[0]))[:self.arch.classes]

    def apply(self, ops, conv, xs):
        return conv.apply(ops, xs)

    def run_head(self, ops, xs):
        x = xs[0]
        for s in self.sums:
            x = ops.add(x, ops.rotate(x, s))
        return self.fc.apply(ops, [x])

    def expand(self, ops, xs, site):
        if site not in self.one:
            return xs
        x, g = xs[0], self.geoms[site]
        for t in SPREAD[g.nb]:
            x = ops.add(x, ops.rotate(x, -t * g.S))
        return [x]

    def residual(self, ops, conv, xs, shortcut, x, h):
        if x is h:
            return super().residual(ops, conv, xs, shortcut, x, h)
        u = conv.core(ops, xs[0])       # the input was spread: one sum over the copies serves both
        u = ops.add(u, h[0] if shortcut is None else shortcut.core(ops, x[0]))
        return [conv.finish(ops, u, () if shortcut is None else (shortcut,))]

    def activate(self, ops, xs, site, act, gain, shift, last=False):
        if site not in self.one:
            return super().activate(ops, xs, site, act, gain, shift, last)
        g, mask = self.geoms[site], np.zeros(self.slots)
        mask[:g.nb * g.S] = self.one[site]
        with step(ops, "relu"):
            y = act(ops, xs, site, gain, mask=mask)[0]
            return [y if shift is None else ops.add_pt(y, mask * shift[0], key=f"relu.{site}.0")]
