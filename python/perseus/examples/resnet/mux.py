"""ResNet-20 on one image, one ciphertext at every resolution (impl/mconv.py's multiplexed layout; model.py keeps the last
stage's 64 channels in two mostly empty ciphertexts). One image fills a quarter of the slots at most, the rest holds copies
of its channels, and the copies share each conv's products:

  - 32 pixels: a block's first ReLU runs on copies shifted against each other (`SkewGeom`), so its second conv lets
    every copy read other channels and adds them (`copy_map`);
  - 16 and 8 pixels: a ReLU keeps one copy (the mask rides its last constants, no level of its own) and rotations spread
    it to shifted copies with empty blocks between them (`SPREAD`), so both convs of a block share (`table_map`);
  - everywhere the imaginary part is one more reader (`FoldedMap`).

The network and weights of model.py, the ReLU of even_relu.py; `run.py` runs it (configs.json "conv": {"layout": "mux"})."""
from __future__ import annotations

import numpy as np

from perseus.impl.mconv import FoldedMap, MGeom, SkewGeom, conv_map, copy_map, spread, table_map, triples_map

from . import weights as R
from .even_relu import lp_shifts, per_channel
from .model import _step, relu_exact

GRID = 32
SPREAD = {4: (5, 10), 8: (9,)}      # channel blocks of a map -> the block steps that spread one copy to 4 / 2


class ResNet20Mux:
    def __init__(self, sd, act=relu_exact, slots=1 << 15, scales=None, lp=None):
        """`scales`: {site: B}, a float or one per channel; `lp`: the "lp" section, whose "shift" adds one constant per
        channel to each ReLU's output."""
        stem, blks, (fw, fb) = R.blocks(sd)
        self.act, self.slots, self.O = act, slots, len(fb)
        B = (lambda s: 1.0) if scales is None else (lambda s: scales[s])
        b_ = per_channel
        sc = lambda W, i, o: (W[0] * b_(i, (1, -1, 1, 1)) / b_(o, (-1, 1, 1, 1)), W[1] / b_(o, (-1,)))
        # an activation that feeds an identity shortcut is carried at the scale of the add it meets (model.py)
        prod = ["stem"] + [n + ".a2" for n, *_r in blks]
        carried = {p: B(p) for p in prod}
        for p, (n, _s, _1, _2, sh) in zip(prod, blks):
            if sh is None:
                carried[p] = B(n + ".a2")
        self.gain = {}
        for p in prod:
            g = np.atleast_1d(np.asarray(B(p)) / np.asarray(carried[p]))
            assert np.allclose(g, g[0], rtol=1e-6), (p, g)
            self.gain[p] = float(g[0])
        shift, self.shift = lp_shifts(lp), {}

        def const(site, g, by):
            if site in shift:
                v = shift[site] / by
                self.shift[site] = g.pack(np.broadcast_to(v[:, None, None], (g.C, g.H, g.H)))[0]
        self.g_in, g = MGeom(3, 32, 1, GRID, slots), MGeom(16, 32, 1, GRID, slots)
        self.stem = FoldedMap(conv_map(*sc(stem, 1.0, B("stem")), self.g_in, g, 1, name="stem"))
        const("stem", g, carried["stem"])
        s, self.blocks = carried["stem"], []
        self.one = {}       # {site: the mask's value} of the ReLUs that keep one copy: a2 halved, `FoldedMap.core` is half a conv
        for n, st, c1, c2, sh in blks:
            b1, b2 = B(n + ".a1"), B(n + ".a2")
            go = MGeom(c1[0].shape[0], g.H // st, g.g * st, GRID, slots)
            (W1, k1), (W2, k2) = sc(c1, s, b1), sc(c2, b1, b2)
            Ws, ks = (None, None) if sh is None else sc(sh, s, b2)
            ms, ga, spr = None, go, g.g >= 2
            if spr:
                tab = lambda q: spread(q.nb, SPREAD[q.nb], q.Q)
                m1 = table_map(2.0 * W1, k1, g, tab(g), go, st, name=n + ".c1")
                m2 = table_map(W2, k2, go, tab(go), go, name=n + ".c2")
                if sh is not None:
                    ms = table_map(2.0 * Ws, ks, g, tab(g), go, st, name=n + ".sc")
                self.one[n + ".a1"] = 1.0
            else:
                ga = SkewGeom(go.C, go.H, go.g, GRID, slots)
                m1 = conv_map(W1, k1, g, ga, st, name=n + ".c1")
                m2 = copy_map(W2, k2, ga, go, name=n + ".c2")
                if sh is not None:
                    ms = conv_map(Ws, ks, g, go, st, name=n + ".sc")
            if go.g >= 2 and n != blks[-1][0]:      # the next block reads it spread; the head reads every copy
                self.one[n + ".a2"] = 0.5
            self.blocks.append((n, spr, g, go, *(m and FoldedMap(m) for m in (m1, m2, ms))))
            const(n + ".a1", ga, b1)
            const(n + ".a2", go, carried[n + ".a2"])
            s, g = carried[n + ".a2"], go
        # the head: pixel sums by rotations, then the fc from the 64 sums straight to slots 0..9, one level
        self.steps = [g.g * k * r for k in (1, 2, 4) for r in (1, GRID)]
        q, u, v = g.chan_pos(np.arange(g.C))
        bias = np.zeros(slots)
        bias[:self.O] = fb
        self.fc = FoldedMap(triples_map(np.repeat(np.arange(self.O), g.C), np.tile(q * g.S + u * GRID + v, self.O),
                                        (fw * b_(s, (1, -1)) / g.H ** 2).reshape(-1), slots, name="fc", bias=bias))

    def encode(self, img):
        return self.g_in.pack(img)

    def logits(self, cts):
        return np.real(np.asarray(cts[0]))[:self.O]

    def maps(self):
        return [self.stem] + [m for b in self.blocks for m in b[4:] if m is not None] + [self.fc]

    def rotations(self):
        sp = {-t * q.S % self.slots for _n, spr, g, go, *_m in self.blocks if spr for q in (g, go) for t in SPREAD[q.nb]}
        return sorted(sp | {s for m in self.maps() for s in m.rotations()} | set(self.steps) | {1 << i for i in range(10)})

    def _relu(self, ops, x, site, g=None):
        with _step(ops, "relu"):
            k, mask = self.shift.get(site), None
            if site in self.one:
                mask = np.zeros(self.slots)
                mask[:g.nb * g.S] = self.one[site]
                k = None if k is None else mask * k
            y = self.act(ops, [x], site, self.gain.get(site, 1.0), mask=mask)[0]
            return y if k is None else ops.add_pt(y, k, key=f"relu.{site}.0")

    def _spread(self, ops, x, g):
        for t in SPREAD[g.nb]:
            x = ops.add(x, ops.rotate(x, -t * g.S))
        return x

    def stages(self):
        def net(ops, xs):
            h = self._relu(ops, self.stem.apply(ops, xs)[0], "stem")
            for n, spr, g, go, m1, m2, ms in self.blocks:
                if spr:
                    x = self._spread(ops, h, g)
                    u = m2.core(ops, self._spread(ops, self._relu(ops, m1.apply(ops, [x])[0], n + ".a1", go), go))
                    u = ops.add(u, h if ms is None else ms.core(ops, x))        # the copy sums serve both
                    y = m2.finish(ops, u, () if ms is None else (ms,))
                else:
                    y = m2.apply(ops, [self._relu(ops, m1.apply(ops, [h])[0], n + ".a1", go)])[0]
                    y = ops.add(y, h if ms is None else ms.apply(ops, [h])[0])
                h = self._relu(ops, y, n + ".a2", go)
            with _step(ops, "head"):
                for s in self.steps:
                    h = ops.add(h, ops.rotate(h, s))
                return self.fc.apply(ops, [h])
        return [("net", net)]

    def forward(self, ops, xs):
        return self.stages()[0][1](ops, xs)
