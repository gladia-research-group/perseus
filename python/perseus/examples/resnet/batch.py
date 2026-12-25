"""ResNet-20 on 16 images at once (impl/bconv.py): 4 / 2 / 1 full complex ciphertexts at 32 / 16 / 8 pixels, every
product and every refresh serving all the images of its ciphertext. The network and the weights of model.py; the ReLU the
configs.json "lp" section's one even series per site (even_relu.py) or model.py's composite sign ("relu"). The
refreshes read the complex ciphertexts, the ReLU their real and imaginary parts (one conjugation). `run.py --batch 16`
runs it (configs.json "conv": {"layout": "batch16"})."""
from __future__ import annotations

import numpy as np

from perseus.impl.bconv import BGeom, apply_lanes, batch_conv_map
from perseus.impl.mconv import join, split, triples_map

from . import weights as R
from .even_relu import lp_shifts, per_channel
from .model import _step, relu_exact

B16 = 16


class ResNet20Batch:
    batch = B16

    def __init__(self, sd, act=relu_exact, slots=1 << 15, scales=None, lp=None):
        """`scales`: {site: B}, a float or one per channel; `lp`: the "lp" section, whose "shift" adds one constant per
        channel to each ReLU's output."""
        stem, blks, (fw, fb) = R.blocks(sd)
        self.act, self.slots = act, slots
        # a conv's output is halved: the split into the real and imaginary parts doubles (z + conj z)
        B = (lambda s: 1.0) if scales is None else (lambda s: scales[s])
        sc = lambda W, i, o: (W[0] * per_channel(i, (1, -1, 1, 1)) / (2.0 * per_channel(o, (-1, 1, 1, 1))), W[1] / (2.0 * per_channel(o, (-1,))))
        prod = ["stem"] + [n + ".a2" for n, *_r in blks]
        carried = {p: B(p) for p in prod}
        for p, (n, _s, _1, _2, sh) in zip(prod, blks):
            if sh is None:                      # added to the halved conv output as it is
                carried[p] = 2.0 * np.asarray(B(n + ".a2"))
        self.gain = {}
        for p in prod:
            v = np.atleast_1d(np.asarray(B(p)) / np.asarray(carried[p]))
            assert np.allclose(v, v[0], rtol=1e-6), (p, v)
            self.gain[p] = float(v[0])
        shift, self.shift = lp_shifts(lp), {}

        def const(site, g, by):         # the same for every ciphertext of the stage: images are alike
            if site in shift:
                v = np.broadcast_to((shift[site] / by)[:, None, None], (g.C, g.H, g.H))
                self.shift[site] = g.pack(np.broadcast_to(v, (B16,) + v.shape))[0]
        P = B16 // 2
        self.g_in = BGeom(P, 3, 32, 1, ppc=2, slots=slots)
        gs = {1: BGeom(P, 16, 32, 1, ppc=2, slots=slots), 2: BGeom(P, 32, 16, 2, ppc=4, pair_sub=4, slots=slots),
              4: BGeom(P, 64, 8, 4, ppc=8, pair_sub=8, slots=slots)}
        g = gs[1]
        self.stem = batch_conv_map(*sc(stem, 1.0, B("stem")), self.g_in, g, name="stem")
        const("stem", g, carried["stem"])
        s, self.blocks = carried["stem"], []
        for n, st, c1, c2, sh in blks:
            b1, b2, go = B(n + ".a1"), B(n + ".a2"), gs[g.g * st]
            m1 = batch_conv_map(*sc(c1, s, b1), g, go, st, name=n + ".c1")
            m2 = batch_conv_map(*sc(c2, b1, b2), go, go, name=n + ".c2")
            ms = None if sh is None else batch_conv_map(*sc(sh, s, b2), g, go, st, name=n + ".sc")
            self.blocks.append((n, m1, m2, ms))
            const(n + ".a1", go, b1)
            const(n + ".a2", go, carried[n + ".a2"])
            s, g = carried[n + ".a2"], go
        # the head: every pair's pixel sums at its channels' pixel (0, 0), then the fc to blocks 0 .. 9, the pair's
        # sub-position kept
        self.steps = [g.g * k * r for k in (1, 2, 4) for r in (1, g.grid)]
        self.O, O = len(fb), len(fb)
        p, o, c = (a.reshape(-1) for a in np.meshgrid(np.arange(P), np.arange(O), np.arange(g.C), indexing="ij"))
        self.out = g.pos(np.arange(P)[:, None], np.arange(O)[None, :])      # (pair, class) -> slot
        bias = np.zeros(slots, dtype=np.complex128)
        bias[self.out] = (1 + 1j) * np.asarray(fb)[None, :]
        self.fc = triples_map(self.out[p, o], g.pos(p, c), (np.asarray(fw) * per_channel(s, (1, -1)) / g.H ** 2)[o, c], slots, name="fc",
                              bias=bias)
        self.geoms = gs

    def encode(self, imgs):
        """(16, 3, 32, 32) -> 4 complex slot vectors."""
        return self.g_in.pack(imgs)

    def logits(self, cts):
        """(16, 10) from the one decrypted (complex) ciphertext."""
        z = np.asarray(cts[0])[self.out]
        return np.stack([z.real, z.imag], 1).reshape(B16, self.O)

    def maps(self):
        """[(map, times applied)]"""
        n = lambda m, xs: (m, xs // m.n_in)
        out, cts = [n(self.stem, 4)], 4
        for _n, m1, m2, ms in self.blocks:
            nxt = cts // m1.n_in
            out += [n(m1, cts), n(m2, nxt)] + ([n(ms, cts)] if ms is not None else [])
            cts = nxt
        return out + [(self.fc, 1)]

    def rotations(self):
        return sorted({s for m, _n in self.maps() for s in m.rotations()} | set(self.steps) | {1 << i for i in range(10)})

    def _relu(self, ops, ws, site):
        # split and join in the ReLU's step: FORBID_STEPS=relu keeps every refresh on a complex ciphertext
        with _step(ops, "relu"):
            zs = [z for w in ws for z in join(ops, self.act(ops, split(ops, w), site, self.gain.get(site, 1.0)))]
            if site in self.shift:
                zs = [ops.add_pt(z, self.shift[site], key=f"relu.{site}") for z in zs]
            return zs

    def stages(self):
        def net(ops, xs):
            h = self._relu(ops, apply_lanes(ops, self.stem, xs), "stem")
            for n, m1, m2, ms in self.blocks:
                y = apply_lanes(ops, m2, self._relu(ops, apply_lanes(ops, m1, h), n + ".a1"))
                r = apply_lanes(ops, ms, h) if ms is not None else h
                h = self._relu(ops, [ops.add(a, c) for a, c in zip(y, r)], n + ".a2")
            with _step(ops, "head"):
                x = h[0]
                for s in self.steps:
                    x = ops.add(x, ops.rotate(x, s))
                return self.fc.apply(ops, [x])
        return [("net", net)]

    def forward(self, ops, xs):
        return self.stages()[0][1](ops, xs)
