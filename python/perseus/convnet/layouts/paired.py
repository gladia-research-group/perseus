"""Every ciphertext full at every resolution and two real ones to a complex one (maps/pairs.py): the shipped ResNet-18.
The client sends the image space-to-depth by the stem's stride (twice that with a max pool), so the stem is a conv on
the first activation's grid; before a pool it writes the four stride-2 phases of its map. The activations read reals:
a conv's output is split into them (one conjugation, which doubles), an activation's outputs are joined again (free)."""
from __future__ import annotations

import contextlib

import numpy as np

from ..maps.geometry import MGeom
from ..maps.linear import triples_map
from ..maps.multiplexed import conv_map
from ..maps.pairs import ComplexMap, RealOutMap, join, split
from ..maps.stream import StreamBank
from .base import Layout, step
from .head_copies import LEVEL, HeadCopies


def to_depth(x, f):
    """(C, f H, f H) -> (C f^2, H, H): channel c f^2 + f r + s holds pixel (f h + r, f w + s)."""
    x = np.asarray(x, dtype=np.float64)
    C, H = x.shape[0], x.shape[1] // f
    return x.reshape(C, H, f, H, f).transpose(0, 2, 4, 1, 3).reshape(C * f * f, H, H)


def stem_on_depth(W, stride, ph):
    """The conv W (Co, Ci, k, k) at `stride`, padding k // 2, from the image space-to-depth by f = stride ph to the
    ph^2 stride-ph phases of its output: channel (ph a + b) Co + co holds pixel (ph h + a, ph w + b) of channel co."""
    Co, Ci, k, _ = W.shape
    f, m = stride * ph, k // 2
    r = max(-(-m // f), (m + stride * (ph - 1)) // f)
    out = np.zeros((ph * ph * Co, Ci * f * f, 2 * r + 1, 2 * r + 1))
    for a, b, di, dj, u, v in np.ndindex(ph, ph, 2 * r + 1, 2 * r + 1, f, f):
        i, j = f * (di - r) + u + m - stride * a, f * (dj - r) + v + m - stride * b
        if 0 <= i < k and 0 <= j < k:
            q = (ph * a + b) * Co
            out[q:q + Co, np.arange(Ci) * f * f + f * u + v, di, dj] = W[:, :, i, j]
    return out


class Paired(Layout):
    def __init__(self, arch, slots=1 << 15, fold=False, stream=(), head_copies=False, pairs=True,
                 baby_steps=None):
        """`fold`: a conv with one real output ciphertext takes its real part once (RealOutMap: half the products).
        `stream`: the convs whose plaintexts stream from the host as coefficient rows (StreamBank), "all" or name
        prefixes. `head_copies`: the fc on the output's free copies (head_copies.py). `pairs` False: every ciphertext
        real. `baby_steps` of every conv (linear.LinearMap's n1; None: the fewest rotations)."""
        super().__init__(arch, slots)
        self.half = 2.0 if pairs else 1.0       # the split into the real and imaginary parts doubles
        self.pairs, self.fold, self.head_copies, self.baby_steps = pairs, fold, head_copies, baby_steps
        self.stream, self.bank = stream, StreamBank() if stream else None
        self.ph = 2 if arch.pool else 1
        self.f, shapes = arch.stem.stride * self.ph, arch.shapes()
        H = shapes["stem"][1]
        if H * self.f != arch.size:
            raise ValueError(f"{arch.size} pixels do not divide by the stem's stride ({self.f})")
        self.grid = 1 << (H - 1).bit_length()
        if arch.pool and self.grid == H:
            raise ValueError(f"a max pool on {H} x {H} pixels fills its grid: the shifts need a spare row and column")
        self.geoms = {"input": MGeom(arch.colours * self.f ** 2, H, 1, self.grid, slots)}
        self.geoms.update({s: MGeom(C, H, g, self.grid, slots) for s, (C, H, g) in shapes.items()})

    def geom(self, site):
        return self.geoms[site]

    def _reals(self, site):
        """The real ciphertexts of a site's map, the stem's without its dead channels (`Network`: they come last)."""
        g = self.geoms[site]
        if site != "stem" or not self.dead:
            return g.n_ct
        live = g.C - self.dead
        if live % g.cpc or -(-live // g.cpc // 2) != -(-g.n_ct // 2):
            raise ValueError(f"{self.dead} dead stem channels: whole real ciphertexts of {g.cpc}, less than a pair")
        return live // g.cpc

    def conv(self, Wb, src, dst, stride, name):
        (W, b), g, go = Wb, self.geoms[src], self.geoms[dst]
        if src == "input":
            live = self._reals("stem") * go.cpc if self.dead else go.C
            W, b, stride = stem_on_depth(W[:live], stride, self.ph), np.tile(b[:live], self.ph ** 2), 1
            go = MGeom(len(b), go.H, 1, self.grid, self.slots)
        m = conv_map(W, b, g, go, stride, name=name, n1=self.baby_steps)
        if self.pairs:
            m = RealOutMap(m) if self.fold and m.n_out == 1 else ComplexMap(m)
        if self.stream == "all" or name.startswith(tuple(self.stream)):
            m.bank = self.bank
        return m

    def head(self, W, b, s, empty):
        """Pixel sums by rotations (over the next power of two of the side, so the spare slots too), the sums compacted to
        slots 0 .. C-1, repeated with period C, then the fc as C diagonals; logit o at slot o."""
        g, n, O = self.geoms[self.arch.sites[-1]], self.slots, len(b)
        C = g.C
        if not (g.n_ct == 1 and g.nb * g.sub == g.cpc == C and O <= n // 2):
            raise ValueError(f"the head reads one full ciphertext, a power of two of channels, not {g}")
        side = 1 << (g.H - 1).bit_length()
        if np.any(empty):
            b = b - W @ ((side ** 2 - g.H ** 2) * np.asarray(empty) / g.H ** 2)
        self.sums = [g.g * k * r for k in (1 << i for i in range(side.bit_length() - 1)) for r in (1, self.grid)]
        if self.head_copies:
            self.copies = HeadCopies(W * (s / g.H ** 2), b, g)
            return
        c = np.arange(C)
        q, u, v = g.chan_pos(c)
        self.compact = triples_map(c, q * g.S + u * self.grid + v, np.ones(C), n, name="head.compact")
        self.repeat = [-(C << i) for i in range((n // C).bit_length() - 1)]
        o, cc = np.repeat(np.arange(O), C), np.tile(c, O)
        bias = np.zeros(n)
        bias[:O] = b
        self.fc = triples_map(o, o + (cc - o) % C, (W * (s / g.H ** 2))[o, cc], n, name="head.fc", bias=bias)

    def constant(self, site, v):
        g = self.geoms[site]
        return g.pack(np.broadcast_to(np.reshape(v, (-1, 1, 1)), (g.C, g.H, g.H)))

    def head_maps(self):
        return [self.copies] if self.head_copies else [self.compact, self.fc]

    def rotations(self):
        steps = self.sums + ([] if self.head_copies else self.repeat) + ([-1, -self.grid] if self.arch.pool else [])
        return {s % self.slots for m in self.head_maps() for s in m.rotations()} | {s % self.slots for s in steps}

    def encode(self, x):
        v = self.geoms["input"].pack(to_depth(x, self.f))
        if not self.pairs:
            return v
        return [v[j] + 1j * v[j + 1] if j + 1 < len(v) else v[j] for j in range(0, len(v), 2)]

    def logits(self, vals):
        return np.real(np.asarray(vals[0]))[:self.arch.classes]

    def apply(self, ops, conv, xs):
        return conv.apply(ops, xs)

    def _split(self, ops, ws, n):
        if not self.pairs:
            return ws
        out = []
        for j, w in enumerate(ws):      # a lone last one doubled, as the split doubles
            out += split(ops, w) if 2 * j + 1 < n else [ops.add(w, w)]
        return out

    def reals(self, ops, xs, site):
        return self._split(ops, xs, self._reals(site))

    def phases(self, ops, xs):
        n = self._reals("stem")
        y = self._split(ops, xs, 4 * n)
        return {(a, b): y[(2 * a + b) * n:(2 * a + b + 1) * n] for a in (0, 1) for b in (0, 1)}

    def shifted(self, ops, xs, down):
        return [ops.rotate(x, -self.grid if down else -1) for x in xs]

    def activate(self, ops, xs, site, act, gain, shift, last=False):
        with step(ops, "relu"):
            ys = act(ops, xs, site, gain, geom=self.geoms[site])
            if shift is not None:
                ys = [ops.add_pt(y, v, key=f"relu.{site}.{j}.shift") for j, (y, v) in enumerate(zip(ys, shift))]
        if last or not self.pairs:      # the head reads reals
            return ys
        # in the ReLU's step no refresh comes between it and the next conv's input
        block_end = site == "stem" or site in self.ends
        with contextlib.nullcontext() if block_end and not act.join_in_step else step(ops, "relu"):
            return join(ops, ys)

    def run_head(self, ops, xs):
        x = ops.level_drop(xs[0], LEVEL) if self.head_copies else xs[0]
        for s in self.sums:
            x = ops.add(x, ops.rotate(x, s))
        if self.head_copies:
            return self.copies.apply(ops, x)
        z = self.compact.apply(ops, [x])[0]
        for s in self.repeat:
            z = ops.add(z, ops.rotate(z, s))
        return self.fc.apply(ops, [z])
