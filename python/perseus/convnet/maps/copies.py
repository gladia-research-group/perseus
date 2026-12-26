"""Convs whose copies share the work. A map that leaves most of the ciphertext to copies of its channels: copies shifted
against each other (`SkewGeom`, `spread`) each compute the products they have nearest, and rotate-and-adds sum them
(`copy_map`, `table_map`); `FoldedMap` makes the imaginary part one more reader. Same output, same one level, fewer
products."""
from __future__ import annotations

import numpy as np

from .geometry import MGeom, SkewGeom
from .linear import LinearMap, _centered


class CopyMap(LinearMap):
    """`LinearMap` followed by a sum over the ciphertext's copies: `sums` rotate-and-add steps (doubling)."""

    def __init__(self, diags, slots, sums, **kw):
        super().__init__(diags, 1, 1, slots, **kw)
        self.sums, self.out_bias, self.bias = list(sums), self.bias.get(0), {}

    def rotations(self):
        return sorted(set(super().rotations()) | {s % self.slots for s in self.sums})

    def stats(self):
        s = super().stats()
        s["giants"] += len(self.sums)
        return s

    def apply(self, ops, xs):
        y = super().apply(ops, xs)[0]
        for s in self.sums:
            y = ops.add(y, ops.rotate(y, s))
        return [y if self.out_bias is None else ops.add_pt(y, self.out_bias, key=f"{self.name}.0.bias")]


def _copy_conv(W, b, gi, go, stride, src, name):
    """The k x k conv `W` as a `CopyMap`: `src` [(output block q, input channel block, block offset)] says which copy
    reads which input block; the copies of `go` are added by whole periods, so the output is periodic again (no mask)."""
    Co, Ci, k, _ = W.shape
    n, S, grid, p = gi.slots, gi.S, gi.grid, k // 2
    ho, pix, taps, diags = np.arange(go.H), go.pixel_index(), [], {}
    for i in range(k):
        for l in range(k):
            r, c = stride * ho + i - p, stride * ho + l - p
            taps.append((i, l, pix[((r >= 0) & (r < gi.H))[:, None] & ((c >= 0) & (c < gi.H))[None, :]]))
    bo = go.blocks()
    for q, bi, d in src:
        for so in range(go.sub):
            for si in range(gi.sub):
                co, ci = bo[q] * go.sub + so, bi * gi.sub + si
                if co >= Co or ci >= Ci:
                    continue
                for i, l, px in taps:
                    A = gi.g * (i - p) + si // gi.g - so // go.g
                    B = gi.g * (l - p) + si % gi.g - so % go.g
                    key = (d * S + A * grid + B) % n
                    if key not in diags:
                        diags[key] = np.zeros(n)
                    diags[key][q * S + (so // go.g) * grid + so % go.g + px] += W[co, ci, i, l]
    vec = None
    if b is not None and np.any(b):
        vec = go.pack(np.broadcast_to(np.asarray(b, dtype=np.float64)[:, None, None], (go.C, go.H, go.H)))[0]
    sums = [go.nb * S * (1 << e) for e in range((go.Q // go.nb).bit_length() - 1)]
    return CopyMap({(0, 0): diags}, n, sums, name=name, bias=None if vec is None else {0: vec})


def copy_map(W, b, gi: SkewGeom, go: MGeom, name=None):
    """A stride-1 conv from `gi` (its copies shifted) to `go` (every copy the same): for each output channel block, every
    input channel block is read once, by the copy that has it nearest."""
    W = np.asarray(W, dtype=np.float64)
    assert isinstance(gi, SkewGeom) and (gi.C, gi.H, gi.g, gi.nb) == (go.C, go.H, go.g, go.nb) and W.shape[0] == go.C, (gi, go)
    nb, inb, src = go.nb, gi.blocks(), []
    for beta in range(nb):
        for bi in range(nb):
            d, j = min((d, j) for j in range(go.Q // nb) for d in range(nb) if inb[(j * nb + beta + d) % go.Q] == bi)
            src.append((j * nb + beta, bi, d))
    return _copy_conv(W, b, gi, go, 1, src, name)


def spread(nb, steps, Q):
    """The channel block each of the Q blocks holds (-1: empty) after one copy (blocks 0 .. nb - 1) went through
    x += rot(x, -t) for the block steps t in `steps`; the copies may not overlap."""
    t = np.full(Q, -1)
    t[:nb] = np.arange(nb)
    for s in steps:
        r = np.roll(t, s)
        assert not np.any((t >= 0) & (r >= 0)), (nb, steps, Q)
        t = np.maximum(t, r)
    return t


def table_map(W, b, gi: MGeom, xi, go: MGeom, stride=1, name=None):
    """A conv from the block table `xi` (`spread`) to `go`: an output block needs each input block once, from any of its
    copies' source blocks; the block offsets are chosen greedily, the one that serves most first."""
    W = np.asarray(W, dtype=np.float64)
    assert go.g == gi.g * stride and gi.Q == go.Q, (gi, go, stride)
    Q, step, src = gi.Q, go.nb, []
    need = [set(range(gi.nb)) for _ in range(step)]
    seen = lambda q0, d: {int(xi[(q0 + m * step + d) % Q]): m for m in range(Q // step)}
    while any(need):
        gain = [sum(len(seen(q0, d).keys() & need[q0]) for q0 in range(step)) for d in range(Q)]
        d = max(range(Q), key=lambda d: (gain[d], -min(d, Q - d)))
        assert gain[d], (name, "an input block no copy holds")
        for q0 in range(step):
            for bi, m in seen(q0, d).items():
                if bi in need[q0]:
                    need[q0].discard(bi)
                    src.append((q0 + m * step, bi, d))
    return _copy_conv(W, b, gi, go, stride, src, name)


class FoldedMap:
    """A one-ciphertext real map with the imaginary part as a second reader: x' = x + i rot(x, h), then
        y = Re sum_k (P_k - i P_{k+h}) rot_k(x'),
    the diagonals k and k + h in one product (`h` chosen to pair most of them); one rotation and one conjugation more
    (u + conj u = 2 Re u, the 1/2 in the plaintexts), no level. The copies of a CopyMap are added before the real part."""
    STEPS = [a * 1024 for a in (1, 2, 4, 8)] + [a * 32 for a in range(1, 9)] + list(range(1, 9))

    def __init__(self, m: LinearMap):
        assert m.n_in == m.n_out == 1, m.name
        d, n = m.diags[(0, 0)], m.slots
        self.slots, self.name, self.n_in, self.n_out = n, m.name, 1, 1
        self.sums = getattr(m, "sums", [])
        self.bias = m.out_bias if isinstance(m, CopyMap) else m.bias.get(0)
        best = None
        for h in self.STEPS:
            left, pairs = set(d), []
            for k in sorted(d, key=lambda k: _centered(k, n)):
                if k in left:
                    left.discard(k)
                    o = (k + h) % n
                    pairs.append((k, o if o in left else None))
                    left.discard(o)
            t = LinearMap({(0, 0): {k: None for k, _o in pairs}}, 1, 1, n)
            s = t.stats()
            cost = len(pairs) * 3.0 + 33.0 * (s["babies"] * 0.6 + s["giants"])      # a product 3, a key switch 33
            if best is None or cost < best[0]:
                best = (cost, h, pairs, t.n1)
        _c, self.h, pairs, n1 = best
        get = lambda k: 0.0 if k is None else np.asarray(d[k]() if callable(d[k]) else d[k])
        self.inner = LinearMap({(0, 0): {k: (lambda k=k, o=o: 0.5 * (get(k) - 1j * get(o))) for k, o in pairs}}, 1, 1, n,
                               name=m.name, n1=n1)

    @property
    def n_pts(self):
        return self.inner.n_pts

    def rotations(self):
        return sorted(set(self.inner.rotations()) | {self.h % self.slots} | {s % self.slots for s in self.sums})

    def stats(self):
        s = self.inner.stats()
        s["babies"] += 1
        s["giants"] += 1 + len(self.sums)       # the conjugation is a key switch too
        return s

    def core(self, ops, x):
        """The products, before the sum over the copies and the real part."""
        return self.inner.apply(ops, [ops.add(x, ops.mult_i(ops.rotate(x, self.h)))])[0]

    def finish(self, ops, u, others=()):
        """`core`'s u -> the result. `others`: maps with the same copy sums whose core is already added to u."""
        for s in self.sums:
            u = ops.add(u, ops.rotate(u, s))
        y = ops.add(u, ops.conjugate(u))
        for m in (self, *others):
            assert m.sums == self.sums, (self.name, m.name)
            if m.bias is not None:
                y = ops.add_pt(y, m.bias, key=f"{m.name}.0.bias")
        return y

    def apply(self, ops, xs):
        return [self.finish(ops, self.core(ops, xs[0]))]
