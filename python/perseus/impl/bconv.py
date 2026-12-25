"""Conv2d on a batch of images: every ciphertext full at every resolution, one plaintext product serving every image.

The images ride two by two as the real and imaginary parts of one complex map (the weights are real, so a diagonal acts
on both alike, no conjugate), and the pairs sit between the channels and the pixels: in block bits below the channels
at gap 1, in the g x g sub-positions the strides open at gap g. The channels hold the top bits of the slot index, so a
channel offset wraps inside its own image pair (`BGeom`). A stride-2 conv merges two ciphertexts into one: the
second one's pairs go to the sub-positions the stride opened.

`batch_conv_map` returns the `LinearMap` (impl/mconv.py) of one output ciphertext; every output ciphertext of a stage is
the same map on its own inputs (`apply_lanes`), so the plaintexts are encoded once."""
from __future__ import annotations

import dataclasses
from functools import cached_property

import numpy as np

from .mconv import LinearMap, _Diag


@dataclasses.dataclass(frozen=True)
class BGeom:
    """P image pairs of C channels of H x H pixels at gap g in blocks of grid x grid slots, `ppc` pairs per ciphertext.
    Pair p (in its ciphertext) and channel c: sub-position bits first (`g` = 2^k opens 2k bits), then block bits.
    `pair_sub` pairs sit in the sub-positions, the other ppc / pair_sub in the low block bits; the channels fill the
    blocks above them (block = c' (ppc / pair_sub) + pair bits), the channels past the last block the free sub-positions.
    `per`: the block period of the channel copies (the input's 3 channels, padded to 4)."""
    P: int
    C: int
    H: int
    g: int
    ppc: int
    pair_sub: int = 1
    grid: int = 32
    slots: int = 1 << 15

    def __post_init__(self):
        assert self.g * self.H == self.grid and self.P % self.ppc == 0 and self.ppc % self.pair_sub == 0, self
        assert self.cb * self.csub >= self.C and self.csub * self.pair_sub <= self.g ** 2, self

    @property
    def S(self):
        return self.grid * self.grid

    @property
    def Q(self):
        return self.slots // self.S

    @property
    def low(self):
        """Pairs in the block bits."""
        return self.ppc // self.pair_sub

    @property
    def cb(self):
        """Channel positions in the blocks (a power of two)."""
        c = 1 << (self.C - 1).bit_length()
        return min(c, self.Q // self.low)

    @property
    def csub(self):
        return -(-self.C // self.cb)

    @property
    def per(self):
        return self.cb * self.low

    @property
    def n_ct(self):
        return self.P // self.ppc

    def sub_uv(self, s):
        """Sub-position index -> (u, v), one bit to v, one to u, from the lowest: a coarser gap keeps the finer one's
        positions."""
        s = np.asarray(s)
        u, v, k = np.zeros_like(s), np.zeros_like(s), 0
        while (1 << k) < self.g:
            v = v + (((s >> (2 * k)) & 1) << k)
            u = u + (((s >> (2 * k + 1)) & 1) << k)
            k += 1
        return u, v

    def pos(self, p, c):
        """(pair p in its ciphertext, channel c) -> the slot of pixel (0, 0), first copy."""
        p, c = np.asarray(p), np.asarray(c)
        u, v = self.sub_uv(p % self.pair_sub + self.pair_sub * (c // self.cb))
        return ((c % self.cb) * self.low + p // self.pair_sub) * self.S + u * self.grid + v

    @cached_property
    def pix(self):
        h = np.arange(self.H) * self.g
        return h[:, None] * self.grid + h[None, :]

    def pack(self, x):
        """(2 P, C, H, H) -> n_ct complex slot vectors: images 2 p and 2 p + 1 the two parts of pair p."""
        x = np.asarray(x, dtype=np.float64)
        assert x.shape == (2 * self.P, self.C, self.H, self.H), (x.shape, self)
        z = x[0::2] + 1j * x[1::2]
        out = np.zeros((self.n_ct, self.slots), dtype=np.complex128)
        for p in range(self.P):
            for c in range(self.C):
                s = int(self.pos(p % self.ppc, c))
                for r in range(0, self.slots, self.per * self.S):
                    out[p // self.ppc, s + r + self.pix] = z[p, c]
        return list(out)

    def unpack(self, vecs):
        x = np.zeros((2 * self.P, self.C, self.H, self.H))
        for p in range(self.P):
            for c in range(self.C):
                z = np.asarray(vecs[p // self.ppc])[int(self.pos(p % self.ppc, c)) + self.pix]
                x[2 * p, c], x[2 * p + 1, c] = z.real, z.imag
        return x


def _diagonals(K, P, W, T, n, vidx):
    order = np.lexsort((T, K))
    K, P, W, T = K[order], P[order], W[order], T[order]
    cut = np.flatnonzero(np.diff(K)) + 1
    s, e = np.concatenate([[0], cut]), np.concatenate([cut, [len(K)]])
    return {int(K[a]): _Diag(n, P[a:b], W[a:b], T[a:b], vidx) for a, b in zip(s, e)}


def batch_conv_map(W, b, gi: BGeom, go: BGeom, stride=1, name=None, n1=None):
    """The conv W (Co, Ci, k, k), padding k // 2, from `gi` to `go` for one output ciphertext: go.ppc / gi.ppc inputs."""
    W = np.asarray(W, dtype=np.float64)
    Co, Ci, k, _ = W.shape
    assert (Co, Ci) == (go.C, gi.C) and go.g == gi.g * stride and go.P == gi.P and go.ppc % gi.ppc == 0, (gi, go)
    n, m = gi.slots, k // 2
    h = np.arange(go.H)
    pp, co, ci = (a.reshape(-1) for a in np.meshgrid(np.arange(go.ppc), np.arange(Co), np.arange(Ci), indexing="ij"))
    ct, out = pp // gi.ppc, go.pos(pp, co)
    ins = gi.pos(pp % gi.ppc, ci)
    # the input copy above the output block: offsets of a channel period stay in [0, per)
    base = (ins // gi.S - out // gi.S) % gi.per * gi.S + ins % gi.S - out % gi.S
    vidx, ent = [], {j: [] for j in range(go.ppc // gi.ppc)}
    for t in range(k * k):
        di, dj = t // k - m, t % k - m
        ok = lambda d: (stride * h + d >= 0) & (stride * h + d < gi.H)
        vidx.append(go.pix[ok(di)[:, None] & ok(dj)[None, :]])
        w = W[co, ci, t // k, t % k]
        for j in ent:
            sel = (ct == j) & (w != 0.0)
            ent[j].append(((base[sel] + gi.g * (di * gi.grid + dj)) % n, out[sel], w[sel], np.full(int(sel.sum()), t)))
    diags = {(0, j): _diagonals(*(np.concatenate(a) for a in zip(*e)), n, vidx) for j, e in ent.items()}
    bias = None
    if b is not None and np.any(b):
        vec = np.zeros(n, dtype=np.complex128)
        for p in range(go.ppc):
            for c in range(Co):
                vec[int(go.pos(p, c)) + go.pix] = (1 + 1j) * b[c]
        bias = {0: vec}
    return LinearMap(diags, go.ppc // gi.ppc, 1, n, name=name, bias=bias, n1=n1)


def apply_lanes(ops, m: LinearMap, xs):
    """`m` on every output ciphertext's own inputs (the same plaintexts)."""
    return [m.apply(ops, xs[j:j + m.n_in])[0] for j in range(0, len(xs), m.n_in)]
