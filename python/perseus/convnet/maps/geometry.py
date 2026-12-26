"""The multiplexed channel layout (Lee et al., ICML 2022): every ciphertext is full at every resolution, a strided conv
needs no repack.

A map of C channels of H x H pixels at gap g lives in blocks of GRID x GRID slots (GRID a power of two, g H <= GRID);
a block holds g^2 channels, channel sub-index (u, v) in [0, g)^2 at block slot (g h + u) GRID + (g w + v), and a
ciphertext holds `nb` distinct blocks (replicated to fill the slots, so block offsets are cyclic)."""
from __future__ import annotations

import dataclasses

import numpy as np


def _pow2(n):
    return 1 << max(int(n) - 1, 0).bit_length()


@dataclasses.dataclass(frozen=True)
class MGeom:
    """C channels of H x H pixels at gap g, blocks of grid x grid slots, `slots` slots per ciphertext."""
    C: int
    H: int
    g: int
    grid: int
    slots: int = 1 << 15

    def __post_init__(self):
        assert self.g * self.H <= self.grid and self.slots % (self.grid * self.grid) == 0, self

    @property
    def S(self):
        return self.grid * self.grid

    @property
    def Q(self):
        return self.slots // self.S

    @property
    def sub(self):
        return self.g * self.g

    @property
    def cpc(self):
        """Channels per ciphertext (a power of two, at most Q g^2)."""
        return min(_pow2(self.C), self.Q * self.sub)

    @property
    def nb(self):
        """Distinct blocks per ciphertext (replicated Q / nb times)."""
        return max(1, self.cpc // self.sub)

    @property
    def n_ct(self):
        return -(-self.C // self.cpc)

    def chan_pos(self, l):
        """Local channel l -> (block, u, v)."""
        l = np.asarray(l)
        b, s = l // self.sub, l % self.sub
        return b, s // self.g, s % self.g

    def blocks(self):
        """The channel block each of the Q blocks holds."""
        return np.arange(self.Q) % self.nb

    def pixel_index(self):
        """(H, H) block-slot offsets of the pixels at sub-position (0, 0)."""
        h = np.arange(self.H)
        return (self.g * h[:, None]) * self.grid + self.g * h[None, :]

    def pack(self, x):
        """(C, H, H) -> n_ct slot vectors (every replica filled, the rest 0)."""
        x = np.asarray(x, dtype=np.float64)
        assert x.shape == (self.C, self.H, self.H), (x.shape, self)
        pix = self.pixel_index()
        out = []
        for j in range(self.n_ct):
            v = np.zeros(self.slots)
            for l in range(self.cpc):
                c = j * self.cpc + l
                if c >= self.C:
                    continue
                b, u, w = self.chan_pos(l)
                for q in range(b, self.Q, self.nb):
                    v[q * self.S + u * self.grid + w + pix] = x[c]
            out.append(v)
        return out

    def unpack(self, vecs):
        """n_ct slot vectors -> (C, H, H), read from each channel's first replica."""
        pix = self.pixel_index()
        x = np.zeros((self.C, self.H, self.H))
        for c in range(self.C):
            b, u, w = self.chan_pos(c % self.cpc)
            x[c] = np.asarray(vecs[c // self.cpc]).real[b * self.S + u * self.grid + w + pix]
        return x


@dataclasses.dataclass(frozen=True)
class SkewGeom(MGeom):
    """MGeom whose copies differ: copy j holds the channel blocks cyclically shifted by j `shift`. A slot-wise function
    (the ReLU) does not care; in a conv from it to MGeom (`copy_map`) every copy reads other channels."""

    @property
    def shift(self):
        return max(1, self.nb * self.nb // self.Q)

    def blocks(self):
        q = np.arange(self.Q)
        return (q + self.shift * (q // self.nb)) % self.nb

    def pack(self, x):
        return [v.reshape(self.Q, self.S)[self.blocks()].reshape(-1) for v in MGeom.pack(self, x)]
