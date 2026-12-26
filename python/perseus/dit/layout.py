"""The ciphertext layout of a grid of latent tokens: perseus.impl.blocked's channel-blocked prompt layout.
Ciphertext [g][k] holds channels [k NCH, (k + 1) NCH) of token slots [128 g, 128 g + 128): channel r of block k at
slot r LANES + lane, token slot 128 g + lane in the real part, 128 g + 64 + lane in the imaginary part. `TokenGrid`
places an image's tokens on the token slots."""
from __future__ import annotations

import dataclasses
from functools import cached_property

import numpy as np

N, NCH, LANES = 1 << 15, 512, 64


def blocks_of(C: int) -> int:
    return -(-C // NCH)


def encode(rows, nblk: int | None = None):
    """(T, C) rows -> slot vectors [g][k] (complex128, N); T a multiple of 2 LANES (TOK for the latent)."""
    rows = np.asarray(rows, dtype=np.float64)
    T, C = rows.shape
    g_n = T // (2 * LANES)
    assert T == g_n * 2 * LANES
    nblk = nblk or blocks_of(C)
    full = np.zeros((T, nblk * NCH))
    full[:, :C] = rows
    x = full.reshape(g_n, 2, LANES, nblk, NCH)                       # g, half, lane, k, r
    z = x[:, 0] + 1j * x[:, 1]                                        # g, lane, k, r
    return [[np.ascontiguousarray(z[g, :, k, :].T.reshape(N)) for k in range(nblk)] for g in range(g_n)]


def decode(cts, C: int | None = None):
    """Slot vectors [g][k] (complex) -> (2 LANES len(cts), C) rows."""
    nblk = len(cts[0])
    z = np.stack([np.stack([np.asarray(c).reshape(NCH, LANES).T for c in row], 1) for row in cts])  # g, lane, k, r
    x = np.stack([z.real, z.imag], 1).reshape(len(cts) * 2 * LANES, nblk * NCH)
    return x if C is None else x[:, :C]


def lane_vec(per_lane, per_channel=None):
    """A slot vector from a (LANES,) lane pattern times an optional (NCH,) channel pattern."""
    ch = np.ones(NCH) if per_channel is None else np.asarray(per_channel)
    return np.outer(ch, np.asarray(per_lane)).reshape(N)

def slot_of(g, half):
    """The token slots of chunk pair g's half (0: real, 1: imaginary), per lane."""
    return 2 * LANES * g + LANES * half + np.arange(LANES)


def pad(M, rows, cols, row_idx=None, col_idx=None):
    """M on a (rows, cols) zero matrix, its rows / columns at the given indices (default: the first)."""
    out = np.zeros((rows, cols))
    ri = np.arange(M.shape[0]) if row_idx is None else row_idx
    ci = np.arange(M.shape[1]) if col_idx is None else col_idx
    out[np.ix_(ri, ci)] = M
    return out


def padv(v, n, idx=None):
    out = np.zeros(n)
    out[np.arange(len(v)) if idx is None else idx] = v
    return out


@dataclasses.dataclass(frozen=True)
class TokenGrid:
    """An `img` x `img` image of tokens on the token slots, row-major.

    Loose rows (`tight` off): a row takes 32 slots, the last 32 - img of them empty, so a ciphertext's real part holds
    image rows 4 g and 4 g + 1 (lanes 0-31 and 32-63), its imaginary part rows 4 g + 2 and 4 g + 3: every lane has one
    image column (col_of_lane), a vertical neighbour is 32 lanes away.

    `tight`: no gap between rows, token slot p on row p // img, column p % img; the slots past the image hold copies of
    the first tokens. A 24 x 24 image then takes 5 chunk pairs, not 6 (12% fewer refreshes, the same values), but the two
    halves of a ciphertext sit at different image columns, which the convolution's masks carry (depthwise.py)."""
    img: int
    tight: bool

    @property
    def row(self):
        """Token slots per image row."""
        return self.img if self.tight else 32

    @property
    def G(self):
        """Chunk pairs (ciphertexts per channel block)."""
        return -(-self.img * self.row // (2 * LANES))

    @property
    def slots(self):
        """Token slots (img x img tokens; the others hold copies)."""
        return self.G * 2 * LANES

    @cached_property
    def valid(self):
        """The slots holding a token."""
        return (np.arange(self.slots) % self.row < self.img) & (np.arange(self.slots) < self.img * self.row)

    def col_of_lane(self):
        return np.arange(LANES) % self.row

    def valid_lanes(self):
        """Per half ciphertext (g, half), 1.0 on the lanes holding a token."""
        return [self.valid[slot_of(g, half)].astype(float) for g in range(self.G) for half in (0, 1)]

    def to_slots(self, img):
        """(C, img, img) -> (slots, C) slot rows. The empty slots of a row repeat its first columns: tokens like the
        image's (zeros would sit outside every approximation's range); no real token reads them (the convolution's
        column masks, the attention keys' rk)."""
        img = np.asarray(img, dtype=np.float64)
        C, n = img.shape[0], self.img
        if self.tight:                                                    # the slots past the image: its first tokens
            flat = img.reshape(C, n * n)
            return np.concatenate([flat, flat[:, :self.slots - n * n]], axis=1).T
        full = np.concatenate([img, img[:, :, :self.row - n]], axis=2)    # (C, img, row)
        return full.reshape(C, self.slots).T

    def tokens(self, rows):
        """(slots, C) slot rows -> (img * img, C) token rows (row-major)."""
        return np.asarray(rows)[self.valid]

    def from_slots(self, rows):
        """(slots, C) slot rows -> (C, img, img)."""
        t = self.tokens(rows)
        return t.T.reshape(t.shape[1], self.img, self.img)
