"""The prompt rows' layout: tokens on the real part of 16 lanes, 2048 channels per block (the text encoder's,
decoder/encoder.py), and its relayout to the image tokens' 64 lanes."""
from __future__ import annotations

import numpy as np

from .layout import LANES, N, NCH
from .refresh import room_hint

GL = 16
GNCH = N // GL


def rot_steps():
    """The text layout's rotations (a superset: every channel step, every lane): the twin's keys; a planned run
    loads only its programs' (prefill.plan_rot_scope)."""
    return {s * m * GL for m in range(1, GNCH) for s in (1, -1)} | {s * j for j in range(1, GL) for s in (1, -1)}


def gvec(per_lane, per_channel):
    """A slot vector of the text layout: a (GL,) lane pattern times a (GNCH,) channel pattern."""
    return np.outer(np.asarray(per_channel), np.asarray(per_lane)).reshape(N)


def encode(rows, nblk):
    """(n, C) rows (n <= GL) -> per block the slot vector (token on the real part of its lane)."""
    rows = np.asarray(rows, dtype=np.float64)
    full = np.zeros((GL, nblk * GNCH))
    full[:rows.shape[0], :rows.shape[1]] = rows
    return [np.ascontiguousarray(full[:, k * GNCH:(k + 1) * GNCH].T.reshape(N)).astype(complex) for k in range(nblk)]


def decode_image_lanes(cts, n, C=None):
    """Rows of to_image_lanes' output (tokens on the real lanes of LANES, NCH channels per block)."""
    x = np.concatenate([np.asarray(c).real.reshape(NCH, LANES).T for c in cts], 1)[:n]
    return x if C is None else x[:, :C]


def to_image_lanes(rt, T, n_tok, C):
    """C-channel rows from the text layout (channel c at slot (c % GNCH) GL + lane of block c // GNCH) to the image's
    (slot (c % NCH) LANES + lane of block c // NCH): per image block, its channels rotated to the front, then spread
    from stride GL to stride LANES bit by bit of the channel index (the high bits first: no two values meet), one
    masked product (a level) per bit."""
    ops = rt.ops
    nbits = (NCH - 1).bit_length()
    gap = LANES - GL
    out = []
    for kb in range(-(-C // NCH)):
        c0 = kb * NCH
        src, off = divmod(c0, GNCH)                            # the block, and the first channel's offset in it
        x = ops.rotate(T[src], off * GL) if off else T[src]
        x = room_hint(rt, x, nbits + 1)
        nch = min(NCH, C - c0, GNCH - off)
        cs = np.repeat(np.arange(nch), GL)
        ls = np.tile(np.arange(GL), nch)
        live = ls < n_tok
        cs, ls = cs[live], ls[live]
        pos = cs * GL + ls                                     # where each value sits now
        for i in reversed(range(nbits)):
            mv = (cs >> i) & 1 == 1
            m_mv = np.zeros(N)
            m_mv[pos[mv]] = 1.0
            y = rt.mult_mask(x, ("g.relayout.mv", kb, i, n_tok), lambda m=m_mv: m)
            if i == nbits - 1:                                 # the first step also drops what is not this block's
                m_st = np.zeros(N)
                m_st[pos[~mv]] = 1.0
                x = rt.mult_mask(x, ("g.relayout.st", kb, n_tok), lambda m=m_st: m)
            else:
                x = ops.sub(x, y)
            x = ops.add(x, ops.rotate(y, -gap * (1 << i)))
            pos = np.where(mv, pos + gap * (1 << i), pos)
        assert np.array_equal(pos, cs * LANES + ls)
        out.append(x)
    return out
