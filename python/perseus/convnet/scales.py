"""The scale every activation is carried at. A ReLU reads its input divided by the site's scale B, a number or one per
channel; the convs carry the divisions. An activation added unchanged to a later conv's output is carried at that
output's scale, so an identity shortcut costs no product: the ReLU before it takes the ratio as its gain, one number
(the sites joined by identities share their profile over the channels, Arch.ties)."""
from __future__ import annotations

import numpy as np


def ratio(a, b, what):
    """a / b, the same for every channel."""
    v = np.atleast_1d(np.asarray(a, dtype=np.float64) / b)
    if not np.allclose(v, v[0], rtol=1e-6, atol=0.0):
        raise ValueError(f"{what}: a gain a channel ({v.min()} to {v.max()}); tie the scales over identity shortcuts")
    return float(v[0])


def carry(blocks, B, half=1.0):
    """({site: scale its activation is carried at}, {site: gain}) of the activations a block or the head reads, from
    `B` {site: scale}. `half`: the factor a layout's conv outputs are divided by besides B (2 where a complex
    ciphertext is split into its real and imaginary parts, which doubles)."""
    ends = ["stem"] + [b.sites[-1] for b in blocks]
    at = {p: B[p] for p in ends}
    for p, b in zip(ends, blocks):
        if b.shortcut is None:
            at[p] = half * B[b.sites[-1]]
    return at, {p: ratio(B[p], at[p], p) for p in ends}


def fold(Wb, s_in, s_out):
    """The conv (W, b) from inputs carried at `s_in` to outputs divided by `s_out`."""
    W, b = Wb
    if np.ndim(s_in) == 0 and np.ndim(s_out) == 0:
        return W * (s_in / s_out), b / s_out
    col = lambda v, shape: np.reshape(v, shape) if np.ndim(v) else v
    return W * col(s_in, (1, -1, 1, 1)) / col(s_out, (-1, 1, 1, 1)), b / col(s_out, (-1,))
