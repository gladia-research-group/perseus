"""Conv2d on the multiplexed layout (geometry.py). A stride-s conv from gap g to gap g s maps output (h, w) to input
(s h + di, s w + dj): the slot offset is
    d S + (g di + ui - uo) GRID + (g dj + vi - vo)
whatever the pixel, so the conv is a sum of plaintext diagonals times rotations (linear.LinearMap), each diagonal carrying
the weights, the padding mask and the output-validity mask (every slot that is not a valid output pixel is an exact
0), one level per conv. The grid's spare rows / columns (GRID > g H) are those zeros: a rotation by one pixel reads
zero padding there."""
from __future__ import annotations

import numpy as np

from .geometry import MGeom
from .linear import LinearMap, _Diag


def conv_map(W, b, gi: MGeom, go: MGeom, stride=1, taps=None, name=None, n1=None):
    """The conv `W` (Co, Ci, T) over `taps` [(di, dj)] (default: the k x k kernel of W (Co, Ci, k, k), padding
    k // 2) from `gi` to `go` (go.g = gi.g stride) as a `LinearMap`; bias `b` (Co,) on the valid output pixels."""
    W = np.asarray(W, dtype=np.float64)
    if taps is None:
        k = W.shape[-1]
        p = k // 2
        taps = [(i - p, j - p) for i in range(k) for j in range(k)]
        W = W.reshape(W.shape[0], W.shape[1], -1)
    Co, Ci, T = W.shape
    assert T == len(taps) and Ci == gi.C and Co == go.C, (W.shape, len(taps), gi, go)
    assert go.g == gi.g * stride and go.grid == gi.grid and go.slots == gi.slots, (gi, go, stride)
    n, S, grid = gi.slots, gi.S, gi.grid
    # per tap: the (go.H, go.H) validity of the input pixel, in output-pixel coordinates
    ho = np.arange(go.H)
    valid = []
    for di, dj in taps:
        r, c = stride * ho + di, stride * ho + dj
        valid.append(((r >= 0) & (r < gi.H))[:, None] & ((c >= 0) & (c < gi.H))[None, :])
    pix_o = go.pixel_index()                         # (H, H) offsets at sub (0, 0)
    # output channel positions over every block of the ciphertext (replicas included)
    q = np.repeat(np.arange(go.Q), go.sub)
    so = np.tile(np.arange(go.sub), go.Q)
    lo = go.blocks()[q] * go.sub + so
    uo, vo = so // go.g, so % go.g
    ok_o = lo < go.cpc                               # sub-positions past cpc are empty
    li = np.arange(gi.cpc)
    bi, ui, vi = gi.chan_pos(li)
    vidx = [pix_o[vm] for vm in valid]              # per tap: the valid output pixels' offsets
    diags = {}
    bias = {}
    for jo in range(go.n_ct):
        co = jo * go.cpc + lo
        okc = ok_o & (co < Co)
        base = q * S + uo * grid + vo                # output slot of pixel (0, 0)
        for ji in range(gi.n_ct):
            ci = ji * gi.cpc + li
            oki = ci < Ci
            d = (bi[None, :] - q[:, None]) % gi.nb   # (n_pos_o, cpc_i)
            K, P, Wv, Tt = [], [], [], []
            for t, (di, dj) in enumerate(taps):
                if not valid[t].any():
                    continue
                w = np.where(okc[:, None] & oki[None, :],
                             W[np.minimum(co, Co - 1)[:, None], np.minimum(ci, Ci - 1)[None, :], t], 0.0)
                pos, inn = np.nonzero(w)
                if not len(pos):
                    continue
                A = gi.g * di + ui[inn] - uo[pos]
                B = gi.g * dj + vi[inn] - vo[pos]
                K.append((d[pos, inn] * S + A * grid + B) % n)
                P.append(base[pos])
                Wv.append(w[pos, inn])
                Tt.append(np.full(len(pos), t))
            if not K:
                continue
            K, P, Wv, Tt = (np.concatenate(a) for a in (K, P, Wv, Tt))
            order = np.lexsort((Tt, K))
            K, P, Wv, Tt = K[order], P[order], Wv[order], Tt[order]
            cut = np.flatnonzero(np.diff(K)) + 1
            starts = np.concatenate([[0], cut])
            ends = np.concatenate([cut, [len(K)]])
            diags[(jo, ji)] = {int(K[a]): _Diag(n, P[a:e], Wv[a:e], Tt[a:e], vidx) for a, e in zip(starts, ends)}
        if b is not None and np.any(b):
            bb = np.where(okc, np.asarray(b, dtype=np.float64)[np.minimum(co, Co - 1)], 0.0)
            vec = np.zeros(n)
            vec[(base[:, None] + pix_o.reshape(-1)[None, :]).reshape(-1)] = np.repeat(bb, go.H * go.H)
            bias[jo] = vec
    return LinearMap(diags, gi.n_ct, go.n_ct, n, name=name, bias=bias, n1=n1)
