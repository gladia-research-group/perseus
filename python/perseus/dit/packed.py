"""Per-token and per-head values on the blocked layout: their totals, and several of them through one evaluation of a
scalar map.

A per-token statistic (on every channel of its lane) or a per-head value (on every channel of the head) fills a
ciphertext with copies. Up to R of them share one evaluation of the scalar map: input i keeps the channels of
class i (channel % R == i for a lane statistic, channel % P == i within a P-channel group for a head value), the
map runs once on the sum (unused classes hold `fill`, inside the map's band), and output i is its class spread back
(blocked.norm_blocked's regions)."""
from __future__ import annotations

import numpy as np

from .layout import LANES, N, NCH, lane_vec


def packed_lane_map(rt, xs, fn, site, R=8, fill=1.0, lanes=None):
    """[fn(x) for x in xs]: real ciphertexts each constant over the channels of a lane; `lanes` ((LANES,) per x): the
    outputs times their lane pattern (taken into the class masks: no level)."""
    lps = [np.ones(LANES)] * len(xs) if lanes is None else [np.asarray(l, dtype=np.float64) for l in lanes]
    ops = rt.ops
    out = []
    for i0 in range(0, len(xs), R):
        grp = xs[i0:i0 + R]
        acc = None
        for i, x in enumerate(grp):
            m = rt.mult_mask(x, (site, "plm.in", R, i), lambda i=i: lane_vec(np.ones(LANES), np.arange(NCH) % R == i))
            acc = m if acc is None else ops.add(acc, m)
        if len(grp) < R:                      # the unused classes in the map's band
            acc = rt.add_mask(acc, (site, "plm.fill", R, len(grp), fill), lambda n=len(grp): lane_vec(
                np.ones(LANES), np.where(np.arange(NCH) % R >= n, fill, 0.0)))
        y = fn(acc)
        for i in range(len(grp)):
            lp = lps[i0 + i]
            m = rt.mult_mask(y, (site, "plm.out", R, i) + (() if lanes is None else ("lanes", lp.tobytes())),
                             lambda i=i, lp=lp: lane_vec(lp, np.arange(NCH) % R == i))
            out.append(ops.rotate_and_sum(m, LANES, R * LANES) if R > 1 else m)
    return out


def packed_group_map(rt, xs, fn, site, P=32, fill=1.0, out_scale=1.0):
    """[fn(x) for x in xs]: real ciphertexts each constant over every aligned group of P channels; `out_scale`: the
    outputs times it (on the unpack masks: no level)."""
    ops = rt.ops
    out = []
    for i0 in range(0, len(xs), P):
        grp = xs[i0:i0 + P]
        acc = None
        for i, x in enumerate(grp):
            m = rt.mult_mask(x, (site, "pgm.in", P, i), lambda i=i: lane_vec(np.ones(LANES), np.arange(NCH) % P == i))
            acc = m if acc is None else ops.add(acc, m)
        if len(grp) < P:                      # the unused classes in the map's band
            acc = rt.add_mask(acc, (site, "pgm.fill", P, len(grp), fill), lambda n=len(grp): lane_vec(
                np.ones(LANES), np.where(np.arange(NCH) % P >= n, fill, 0.0)))
        y = fn(acc)
        for i in range(len(grp)):
            m = rt.mult_mask(y, (site, "pgm.out", P, i) + (() if out_scale == 1.0 else (out_scale,)),
                             lambda i=i: lane_vec(np.ones(LANES), out_scale * (np.arange(NCH) % P == i)))
            m = ops.rotate(m, i * LANES) if i else m                  # to the group's first channel
            out.append(ops.rotate_and_sum(m, -LANES, P * LANES))
    return out


def lane_total(rt, x, site, scale=1.0):
    """The sum over the LANES lanes of each channel, times `scale`, on every lane (real input)."""
    ops = rt.ops
    s = ops.rotate_and_sum(x, 1, LANES)                               # lane 0 holds the channel's sum
    s = rt.mult_mask(s, (site, "lane0", scale), lambda: lane_vec(scale * (np.arange(LANES) == 0)))
    return ops.rotate_and_sum(s, -1, LANES)


def head_total(rt, x, DH, site, scale=1.0):
    """The sum over each head's DH channels, times `scale`, on all of the head's channels (lane-wise)."""
    ops = rt.ops
    s = ops.rotate_and_sum(x, LANES, DH * LANES)                      # the head's first channel holds the sum
    s = rt.mult_mask(s, (site, "head0", scale),
                     lambda: lane_vec(np.ones(LANES), scale * (np.arange(NCH) % DH == 0)))
    return ops.rotate_and_sum(s, -LANES, DH * LANES)


def token_stat(rt, Xh, inv_w, dim, site, row0=None):
    """Per token of one half (Xh[k]: 2x the half's real features), mean_c (x_c / w_c)^2 over the dim real channels on
    every slot of the token's lane (inv_w: (n_blk NCH,) 1 / w on the real channels, 0 on the padding). `row0[k]`: the
    channel row block k's real channels start at in Xh[k] (a partly filled block shared by several chunk pairs: this
    pair's rows; the weight mask selects them, the other pairs' rows drop out of the sum at no level)."""
    ops = rt.ops
    sq = None
    for k, x in enumerate(Xh):
        wk = 0.5 * inv_w[k * NCH:(k + 1) * NCH] / np.sqrt(dim)
        if not np.any(wk):
            continue
        r0 = int(row0[k]) if row0 is not None else 0
        wk = np.roll(wk, r0) if r0 else wk
        y = rt.mult_mask(x, (site, "stat.w", k) + ((r0,) if r0 else ()), lambda wk=wk: lane_vec(np.ones(LANES), wk))
        y = ops.square(y)
        sq = y if sq is None else ops.add(sq, y)
    return ops.rotate_and_sum(sq, LANES, N)
