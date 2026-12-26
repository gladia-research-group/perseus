"""The softmax of a short attention: exp, then rounds of p <- p^2 / sum p^2, on two real score ciphertexts at once."""
from __future__ import annotations

import zlib

import numpy as np

from perseus.settings import switch_on
from perseus.impl.prefill import join, split

from .layout import LANES, NCH, lane_vec
from .refresh import GUARD, Room, joint_force


def sm_fold():
    """PF_SM_FOLD=1 (Llama's SM_FOLD idea): the exp's domain slope folded into the mask that scales the scores, its shift a
    free add (softmax_pair exp_prescaled=): a level, exact."""
    return switch_on("PF_SM_FOLD")


def softmax_pair(rt, a, b, valid, J, nl, site, exp_prescaled=False):
    """Softmax over each aligned J-channel group of the real scores a and b (Llama prefill's PF_SM_PAIR):
    exp((s - c) 2^-r) by nl.exp, then r rounds p <- p^2 / sum p^2 (nl.recip), the division first by the group sum. Each
    group sum is taken on their join (one ladder for both) with its refresh there, each round's p refresh on the join,
    split back (2 Re, 2 Im).
    The split's 2 costs nothing: a round normalizes (q / sum q is homogeneous in p) and the reciprocal reads the sum
    it is given (nl.recip's dscale); p after a normalization is half the softmax, the last one doubled by an add.
    `valid`: the slot validity (lane x channel). Returns (pa, pb)."""
    ops = rt.ops
    first = lane_vec(np.ones(LANES), (np.arange(NCH) % J == 0).astype(float))
    vtag = zlib.crc32(valid.tobytes())

    def norm(xa, xb, c, i):
        """(xa, xb) / their group sums: xa, xb carry c times the true values; returns half the normalized pair."""
        s = ops.rotate_and_sum(join(ops, xa, xb), LANES, J * LANES)
        s = rt.mult_mask(s, (site, "gsum", J, i), lambda: first)
        s = ops.rotate_and_sum(s, -LANES, J * LANES)
        need = nl.recip_cost(f"{site}.sum{i}")
        if need is not None:
            s = Room(rt).need(s, *need)
        da, db = split(ops, s)                                      # 2 c sum
        return (ops.mult(xa, nl.recip(rt, da, f"{site}.sum{i}", 2.0 * c)),
                ops.mult(xb, nl.recip(rt, db, f"{site}.sum{i}", 2.0 * c)))
    za, zb = (rt.mult_mask(nl.exp(rt, x, site + ".exp", prescaled=exp_prescaled), (site, "valid", vtag),
                           lambda: valid) for x in (a, b))
    pa, pb = norm(za, zb, 1.0, 0)
    c = 0.5
    for i in range(nl.sm_rounds(site)):
        # p's refresh on the join where the round (the square, the reciprocal's product) does not fit
        if ops.level(pa) + 4 + (2 if ops.noise_deg(pa) > 1 else 0) > GUARD:
            pa, pb = split(ops, ops.bootstrap(join(ops, pa, pb)) if joint_force()
                           else ops.bootstrap_hint(join(ops, pa, pb), GUARD - 4, True))
            c *= 2.0
        pa, pb = norm(ops.square(pa), ops.square(pb), c * c, i + 1)
        c = 0.5
    return ops.add(pa, pa), ops.add(pb, pb)
