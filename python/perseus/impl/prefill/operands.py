"""One attention's K and V by chunk, the rotations of its operands made so far, and the windows of the packed layout."""
from __future__ import annotations

import math

import numpy as np

from ..layout import lanes_mask
from .chunks import Chunks
from .lanes import lane_rotate, lane_rotate_all
from .scores import _bsgs_on
from .switches import _LANE_HOIST, _PACK


def complex_pair(ops, xs):
    """xs[0] + i xs[1] (one operand: itself)."""
    return xs[0] if len(xs) == 1 else ops.add(xs[0], ops.mult_i(xs[1]))


class Operands:
    """The real chunks K / V (`src`), the query sets' index, and the caches of their rotations. A packed ciphertext has
    nw windows of W blocks; under PF_ATTN_BSGS the baby offsets are b < Bb and it holds one giant step."""

    def __init__(self, rt, Qs, K, V, ch: Chunks):
        self.rt, self.ops, self.d, self.ch = rt, rt.ops, rt.dims, ch
        d = self.d
        self.src = {"K": K, "V": V}
        self.qset = {id(Q): j for j, Q in enumerate(Qs)}      # a query set's key in the rotation caches
        self.gscale = 1.0 / math.sqrt(d.d_head_real)
        self.nw = 1 << _PACK
        self.W = d.d_head // self.nw
        self.Bb = 2 * self.nw
        self.bsgs = _bsgs_on(ch)
        if self.bsgs and (d.d_head % ch.t or ch.t % self.Bb):
            raise ValueError("PF_ATTN_BSGS: needs d_head a multiple of t lanes, t a multiple of the baby range")
        self.blk_of = np.arange(d.N) // d.tH
        self.lane_of = np.arange(d.N) % d.t
        self.start = self.blk_of % self.W == 0
        self.owns, self.crossed = {}, {}
        self.rots, self.cycs, self.wsums = {}, {}, {}

    # ── K / V at every lane offset ──
    def own(self, name, c, nq):
        """Chunk c's operand at each offset of its own lanes: plain rotations (bidirectional: cyclic ones)."""
        if (name, c) not in self.owns:
            x, ops = self.src[name][c], self.ops
            self.owns[(name, c)] = (
                [x] + [lane_rotate(self.rt, x, e, f"pf.{name.lower()}rot") for e in range(1, self.ch.t)]
                if self.ch.bidir else [x] + ops.rotate_many(x, [-e for e in range(1, nq)]))

    def cross(self, name, cp, e):
        """An earlier chunk cp's operand at cyclic lane offset e."""
        if (name, cp, e) not in self.crossed:
            x, site = self.src[name][cp], f"pf.{name.lower()}rot"
            if _LANE_HOIST and e:
                for f, y in lane_rotate_all(self.rt, x, site, _LANE_HOIST).items():
                    self.crossed[(name, cp, f)] = y
            else:
                self.crossed[(name, cp, e)] = lane_rotate(self.rt, x, e, site)
        return self.crossed[(name, cp, e)]

    def pair(self, name, c, grp):
        """The complex operand of a pair of offsets, for query chunk c (after `own`)."""
        return complex_pair(self.ops, [self.owns[(name, c)][e] if cp == c else self.cross(name, cp, e)
                                       for _, cp, e in grp])

    # ── rotations by baby and giant steps ──
    def prime(self, tag, x, steps):
        """Plain rotations of x (one hoisted call for the new steps)."""
        new = sorted({s % self.d.N for s in steps} - {0} - {s for t_, s in self.rots if t_ == tag})
        for s, y in zip(new, self.ops.rotate_many(x, new) if new else []):
            self.rots[(tag, s)] = y

    def prime_babies(self, name, c, nq):
        """Chunk c's operand at its own baby offsets."""
        t = self.d.t
        bs = range(1, self.Bb) if self.ch.bidir else range(1, min(self.Bb, nq))
        self.prime((name, c), self.src[name][c], [-b for b in bs] + ([t - b for b in bs] if self.ch.bidir else []))

    def rot_of(self, tag, x, s):
        s %= self.d.N
        if s == 0:
            return x
        if (tag, s) not in self.rots:
            self.prime(tag, x, [s])
        return self.rots[(tag, s)]

    def cyc(self, tag, x, e, site):
        """lane_rotate(x, e) on the cached plain rotations of x."""
        rt, d = self.rt, self.d
        e %= d.t
        if e == 0:
            return x
        if (tag, e) not in self.cycs:
            hi = rt.mult_mask(self.rot_of(tag, x, -e), (site + ".hi", e),
                              lambda: lanes_mask(d.N, d.N // d.t, d.t, [1.0 if j >= e else 0.0 for j in range(d.t)]))
            lo = rt.mult_mask(self.rot_of(tag, x, d.t - e), (site + ".lo", e),
                              lambda: lanes_mask(d.N, d.N // d.t, d.t, [1.0 if j < e else 0.0 for j in range(d.t)]))
            self.cycs[(tag, e)] = self.ops.add(hi, lo)
        return self.cycs[(tag, e)]

    def baby(self, name, c, cp, b):
        """Chunk cp's operand lane-rotated by baby offset b: plain within chunk c, cyclic across chunks (and within a
        bidirectional chunk)."""
        x, ch, Bb = self.src[name][cp], self.ch, self.Bb
        if cp == c and not ch.bidir:
            return self.rot_of((name, cp), x, -b)
        self.prime((name, cp), x, [self.d.t - j for j in range(1, Bb)] + ([-j for j in range(1, Bb)] if ch.bidir else []))
        return self.cyc((name, cp), x, b, f"pf.{name.lower()}rot")

    def baby_pair(self, name, c, grp):
        """The complex operand of a pair of offsets at their baby parts, for query chunk c."""
        return complex_pair(self.ops, [self.baby(name, c, cp, e % self.Bb) for _, cp, e in grp])

    # ── the packed layout ──
    def win_mask(self, a, lo=0):
        """Blocks [aW - lo, aW - lo + W): window a (pack), lo = W - 1: what the forward broadcast fills from aW."""
        return ((self.blk_of - a * self.W + lo) % self.d.d_head < self.W).astype(float)

    def lane_parts(self, shift, L, cyclic):
        """(slot shift, lane select) of a lane shift by L riding a block shift: the lanes below t - L move L up in
        their own lane group; cyclic: the others move L - t (wrap)."""
        t = self.d.t
        out = [(shift + L, self.lane_of < t - L)]
        if cyclic and L:
            out.append((shift + L - t, self.lane_of >= t - L))
        return out
