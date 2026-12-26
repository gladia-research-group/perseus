"""Decisions by scheme switching (impl/tfhe.py) in a network on the gapped layout: the ReLU's sign from a TFHE LUT, and
the encrypted one-hot of the logits' argmax as a last stage."""
from __future__ import annotations

import numpy as np

from .activation import Exact
from .maps.gapped import S

SCALE = 0.5             # the ReLU inputs read x / (B SCALE): the sign LUT's (-2, 2)


class SignSwitch(Exact):
    """gain * ReLU as x * (gain * step(x)), the step from the LUT on the layout's valid slots of the first channel copy,
    written to every copy by the switch's repack (the gapped layout fills a ciphertext with copies of its channels; the
    gaps come back zero), one product. x = input / (B / 2) on (-1.33, 1.33): twice the resolution a general LUT's [-1, 1)
    would allow. The sign is exact up to the switch's noise band, so the float form is the exact ReLU."""

    def __init__(self, scales):
        """`scales`: {site: B} of the composite-sign configuration."""
        super().__init__({k: v * SCALE for k, v in scales.items()})

    def __call__(self, ops, xs, site, gain=1.0, geom=None, mask=None):
        from perseus.impl import tfhe
        masks = geom.pack(np.ones((geom.C, geom.H, geom.H)))
        lut = tfhe.scaled_step(gain)
        span = geom.cpc * S            # one copy of the channels
        copies = list(range(span, geom.slots, span))
        out = []
        for j, x in enumerate(xs):
            idx = np.nonzero(np.real(masks[j][:span]))[0]
            sl = tfhe.register_slots(f"g{geom.C}x{geom.H}/{geom.g}.{j}", idx, copies)
            s = tfhe.tfhe_lut(ops, x, lut, sl)
            out.append(np.real(x) * s if isinstance(x, np.ndarray) else ops.mult(x, s))
        return out


class Argmax:
    """The stage after the head: the logits and the one-hot of their argmax, by two LUTs. Logit c sits at slot c S (the
    head's geometry `g`: cpc channel blocks, one pixel each). D[c S + k] = (l_c - l_{(c + k) mod cpc}) scale for the k with
    (c + k) mod cpc a class (hoisted rotations of the logits, each times a mask carrying the scale); s = step(D) (one
    switch on those slots); the wins of c = sum_k s[c S + k] (hoisted rotations, masked to the class slots, / cpc);
    one-hot = [wins = C - 1] (a second switch on the C class slots). The step is a sign LUT (inputs on (-2, 2):
    |l_c - l_d| < 2 / scale). Ties are undefined; differences within the switch's noise band (~1 % of 1 / scale) may flip."""

    def __init__(self, g, scale=1 / 16):
        self.g, self.scale = g, float(scale)

    def __call__(self, ops, xs):
        from perseus.impl import tfhe
        C, cpc, n = self.g.C, self.g.cpc, self.g.slots
        L = xs[0]
        pairs = [(c, k) for c in range(C) for k in range(1, cpc) if (c + k) % cpc < C]
        ks = sorted({k for _c, k in pairs})
        mask = {k: np.zeros(n) for k in ks}
        for c, k in pairs:
            mask[k][c * S + k] = self.scale
        # slot c S + k: rot(L, -k) holds l_c, rot(L, k S - k) holds l_{c + k}
        rots = ops.rotate_many(L, [-k for k in ks] + [k * S - k for k in ks])
        terms = [ops.mult_pt(rots[i], mask[k], kind="mask") for i, k in enumerate(ks)]
        terms += [ops.mult_pt(rots[len(ks) + i], -mask[k], kind="mask") for i, k in enumerate(ks)]
        D = terms[0]
        for t in terms[1:]:
            D = ops.add(D, t)
        win = tfhe.register_slots("argmax.pairs", [c * S + k for c, k in pairs])
        st = tfhe.tfhe_lut(ops, D, tfhe.register_sign("sign01", 0.0, 1.0), win)
        cls = np.zeros(n)
        cls[[c * S for c in range(C)]] = 1.0 / cpc
        rs = ops.rotate_many(st, ks)
        wins = ops.mult_pt(rs[0], cls, kind="mask")
        for r in rs[1:]:
            wins = ops.add(wins, ops.mult_pt(r, cls, kind="mask"))
        top = tfhe.register_lut("argmax.top", lambda m, t=(C - 1.5) / cpc: (np.asarray(m) >= t).astype(np.float64))
        oh = tfhe.tfhe_lut(ops, wins, top, tfhe.register_slots("argmax.classes", [c * S for c in range(C)]))
        return [L, oh]

    def onehot(self, vals):
        """The one-hot from the stage's output slot vectors (its last ciphertext; class c at slot 0 of block c)."""
        v = np.real(np.asarray(vals[-1]))
        return np.array([v[c * S] for c in range(self.g.C)])
