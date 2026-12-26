"""SANA's earlier examples.sana.fold: the folded hidden width on the image's G chunk pairs (dit.hidden: any)."""
from __future__ import annotations

import numpy as np

from perseus.dit import hidden as H
from perseus.dit import linear_attention as LA
from perseus.dit.hidden import FOLD_PAIRS, RB, Folded
from perseus.dit.layout import LANES, N, NCH, lane_vec
from perseus.examples.sana.block import block as _block
from perseus.examples.sana.layout import G, IMAGE

from .sana import Hooks, RowLin

NF = H.n_folded(G)                 # folded ciphertexts per hidden tensor


class FH(Folded):
    """dit.hidden.Folded of the image's G chunk pairs."""

    def __init__(self, rows, rem):
        super().__init__(rows, rem)
        assert len(self.rows) == G and len(self.rem) == NF

    @staticmethod
    def n_cts(G=G):
        return Folded.n_cts(G)

    @classmethod
    def from_flat(cls, xs, G=G):
        return super().from_flat(xs, G)

    def map(self, fn):
        return as_fh(super().map(fn))

    def add(self, ops, other):
        return as_fh(super().add(ops, other))

    def norm_rows(self):
        """norm_blocked's Xs (each pair's block 2 = its folded ciphertext) and row0."""
        return ([list(self.rows[g]) + [self.rem[g // FOLD_PAIRS]] for g in range(G)],
                lambda g, k: RB * (g % FOLD_PAIRS) if k == 2 else 0)


def as_fh(X):
    return FH(X.rows, X.rem) if isinstance(X, Folded) and not isinstance(X, FH) else X


def group(f):
    return H.group(f, G)


def sub_mask(j, vals=None):
    """Slot vector: 1 (or `vals` (RB,) per channel) on sub-block j's rows, 0 elsewhere."""
    ch = np.zeros(NCH)
    ch[j * RB:(j + 1) * RB] = 1.0 if vals is None else np.asarray(vals)
    return lane_vec(np.ones(LANES), ch)


def from_blocks(ops, out_rows):
    """FH from per-pair [block 0, block 1, block 2 on pair g's rows only (zero elsewhere)]: the folded block summed."""
    rem = []
    for f in range(NF):
        acc = None
        for g in group(f):
            acc = out_rows[g][2] if acc is None else ops.add(acc, out_rows[g][2])
        rem.append(acc)
    return FH([r[:2] for r in out_rows], rem)


def norm(rt, X, cfg, ch, B):
    return as_fh(X.norm(rt, cfg, ch, B))


def unscale(rt, X, r, site):
    return as_fh(X.unscale(rt, r, site))


def unfold_vals(vals):
    return H.unfold_vals(vals, G)


def fold_vals(blocks):
    """[g][3] slot vectors (unfolded) -> FH.flat order slot vectors (the inverse of unfold_vals on the real rows)."""
    flat = [np.asarray(v) for g in range(G) for v in blocks[g][:2]]
    for f in range(NF):
        acc = np.zeros(N, dtype=complex)
        for g in group(f):
            b2 = np.asarray(blocks[g][2]).reshape(NCH, LANES).copy()
            b2[RB:] = 0.0
            acc += np.roll(b2.reshape(N), (g % FOLD_PAIRS) * RB * LANES)
        flat.append(acc)
    return flat


def linear_attention(rt, Q, K, V, wk, nl, site, delta=1e-15, out_scale=1.0):
    return as_fh(LA.linear_attention(rt, IMAGE, Q, K, V, wk, Hooks(nl), site, delta, out_scale))


class FoldLin(RowLin):
    """A caller's `lin(rt, X, Lin, fold_out=)` for the new block."""

    def __call__(self, rt, X, w, hidden=False):
        return self.lin(rt, as_fh(X), w, **({"fold_out": True} if hidden else {}))


def block(rt, X, bw, Kb, Vb, nl, lin, b):
    """model.block on the folded residual."""
    return as_fh(_block(rt, X, bw, Kb, Vb, Hooks(nl), FoldLin(lin), b))
