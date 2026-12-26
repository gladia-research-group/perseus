"""A linear map between ciphertexts as plaintext diagonals: the diagonals {offset: plaintext} of one (output ct, input
ct) pair, applied as baby-step / giant-step (the baby rotations of an input ciphertext hoisted once, the giants after the
sum over inputs), the split chosen per map to minimise the rotations."""
from __future__ import annotations

import numpy as np

from .stream import _LazyRowVecs, _LazyVecs


def _centered(k, n):
    k = int(k) % n
    return k - n if k > n // 2 else k


def _sum_terms(ops, terms, name, bank, rows_key):
    """sum_t ct_t * vec_t: `terms` [(ct, vector callable, plaintext key)]. A map with a `bank` (and ops with the
    fused streamed sum) records one mult_coeff_sum over its rows; else mult_pt + add_inplace (the named plaintexts)."""
    if bank is not None and hasattr(ops, "mult_coeff_sum"):
        from perseus.impl.stream import StreamRows
        idx = bank.rows_idx.get((name,) + rows_key)
        if idx is None:
            idx = bank.rows_idx[(name,) + rows_key] = bank.add(name, [v for _c, v, _k in terms])
        rows = StreamRows(name, idx, _LazyRowVecs(bank, name))
        tags = bank.tags(name, idx)
        return ops.mult_coeff_sum([c for c, _v, _k in terms], rows, tags, _LazyVecs(terms))
    acc = None
    for c, v, k in terms:
        t = ops.mult_pt(c, v(), key=k)
        if acc is None:
            acc = t
        else:
            ops.inplace_add(acc, t)
    return acc


def _giant_sum(ops, groups, name, bank, jo):
    """sum_g rot(sum_t ct_t * vec_t, g): `groups` {giant: terms}, each giant's inner sum then its rotation added."""
    acc = None
    for g in sorted(groups):
        s = _sum_terms(ops, groups[g], name, bank, (jo, g))
        p = s if g == 0 else ops.rotate(s, g)
        if acc is None:
            acc = p
        else:
            ops.inplace_add(acc, p)
    return acc


class LinearMap:
    """A linear map between ciphertext lists as plaintext diagonals: `diags[(jo, ji)] = {offset: vector}` (offsets mod
    slots; y_jo[s] = sum_ji sum_k P_k[s] x_ji[s + k]). `apply` runs it as BSGS with the baby step `n1` (offsets split
    k = giant + baby, both centered), chosen to minimise n_in |babies| + n_out |giants| unless given."""

    def __init__(self, diags, n_in, n_out, slots, name=None, bias=None, n1=None, hoist_weight=0.6):
        self.slots, self.n_in, self.n_out, self.name = slots, n_in, n_out, name
        self.diags = {key: {k % slots: v for k, v in d.items()} for key, d in diags.items()}
        self.bias = bias or {}
        offs = {k for d in self.diags.values() for k in d}
        if n1 is None:
            best = None
            n = 1
            while n <= slots:
                bab, gia = self._split(n)
                cost = hoist_weight * sum(len(b) for b in bab.values()) + sum(len(g) for g in gia.values())
                if best is None or cost < best[0]:
                    best = (cost, n)
                n *= 2
            n1 = best[1]
        self.n1 = n1
        self.babies, self.giants = self._split(n1)
        self.n_offsets = len(offs)

    def _bg(self, k, n1):
        c = _centered(k, self.slots)
        b = ((c + n1 // 2) % n1) - n1 // 2
        return b, c - b

    def _split(self, n1):
        bab, gia = {}, {}
        for (jo, ji), d in self.diags.items():
            for k in d:
                b, g = self._bg(k, n1)
                bab.setdefault(ji, set()).add(b)
                gia.setdefault(jo, set()).add(g)
        return bab, gia

    @property
    def n_pts(self):
        return sum(len(d) for d in self.diags.values())

    def rotations(self):
        steps = {b for s in self.babies.values() for b in s} | {g for s in self.giants.values() for g in s}
        return sorted({s % self.slots for s in steps} - {0})

    def stats(self):
        return {"pts": self.n_pts, "n1": self.n1, "babies": sum(len(b - {0}) for b in self.babies.values()),
                "giants": sum(len(g - {0}) for g in self.giants.values()), "offsets": self.n_offsets}

    bank = None     # a StreamBank: the plaintexts streamed as coefficient rows (planned runs)

    def apply(self, ops, xs):
        assert len(xs) == self.n_in, (len(xs), self.n_in, self.name)
        babies = {}
        for ji, bs in self.babies.items():
            steps = sorted(bs)
            rots = ops.rotate_many(xs[ji], [s for s in steps if s])
            it = iter(rots)
            babies[ji] = {s: (xs[ji] if s == 0 else next(it)) for s in steps}
        ys = []
        for jo in range(self.n_out):
            groups = {}
            for ji in range(self.n_in):
                d = self.diags.get((jo, ji))
                if not d:
                    continue
                for k in sorted(d, key=lambda k: self._bg(k, self.n1)):
                    b, g = self._bg(k, self.n1)
                    key = None if self.name is None else f"{self.name}.{jo}.{ji}.{k}"
                    vec = (lambda v=d[k], g=g: np.roll(v() if callable(v) else v, g))
                    groups.setdefault(g, []).append((babies[ji][b], vec, key))
            acc = _giant_sum(ops, groups, self.name, self.bank, jo)
            if jo in self.bias:
                key = None if self.name is None else f"{self.name}.{jo}.bias"
                acc = ops.add_pt(acc, self.bias[jo], key=key)
            ys.append(acc)
        return ys


class _Diag:
    """One conv diagonal, built on demand: entries (output pixel-(0, 0) slot, weight, tap)."""
    __slots__ = ("n", "P", "W", "T", "vidx")

    def __init__(self, n, P, W, T, vidx):
        self.n, self.P, self.W, self.T, self.vidx = n, P, W, T, vidx

    def __call__(self):
        vec = np.zeros(self.n)
        for t in np.unique(self.T):
            sel = self.T == t
            v = self.vidx[t]
            vec[(self.P[sel][:, None] + v[None, :]).reshape(-1)] = np.repeat(self.W[sel], len(v))
        return vec


def triples_map(rows, cols, vals, n, name=None, bias=None, n1=None):
    """A one-ciphertext map from (output slot, input slot, weight) triples."""
    rows, cols, vals = map(np.asarray, (rows, cols, vals))
    k = (cols - rows) % n
    dd = {}
    for key in np.unique(k):
        sel = k == key
        vec = np.zeros(n)
        np.add.at(vec, rows[sel], vals[sel])
        dd[int(key)] = vec
    return LinearMap({(0, 0): dd}, 1, 1, n, name=name, bias={0: bias} if bias is not None else None, n1=n1)
