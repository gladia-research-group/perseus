"""Real maps on pairs of real ciphertexts packed as one complex ciphertext, and the split into the pair and the join."""
from __future__ import annotations

import numpy as np

from .linear import LinearMap, _centered, _giant_sum


class ComplexMap:
    """A real `LinearMap` (n_in -> n_out real ciphertexts) on complex-packed ciphertexts: input z_j = x_2j + i x_2j+1,
    output w_j = y_2j + i y_2j+1 (a lone last ciphertext rides alone, imaginary part 0), every diagonal pair as
        w = sum_k A_k rot_k(z) + B_k rot_k(conj z),  A = (P_rr + P_ii + i (P_ir - P_ri)) / 2,
                                                       B = (P_rr - P_ii + i (P_ir + P_ri)) / 2
    (half the plaintexts and products of the real map, half its giant rotations; one conjugation per input). An input
    z that is real (a lone ciphertext) needs no conjugate: its term is (P_rr + i P_ir) rot_k(z). `scale` multiplies
    every output (model.py folds the 1/2 of the real / imaginary split into it)."""

    def __init__(self, m: LinearMap, scale=1.0, n1=None):
        self.m, self.slots, self.name = m, m.slots, m.name
        self.n_in, self.n_out = -(-m.n_in // 2), -(-m.n_out // 2)
        self.lone_in = m.n_in % 2 == 1          # the last complex input is real
        self.lone_out = m.n_out % 2 == 1
        self.scale = float(scale)
        self.n1 = m.n1 if n1 is None else n1
        self.keys = {}                          # (jo, ji) -> sorted offsets
        for (jo, ji), d in m.diags.items():
            self.keys.setdefault((jo // 2, ji // 2), set()).update(d)
        self.babies, self.giants = {}, {}
        for (jo, ji), ks in self.keys.items():
            for k in ks:
                b, g = m._bg(k, self.n1)
                self.babies.setdefault(ji, set()).add(b)
                self.giants.setdefault(jo, set()).add(g)

    def _real(self, ji):
        return self.lone_in and ji == self.n_in - 1

    def _vec(self, jo, ji, k):
        def get(a, b):
            d = self.m.diags.get((a, b), {}).get(k)
            if d is None:
                return 0.0
            return d() if callable(d) else d
        rr, ir = get(2 * jo, 2 * ji), get(2 * jo + 1, 2 * ji)
        if self._real(ji):
            return None, self.scale * (np.asarray(rr) + 1j * np.asarray(ir))
        ri, ii = get(2 * jo, 2 * ji + 1), get(2 * jo + 1, 2 * ji + 1)
        A = 0.5 * self.scale * ((np.asarray(rr) + ii) + 1j * (np.asarray(ir) - ri))
        B = 0.5 * self.scale * ((np.asarray(rr) - ii) + 1j * (np.asarray(ir) + ri))
        return B, A

    @property
    def n_pts(self):
        return sum(len(ks) * (1 if self._real(ji) else 2) for (jo, ji), ks in self.keys.items())

    def rotations(self):
        steps = {b for s in self.babies.values() for b in s} | {g for s in self.giants.values() for g in s}
        return sorted({s % self.slots for s in steps} - {0})

    def stats(self):
        return {"pts": self.n_pts, "n1": self.n1, "babies": sum(len(b - {0}) * (1 if self._real(ji) else 2)
                                                                for ji, b in self.babies.items()),
                "giants": sum(len(g - {0}) for g in self.giants.values()), "conj": self.n_in - self.lone_in}

    bank = None

    def apply(self, ops, zs):
        assert len(zs) == self.n_in, (len(zs), self.n_in, self.name)
        bab = {}
        for ji, bs in self.babies.items():
            steps = sorted(bs)
            srcs = [("z", zs[ji])] if self._real(ji) else [("z", zs[ji]), ("c", ops.conjugate(zs[ji]))]
            for tag, x in srcs:
                rots = ops.rotate_many(x, [s for s in steps if s])
                it = iter(rots)
                for s in steps:
                    bab[(ji, tag, s)] = x if s == 0 else next(it)
        ys = []
        for jo in range(self.n_out):
            groups = {}
            for ji in range(self.n_in):
                for k in sorted(self.keys.get((jo, ji), ()), key=lambda k: self.m._bg(k, self.n1)):
                    b, g = self.m._bg(k, self.n1)
                    B, A = self._vec(jo, ji, k)
                    for w, tag, v in ((1, "z", A), (0, "c", B)):
                        if v is None or not np.any(v):
                            continue
                        key = None if self.name is None else f"{self.name}.{jo}.{ji}.{k}.{tag}"
                        vec = (lambda jo=jo, ji=ji, k=k, w=w, g=g: np.roll(self._vec(jo, ji, k)[w], g))
                        groups.setdefault(g, []).append((bab[(ji, tag, b)], vec, key))
                    del A, B
            acc = _giant_sum(ops, groups, self.name, self.bank, jo)
            bias = [self.m.bias.get(2 * jo), self.m.bias.get(2 * jo + 1)]
            if any(x is not None for x in bias):
                vec = self.scale * ((bias[0] if bias[0] is not None else 0.0)
                                    + 1j * (bias[1] if bias[1] is not None else 0.0))
                key = None if self.name is None else f"{self.name}.{jo}.bias"
                acc = ops.add_pt(acc, vec, key=key)
            ys.append(acc)
        return ys


class RealOutMap:
    """A real `LinearMap` with one real output ciphertext (m.n_out == 1) on ComplexMap's input packing, its real part
    taken once at the end instead of the conjugate-input products. With complex inputs z_j = x_2j + i x_2j+1
        y = Re sum_j sum_k (P_k - i Q_k) rot_k(z_j)      (P, Q: the diagonals of x_2j, x_2j+1)
    (a lone real input's term is P_k rot_k(x)), and with one lone real input x (m.n_in == 1), folded once into
    x' = x + i rot(x, N/2), the diagonals k and k + N/2 in one product:
        y = Re sum_{k mod N/2} (P_k - i P_{k+N/2}) rot_k(x')
    Half the products of the real map's lone-output part in ComplexMap, no conjugated input (its baby rotations), the
    folded input's rotations over half the offsets; one conjugation for the real part (u + conj u = 2 Re u: the 1/2
    in the plaintexts), one rotation by N/2 for the fold. `apply` returns `scale` y (+ scale b), as ComplexMap's lone
    output w does."""

    def __init__(self, m: LinearMap, scale=1.0, n1=None, fold=True):
        assert m.n_out == 1, (m.name, m.n_out)
        self.m, self.slots, self.name, self.scale = m, m.slots, m.name, float(scale)
        self.n_in, self.n_out = -(-m.n_in // 2), 1
        self.fold = fold and m.n_in == 1
        n, h = m.slots, m.slots // 2
        half = 0.5 * self.scale
        diags = {}

        def get(ji, k):
            d = m.diags.get((0, ji), {}).get(k % n)
            if d is None:
                return 0.0
            return np.asarray(d() if callable(d) else d)
        if self.fold:
            cls = sorted({_centered(k % h, h) for k in m.diags.get((0, 0), {})})
            diags[(0, 0)] = {c % n: (lambda c=c: half * (get(0, c) - 1j * get(0, c + h))) for c in cls}
        else:
            for ji in range(self.n_in):
                ks = set(m.diags.get((0, 2 * ji), {})) | set(m.diags.get((0, 2 * ji + 1), {}))
                diags[(0, ji)] = {k: (lambda ji=ji, k=k: half * (get(2 * ji, k) - 1j * get(2 * ji + 1, k)))
                                  for k in ks}
        self.inner = LinearMap(diags, self.n_in, 1, n, name=m.name, n1=n1)
        self.n1, self.babies, self.giants = self.inner.n1, self.inner.babies, self.inner.giants

    @property
    def bank(self):
        return self.inner.bank

    @bank.setter
    def bank(self, b):
        self.inner.bank = b

    @property
    def n_pts(self):
        return self.inner.n_pts

    def rotations(self):
        r = set(self.inner.rotations())
        if self.fold:
            r.add(self.slots // 2)
        return sorted(r)

    def stats(self):
        s = self.inner.stats()
        s["conj"] = 1
        s["fold"] = int(self.fold)
        return s

    def apply(self, ops, zs):
        assert len(zs) == self.n_in, (len(zs), self.n_in, self.name)
        if self.fold:
            zs = [ops.add(zs[0], ops.mult_i(ops.rotate(zs[0], self.slots // 2)))]
        u = self.inner.apply(ops, zs)[0]
        y = ops.add(u, ops.conjugate(u))
        b = self.m.bias.get(0)
        if b is not None:
            key = None if self.name is None else f"{self.name}.0.bias"
            y = ops.add_pt(y, self.scale * np.asarray(b), key=key)
        return [y]


def split(ops, w):
    """A complex ciphertext w = (y1 + i y2) / 2 (ComplexMap with scale 1/2) as the reals [y1, y2]: w + conj w and
    -i (w - conj w), one conjugation."""
    c = ops.conjugate(w)
    return [ops.add(w, c), ops.mult_i(ops.sub(c, w))]


def join(ops, xs):
    """Real ciphertexts [x0, x1, ...] as complex ones x0 + i x1, ... (a lone last one alone)."""
    out = []
    for j in range(0, len(xs), 2):
        out.append(xs[j] if j + 1 == len(xs) else ops.add(xs[j], ops.mult_i(xs[j + 1])))
    return out
