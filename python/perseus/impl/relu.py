"""Composite-sign ReLU (calibrate/approximations/relu.py): ReLU(x) = x * p_k(... p_1(x / B)), each p_i an odd
Chebyshev series on [-h_i, h_i], the last one carrying (1 + sgn) / 2."""
from __future__ import annotations

from .poly import _cheb_split, _cheb_trim, eval_chebyshev


def relu_composite(ops, x, B, stages):
    """`stages` = [(cheb coeffs, h)] from the calibration; stage 1 reads x on [-B h_1, B h_1]."""
    s = x
    for i, (coef, h) in enumerate(stages):
        r = B * h if i == 0 else h
        s = eval_chebyshev(ops, s, coef, -r, r)
    return ops.mult(x, s)


def unit_stages(stages):
    """The stages with every affine folded away: stage i's coefficients carry 1 / h_{i+1}, so each series reads its
    input on [-1, 1] (no level for the map) and stage 1 reads x / B (the 1 / B rides the producing conv)."""
    out = []
    for i, (coef, _h) in enumerate(stages):
        nxt = stages[i + 1][1] if i + 1 < len(stages) else 1.0
        out.append([float(c) / nxt for c in coef])
    return out


def relu_unit(ops, x, coefs, gain=1.0):
    """gain * ReLU(B x) / B of x = (input / B): x * p_k(... p_1(x)), each series on [-1, 1] (`unit_stages`), the gain
    in the last one's coefficients."""
    s = x
    for i, c in enumerate(coefs):
        if i == len(coefs) - 1 and gain != 1.0:
            c = [gain * v for v in c]
        s = eval_chebyshev(ops, s, c, -1.0, 1.0)
    return ops.mult(x, s)


def odd_series(ops, z, c, w=None, pw=None):
    """w sum_k c_k T_k(z) (w = None: 1) of an odd series c (c_0 = 0) of degree d < 2^L in L levels above z: split at
    k = 2^(L-1) as r + T_k q (both odd, degree < k) down to degree 3, a z + b z^3 = a z + (b z) z^2, so every constant
    rides the shallower factor of a product (no level of its own). w (the ReLU's x, several levels shallower than z)
    enters a degree-3 piece as (a w) z + ((b w) z) z^2 (two levels, three products), or as (w z) (a + b z^2) with w z
    shared (three levels, one product) where the piece's depth allows. `pw`: z's powers (z2: z^2, k: T_k)."""
    c = _cheb_trim(c)
    pw = {} if pw is None else pw

    def z2():
        if "z2" not in pw:
            pw["z2"] = ops.square(z)
        return pw["z2"]

    def T(k):
        if k not in pw:
            h = z2() if k == 2 else ops.square(T(k // 2))
            pw[k] = ops.add(ops.add(h, h), -1.0)
        return pw[k]

    def wz():
        if "wz" not in pw:
            pw["wz"] = ops.mult(w, z)
        return pw["wz"]

    def rec(c, depth):
        c = list(c) + [0.0] * (4 - len(c)) if len(c) < 4 else list(c)
        while len(c) > 4 and c[-1] == 0.0:
            c.pop()
        d = len(c) - 1
        if d <= 3:
            a, b = c[1] - 3.0 * c[3], 4.0 * c[3]
            if w is not None and depth >= 3 and (a != 0.0 or b != 0.0):
                if b == 0.0:
                    return ops.mult(wz(), a)
                u = ops.mult(z2(), b)
                return ops.mult(wz(), ops.add(u, a) if a != 0.0 else u)
            out = None
            if a != 0.0:
                out = ops.mult(z, a) if w is None else ops.mult(ops.mult(w, a), z)
            if b != 0.0:
                t = ops.mult(z, b) if w is None else ops.mult(ops.mult(w, b), z)
                t = ops.mult(t, z2())
                out = t if out is None else ops.add(out, t)
            return out
        k = 1 << (d.bit_length() - 1)
        q, r = _cheb_split(c, k)
        lo, hi = rec(r, depth), rec(q, depth - 1)
        if hi is None:
            return lo
        hi = ops.mult(T(k), hi)
        return hi if lo is None else ops.add(lo, hi)

    assert all(c[i] == 0.0 for i in range(0, len(c), 2)), "odd_series: an even coefficient"
    return rec(c, max(len(c) - 1, 1).bit_length())


def cheb_series(ops, z, c, pw=None):
    """sum_k c_k T_k(z) of any series c of degree d < 2^L in L levels above z (z on [-1, 1]): split at k = 2^(L-1) as
    r + T_k q down to degree 3, a piece A + B z + (C + D z) z^2 (each constant on z: one product, two levels), so no
    constant takes a level of its own. `pw`: z's powers (z2: z^2, k: T_k), shared between calls."""
    c = _cheb_trim(c)
    pw = {} if pw is None else pw

    def z2():
        if "z2" not in pw:
            pw["z2"] = ops.square(z)
        return pw["z2"]

    def T(k):
        if k not in pw:
            h = z2() if k == 2 else ops.square(T(k // 2))
            pw[k] = ops.add(ops.add(h, h), -1.0)
        return pw[k]

    def piece(c):
        c = list(c) + [0.0] * (4 - len(c))
        A, B, C2, D = c[0] - c[2], c[1] - 3.0 * c[3], 2.0 * c[2], 4.0 * c[3]
        out = None
        if D != 0.0:
            t = ops.mult(z, D)
            out = ops.mult(ops.add(t, C2) if C2 != 0.0 else t, z2())
        elif C2 != 0.0:
            out = ops.mult(z2(), C2)
        if B != 0.0:
            t = ops.mult(z, B)
            out = t if out is None else ops.add(out, t)
        if out is None:
            return A
        return ops.add(out, A) if A != 0.0 else out

    def rec(c):
        c = list(c)
        while len(c) > 1 and c[-1] == 0.0:
            c.pop()
        d = len(c) - 1
        if d <= 3:
            return piece(c)
        k = 1 << (d.bit_length() - 1)
        q, r = _cheb_split(c, k)
        hi, lo = rec(q), rec(r)
        hi = ops.mult(T(k), hi) if isinstance(hi, float) else ops.mult(hi, T(k))
        if isinstance(lo, float):
            return ops.add(hi, lo) if lo != 0.0 else hi
        return ops.add(hi, lo)

    out = rec(c)
    assert not isinstance(out, float), "cheb_series: a constant"
    return out


def cheb_series_t3(ops, z, c, pw=None):
    """sum_k c_k T_k(z) as `cheb_series` (split at k = 2^j as r + T_k q down to degree 3), each cubic piece
    c0 + c1 z + c2 T_2 + c3 T_3 of scalar products and adds only on one shared T_3 = 2 z T_2 - z (one product): a
    piece costs no product, and its level is T_3's plus one. Degree 23 in z (z at level 1) fits 5 levels above z:
    pieces at 4, the degree-7 halves at 5, the T_8 and T_16 products at 6. `pw`: z's powers, shared between calls."""
    c = _cheb_trim(c)
    pw = {} if pw is None else pw

    def T(k):
        if k not in pw:
            if k == 1:
                return z
            if k == 3:
                h = ops.mult(z, T(2))
                pw[3] = ops.sub(ops.add(h, h), z)
            else:
                h = ops.square(T(k // 2))
                pw[k] = ops.add(ops.add(h, h), -1.0)
        return pw[k]

    def piece(c):
        out = None
        for j, cj in enumerate(c[1:4], 1):
            if cj != 0.0:
                t = ops.mult(T(j), float(cj))
                out = t if out is None else ops.add(out, t)
        c0 = float(c[0]) if len(c) else 0.0
        if out is None:
            return c0
        return ops.add(out, c0) if c0 != 0.0 else out

    def rec(c):
        c = list(c)
        while len(c) > 1 and c[-1] == 0.0:
            c.pop()
        d = len(c) - 1
        if d <= 3:
            return piece(c)
        k = 1 << (d.bit_length() - 1)
        q, r = _cheb_split(c, k)
        hi, lo = rec(q), rec(r)
        hi = ops.mult(T(k), hi) if isinstance(hi, float) else ops.mult(hi, T(k))
        if isinstance(lo, float):
            return ops.add(hi, lo) if lo != 0.0 else hi
        return ops.add(hi, lo)

    out = rec(c)
    assert not isinstance(out, float), "cheb_series_t3: a constant"
    return out


def relu_direct(ops, x, c, gain=1.0, t3=False):
    """gain * r(x) of one Chebyshev series r ~ ReLU on [-1, 1] (examples/resnet18/lowdepth.py) by `cheb_series`:
    degree 31 in 5 levels, 15 in 4. A series whose odd part is linear (a x + E(x), E even: T_2k(x) = T_k(T_2(x)))
    evaluates E as a series in v = T_2(x) (one square, then half the degree): the same levels, about half the
    products. `t3`: the even part by `cheb_series_t3` (degree 46: 11 products in 6 levels against 16)."""
    c = [gain * float(v) for v in c]
    if len(c) > 3 and all(v == 0.0 for v in c[3::2]):
        z2 = ops.square(x)
        v = ops.add(ops.add(z2, z2), -1.0)
        e = (cheb_series_t3 if t3 else cheb_series)(ops, v, c[0::2])
        return ops.add(e, ops.mult(x, c[1])) if c[1] != 0.0 else e
    return cheb_series(ops, x, c)


class _MaskedConsts:
    """`ops` whose scalar products and scalar adds take the scalar times `mask` (a slot vector): a series evaluated
    with it comes out times the mask, at no level of its own (its powers must be made by the plain ops)."""

    def __init__(self, ops, mask, key):
        self._o, self._m, self._k = ops, mask, key

    def __getattr__(self, n):
        return getattr(self._o, n)

    def mult(self, a, b):
        if isinstance(b, (int, float)):
            return self._o.mult_pt(a, float(b) * self._m, key=f"{self._k}.m{float(b)!r}")
        return self._o.mult(a, b)

    def add(self, a, b):
        if isinstance(b, (int, float)):
            return self._o.add_pt(a, float(b) * self._m, key=f"{self._k}.a{float(b)!r}")
        return self._o.add(a, b)


def relu_direct_masked(ops, x, c, mask, key, gain=1.0):
    """`relu_direct` of a series with a linear odd part times the slot vector `mask`, at the same levels: the masks ride
    the series' last constants (`key`: their plaintexts' name)."""
    c = [gain * float(v) for v in c]
    assert len(c) > 3 and all(v == 0.0 for v in c[3::2]), "a series with a linear odd part"
    m = _MaskedConsts(ops, mask, key)
    z2 = ops.square(x)
    v = ops.add(ops.add(z2, z2), -1.0)
    even = c[0::2]
    pw, k = {"z2": ops.square(v)}, 2
    while k < len(even):
        h = pw["z2"] if k == 2 else ops.square(pw[k // 2])
        pw[k] = ops.add(ops.add(h, h), -1.0)
        k *= 2
    e = cheb_series(m, v, even, pw)
    return ops.add(e, m.mult(x, c[1])) if c[1] != 0.0 else e


def relu_folded(ops, x, coefs, gain=1.0):
    """`relu_unit` with every series by `odd_series` and the product by x folded into the last one: stage i of
    degree d_i costs ceil(log2(d_i + 1)) levels and the ReLU no level of its own (the last stage's (1 + s) / 2
    constant is c_0 x)."""
    s = x
    for c in coefs[:-1]:
        s = odd_series(ops, s, c)
    last = [gain * v for v in coefs[-1]]
    y = odd_series(ops, s, [0.0] + last[1:], w=x)
    return ops.add(y, ops.mult(x, last[0])) if last[0] != 0.0 else y


def relu_config(section):
    """The configs.json "relu" section -> (stages, {site: B}); a list B is per channel (a float64 array)."""
    import numpy as np
    stages = [(st["cheb"], float(st["h"])) for st in section["stages"]]
    return stages, {n: np.asarray(v["B"], dtype=np.float64) if isinstance(v["B"], list) else float(v["B"])
                    for n, v in section["sites"].items()}
