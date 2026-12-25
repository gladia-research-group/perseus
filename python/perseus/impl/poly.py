"""Polynomial and iterative kernels on ciphertexts, written against the "ops" protocol
(ops.py) so the SAME code evaluates on the FHE session, on the numpy fake and on plain numpy.

Ports: src/primitives/polynomial.cu (eval_polynomial, eval_polynomial_ps,
eval_chebyshev_series, eval_taylor_inv_sqrt, eval_remez_31) and src/primitives/primitives.cu
(inv_sqrt_newton, inv_sqrt_newton_safe, goldschmidt_inv (both forms), rotate_and_sum_all,
pow_odd); im_cleanse is include/fideslib_wrapper.h and the 2-iteration bootstrap
``bts2`` is eval_bootstrap_iter (fideslib_wrapper.h) with precision 0.
"""
from __future__ import annotations

import math
import os

import numpy as np

from .ops import FheOps, NumpyOps  # noqa: F401  (re-exported for the older import path)

# ── ladders ──────────────────────────────────────────────────────────────────────────

# PF_CHEB_LEAF_NATIVE=1: a Chebyshev leaf (sum c_i T_i) as one native call (same op stream)
_LEAF_NATIVE = os.environ.get("PF_CHEB_LEAF_NATIVE", "0") not in ("", "0")

def rotsum(ops, x, start: int, stop: int):
    """x += rotate(x, gap) for gap = start, 2 start, ... < stop (rotate_and_sum_all with
    start=1, stop=N: primitives.cu; the mod-t / tH ladders with other starts).
    One runtime call (Context.rotate_and_sum) when available."""
    return ops.rotate_and_sum(x, start, stop)


def rotsum_neg(ops, x, stop: int):
    """x += rotate(x, -gap) for gap = 1, 2, ... < stop (the replicate-right ladders,
    cachemir_attention.cu)."""
    return ops.rotate_and_sum(x, -1, stop)


def im_cleanse(ops, x):
    """x + conj(x) = 2 Re(x) (fideslib_wrapper.h)."""
    return ops.add(x, ops.conjugate(x))


# ── polynomials ──────────────────────────────────────────────────────────────────────

def eval_polynomial(ops, x, coeffs):
    """Horner (polynomial.cu)."""
    n = len(coeffs)
    r = ops.mult(x, coeffs[n - 1])
    r = ops.add(r, coeffs[n - 2])
    for i in range(n - 3, -1, -1):
        r = ops.mult(r, x)
        r = ops.add(r, coeffs[i])
    return r


def eval_polynomial_ps(ops, x, coeffs):
    """Power-sum tree (polynomial.cu)."""
    d = len(coeffs) - 1
    if d == 0:
        z = ops.sub(x, x)
        return ops.add(z, coeffs[0])
    floor_log2 = int(math.floor(math.log2(d)))
    powers = [x]
    for _ in range(floor_log2):
        powers.append(ops.square(powers[-1]))
    result = None
    for p in range(1, len(coeffs)):
        cur = None
        pow_idx = 0
        i = p
        while i > 0:
            if i % 2 == 1:
                cur = ops.mult(powers[pow_idx], coeffs[p]) if cur is None \
                    else ops.mult(cur, powers[pow_idx])
            i //= 2
            pow_idx += 1
        if p > 1:
            ops.inplace_add(result, cur)
        else:
            result = ops.add(cur, coeffs[0])
    return result


#: A Chebyshev coefficient at or below this fraction of the largest is treated as zero. The THOR
#: GELU polynomials are odd, but a least-squares fit leaves their even coefficients at 1e-10..1e-8
#: of the peak rather than exactly 0, so each is multiplied and added for nothing. The smallest
#: live coefficient is 1.6e-3 of the peak, so the threshold separates the two cleanly.
CHEB_COEFF_EPS = 1e-6


def eval_chebyshev(ops, x, coeffs, a: float, b: float, eps: float | None = None):
    """sum_k c_k T_k(y), y = (2x - (a+b))/(b-a) (polynomial.cu), c0 unhalved. `eps`: the coefficient trim
    relative to the largest coefficient (None = CHEB_COEFF_EPS)."""
    if getattr(ops, "cheb_bsgs", False):
        return eval_chebyshev_bsgs(ops, x, coeffs, a, b, eps)
    coeffs = [float(c) for c in coeffs]
    cmax = max((abs(c) for c in coeffs), default=0.0)
    tol = (CHEB_COEFF_EPS if eps is None else eps) * cmax
    coeffs = [0.0 if abs(c) <= tol else c for c in coeffs]
    n = len(coeffs) - 1
    while n > 0 and coeffs[n] == 0.0:
        n -= 1
    alpha = 2.0 / (b - a)
    beta = (a + b) / (b - a)
    # An identity affine is a level: `mult(x, 1.0)` rescales like any other plaintext product,
    # and the THOR p1 range is exactly [-1, 1]. Only read `y` below, never mutate it -- when
    # the affine is the identity it IS the caller's ciphertext.
    y = x if alpha == 1.0 else ops.mult(x, alpha)
    if beta != 0.0:
        y = ops.add(y, -beta)
    if n <= 0:
        z = ops.sub(y, y)
        return ops.add(z, coeffs[0] if coeffs else 0.0)
    if n == 1:
        r = ops.mult(y, coeffs[1])
        return ops.add(r, coeffs[0])
    T = [None] * (n + 1)
    T[1] = y
    for i in range(2, n + 1):
        if i % 2 == 0:
            sq = ops.square(T[i // 2])
            Ti = ops.add(sq, sq)
            T[i] = ops.add(Ti, -1.0)
        else:
            j = i // 2
            prod = ops.mult(T[j + 1], T[j])
            Ti = ops.add(prod, prod)
            T[i] = ops.sub(Ti, y)
    r = None
    for i in range(1, n + 1):
        if coeffs[i] == 0.0:
            continue
        term = ops.mult(T[i], coeffs[i])
        if r is None:
            r = term
        else:
            ops.inplace_add(r, term)
    return ops.add(r, coeffs[0])


def _cheb_trim(coeffs, eps: float | None = None):
    """The coefficient trim of eval_chebyshev: tiny coefficients dropped, trailing zeros cut."""
    coeffs = [float(c) for c in coeffs]
    cmax = max((abs(c) for c in coeffs), default=0.0)
    tol = (CHEB_COEFF_EPS if eps is None else eps) * cmax
    coeffs = [0.0 if abs(c) <= tol else c for c in coeffs]
    n = len(coeffs) - 1
    while n > 0 and coeffs[n] == 0.0:
        n -= 1
    return coeffs[: n + 1]


def _cheb_split(c, k):
    """sum_i c_i T_i = q(T) T_k + r(T) with deg q = deg c - k < k, deg r < k (T_k T_j = (T_{k+j} + T_{k-j}) / 2)."""
    d = len(c) - 1
    q = [0.0] * (d - k + 1)
    r = list(c[:k])
    q[0] = c[k]
    for j in range(1, d - k + 1):
        q[j] = 2.0 * c[k + j]
        r[k - j] -= c[k + j]
    return q, r


# IMPL_CHEB_PROG=1: on a runtime with run_program, a BSGS series as one traced program (the same API calls and var
# names as the per-op path; leaves as one evalLinearWSum)
_CHEB_PROG = os.environ.get("IMPL_CHEB_PROG", "0") not in ("", "0")
_PROGS = {}


class _Reg(int):
    """A traced register (a scalar operand stays a float)."""


class _TraceOps:
    """Records eval_chebyshev_bsgs's ops on register numbers (run_program's instruction set)."""
    trace = True

    def __init__(self, base):
        self.prog, self.n = [], 1
        self.realize_shared = getattr(base, "realize_shared", False)
        self.dead_ops = getattr(base, "dead_ops", False)
        self.cheb_bsgs = True

    def _new(self, ins):
        self.prog.append([float(v) for v in ins])
        self.n += 1
        return _Reg(self.n - 1)

    @staticmethod
    def _sc(b):
        return not isinstance(b, _Reg)

    def square(self, a): return self._new([0, a])
    def mult(self, a, b): return self._new([5, a, float(b)] if self._sc(b) else [1, a, b])
    def add(self, a, b): return self._new([4, a, float(b)] if self._sc(b) else [2, a, b])

    def sub(self, a, b):
        if self._sc(b):
            raise NotImplementedError
        return self._new([3, a, b])

    def realize(self, a):
        self.prog.append([7.0, float(a)])
        return a

    def scalar_sum(self, ts, cs):
        return self._new([6, len(ts)] + list(ts) + [float(c) for c in cs])

    def inplace_add(self, a, b):
        raise NotImplementedError


def _cheb_program(ops, x, coeffs, a, b, eps):
    """The series on run_program, or None (the per-op path)."""
    run = getattr(getattr(ops, "fhe", None), "run_program", None)
    if run is None or type(ops).__name__ != "FheOps" or getattr(ops, "cheb_align", False):
        return None
    key = (tuple(coeffs), float(a), float(b), eps, getattr(ops, "realize_shared", False), getattr(ops, "dead_ops", False))
    prog = _PROGS.get(key)
    if prog is None:
        tr = _TraceOps(ops)
        out = eval_chebyshev_bsgs(tr, _Reg(0), list(coeffs), a, b, eps)
        prog = _PROGS[key] = (tr.prog, out) if out == tr.n - 1 else None
    if prog is None:
        return None
    res = run([x], prog[0], [prog[1]])
    return res[0] if res else None


def eval_chebyshev_bsgs(ops, x, coeffs, a: float, b: float, eps: float | None = None):
    """eval_chebyshev with a baby-step giant-step schedule (Bossuat et al.): babies T_1..T_{m-1} and giants
    T_m, T_2m, ..., the series split recursively as q(T) T_k + r(T) and recombined with k - 1 products per
    level, so a degree-31 series costs 11 ciphertext products instead of 30. Same value, same depth
    (ceil(log2 n) + 1), same coefficient trim; CHEB_BSGS=1 routes every eval_chebyshev here."""
    coeffs = _cheb_trim(coeffs, eps)
    n = len(coeffs) - 1
    if n <= 3:
        return eval_chebyshev(_NoBsgs(ops), x, coeffs, a, b, eps)
    if _CHEB_PROG and not getattr(ops, "trace", False):
        r = _cheb_program(ops, x, coeffs, a, b, eps)
        if r is not None:
            return r
    alpha = 2.0 / (b - a)
    beta = (a + b) / (b - a)
    y = x if alpha == 1.0 else ops.mult(x, alpha)
    if beta != 0.0:
        y = ops.add(y, -beta)
    L = n.bit_length()                   # 2^(L-1) <= n < 2^L
    l = (L + 1) // 2                     # baby bits: m = 2^l babies, giants T_m .. T_2^(L-1)
    m = 1 << l
    T = {1: y}
    shared = getattr(ops, "realize_shared", False)   # T_2.. are read only by products (y also by a sub)
    need = _cheb_needed(coeffs, m, n) if getattr(ops, "dead_ops", False) else None
    for i in range(2, m):                # babies T_2 .. T_{m-1}
        if need is not None and i not in need:
            continue                     # IMPL_DEAD_OPS: no leaf and no other T reads it
        if i % 2 == 0:
            sq = ops.square(T[i // 2])
            T[i] = ops.add(ops.add(sq, sq), -1.0)
        else:
            j = i // 2
            prod = ops.mult(T[j + 1], T[j])
            T[i] = ops.sub(ops.add(prod, prod), y)
        if shared:
            ops.realize(T[i])
    k = m
    while k <= n:                        # giants T_m, T_2m, ... (T_{m/2} is a baby)
        if need is not None and k not in need:
            k *= 2
            continue
        sq = ops.square(T[k // 2])
        T[k] = ops.add(ops.add(sq, sq), -1.0)
        if shared:
            ops.realize(T[k])
        k *= 2

    leaves = _AlignedBabies(ops, T, m, shared) if getattr(ops, "cheb_align", False) else None
    return _cheb_rec(ops, T, y, m, coeffs, leaves)


def cheb_top_split(ops, y, coeffs, eps: float | None = None):
    """(Q, T_k, R) with sum_i c_i T_i(y) = Q T_k + R, k the largest power of two <= the degree, y on [-1, 1]: the series
    short of its last product. A factor w multiplied into it as Q (T_k w) + R w costs no level beyond the series' own."""
    coeffs = _cheb_trim(coeffs, eps)
    n = len(coeffs) - 1
    L = n.bit_length()
    m = 1 << ((L + 1) // 2)
    k = 1 << (L - 1)
    if k < m or n == k:
        raise ValueError(f"cheb_top_split: degree {n}")
    T = {1: y}
    for i in list(range(2, m)) + [m << j for j in range(L) if m << j <= k]:
        p = ops.square(T[i // 2]) if i % 2 == 0 else ops.mult(T[i // 2 + 1], T[i // 2])
        T[i] = ops.add(ops.add(p, p), -1.0) if i % 2 == 0 else ops.sub(ops.add(p, p), y)
        if getattr(ops, "realize_shared", False):
            ops.realize(T[i])
    q, r = _cheb_split(coeffs, k)
    return _cheb_rec(ops, T, y, m, q, None), T[k], _cheb_rec(ops, T, y, m, r, None)


class _AlignedBabies:
    """CHEB_ALIGN=1: the leaves' view of the babies. A leaf sums c_i T_i over babies of 3-4 different depths, and the
    runtime's add re-aligns (scalar product + rescale) the running sum at every depth step, in every leaf. Here each
    leaf's shallower babies are brought ONCE to the level and scale of the deepest baby THAT LEAF uses (so the leaf
    lands where it did before), by adding them to an exact zero living there (T_t - T_t); the aligned copies are
    cached per (baby, target), so the leaves of one series share them."""

    def __init__(self, ops, T, m, shared):
        self.ops, self.T, self.shared, self.cache, self.zeros = ops, T, shared, {}, {}
        depth = {1: 0}
        for i in range(2, m):
            depth[i] = depth[i // 2] + 1 if i % 2 == 0 else max(depth[i // 2 + 1], depth[i // 2]) + 1
        self.depth = depth

    def terms(self, idx):
        """{i: the copy of T_i the leaf with nonzero terms `idx` reads}."""
        if not idx:
            return {}
        tgt = max(idx, key=lambda i: (self.depth.get(i, 0), i))
        dt = self.depth.get(tgt, 0)
        out = {}
        for i in idx:
            if self.depth.get(i, 0) >= dt or i == tgt:
                out[i] = self.T[i]
                continue
            v = self.cache.get((i, tgt))
            if v is None:
                z = self.zeros.get(tgt)
                if z is None:
                    z = self.zeros[tgt] = self.ops.sub(self.T[tgt], self.T[tgt])
                v = self.ops.add(z, self.T[i])
                if self.shared:
                    self.ops.realize(v)
                self.cache[(i, tgt)] = v
            out[i] = v
        return out


def _cheb_needed(coeffs, m: int, n: int) -> set:
    """The T_i that eval_chebyshev_bsgs's recursion reads (leaf terms with a nonzero coefficient, the giants it splits
    on), closed under their construction (T_2i from T_i, T_2j+1 from T_j+1 and T_j, giant T_2k from T_k)."""
    used = set()

    def rec(c):
        d = len(c) - 1
        while d > 0 and c[d] == 0.0:
            d -= 1
        c = c[: d + 1]
        if d < m:
            used.update(i for i in range(1, len(c)) if c[i] != 0.0)
            return
        k = 1 << (d.bit_length() - 1)
        used.add(k)
        q, r = _cheb_split(c, k)
        rec(q)
        rec(r)

    rec(list(coeffs))
    need, todo = set(), sorted(used, reverse=True)
    while todo:
        i = todo.pop()
        if i in need or i <= 1:
            continue
        need.add(i)
        if i >= m or i % 2 == 0:         # a giant (a power of two) or an even baby: a square of T_i/2
            todo.append(i // 2)
        else:
            todo += [i // 2 + 1, i // 2]
    return need


def _cheb_leaf(ops, T, y, c):
    """sum_i c_i T_i over the baby steps (module-level: no closure, so no reference cycle pins the T_i). `T` may be
    an _AlignedBabies view (CHEB_ALIGN): it hands out the leaf's terms pre-aligned to one level."""
    if isinstance(T, _AlignedBabies):
        T = T.terms([i for i in range(1, len(c)) if c[i] != 0.0])
    r = None
    nz = [i for i in range(1, len(c)) if c[i] != 0.0]
    if (_LEAF_NATIVE and nz and isinstance(ops, (FheOps, NumpyOps))) or (nz and getattr(ops, "trace", False)):
        r = ops.scalar_sum([T[i] for i in nz], [c[i] for i in nz])
        return ops.add(r, c[0]) if c[0] != 0.0 else r
    for i in range(1, len(c)):
        if c[i] == 0.0:
            continue
        term = ops.mult(T[i], c[i])
        if r is None:
            r = term
        else:
            ops.inplace_add(r, term)
    if r is None:
        z = ops.sub(y, y)
        return ops.add(z, c[0])
    return ops.add(r, c[0]) if c[0] != 0.0 else r


def _cheb_rec(ops, T, y, m, c, leaves=None):
    """q(T) T_k + r(T) recursively down to the baby steps (k = the largest giant <= deg c); `leaves`: the babies'
    leaf view (CHEB_ALIGN), else T itself."""
    d = len(c) - 1
    while d > 0 and c[d] == 0.0:
        d -= 1
    c = c[: d + 1]
    if d < m:
        return _cheb_leaf(ops, T if leaves is None else leaves, y, c)
    k = 1 << (d.bit_length() - 1)     # largest power of two <= d (a giant since d >= m)
    q, r = _cheb_split(c, k)
    qv = _cheb_rec(ops, T, y, m, q, leaves)
    prod = ops.mult(qv, T[k])
    rv = _cheb_rec(ops, T, y, m, r, leaves)
    return ops.add(prod, rv)


def _deg(c) -> int:
    d = len(c) - 1
    while d > 0 and c[d] == 0.0:
        d -= 1
    return d


def _cheb_depths(n: int, m: int):
    """Depth (products past y) of every baby T_1..T_{m-1} and giant T_m, T_2m, .. <= n as eval_chebyshev_bsgs builds
    them."""
    dt = {1: 0}
    for i in range(2, m):
        dt[i] = dt[i // 2] + 1 if i % 2 == 0 else max(dt[i // 2 + 1], dt[i // 2]) + 1
    k = m
    while k <= n:
        dt[k] = dt[k // 2] + 1
        k *= 2
    return dt


def _cheb_dep(c, m: int, dt) -> int:
    """Depth of _cheb_rec(c): a leaf one past its deepest baby (the coefficient products), a split one past the
    deeper of its quotient and giant."""
    d = _deg(c)
    c = c[: d + 1]
    if d < m:
        return max((dt[i] + 1 for i in range(1, len(c)) if c[i] != 0.0), default=0)
    k = 1 << (d.bit_length() - 1)
    q, r = _cheb_split(c, k)
    return max(max(_cheb_dep(q, m, dt), dt[k]) + 1, _cheb_dep(r, m, dt))


def _cheb_mask_plan(c, m: int, dt, out):
    """The scales the masked recursion of `c` puts on the mask (see eval_chebyshev_masked), appended to `out`."""
    d = _deg(c)
    c = c[: d + 1]
    if d < m:
        out.append(1.0)
        return
    k = 1 << (d.bit_length() - 1)
    q, r = _cheb_split(c, k)
    if _deg(q) == 0:
        out.append(float(q[0]))
    elif dt[k] < _cheb_dep(q, m, dt):
        out.append(1.0)
    else:
        _cheb_mask_plan(q, m, dt, out)
    _cheb_mask_plan(r, m, dt, out)


def _cheb_geometry(coeffs, eps):
    c = _cheb_trim(coeffs, eps)
    n = len(c) - 1
    m = 1 << ((n.bit_length() + 1) // 2)
    return c, n, m, _cheb_depths(n, m)


def cheb_mask_scales(coeffs, eps: float | None = None):
    """The distinct scalars s eval_chebyshev_masked's `mask(ct, s)` takes, 1.0 first (a constant quotient q_0 rides
    its giant's mask: T_k (q_0 M) is one plaintext product)."""
    c, n, m, dt = _cheb_geometry(coeffs, eps)
    if n <= 3:
        return [1.0]
    out = []
    _cheb_mask_plan(c, m, dt, out)
    return [1.0] + sorted({s for s in out if s != 1.0})


class _ScaleRec:
    """ops stand-in for a dry run: eval_chebyshev_masked's mask scales come from its callbacks."""
    cheb_bsgs = dead_ops = True
    realize_shared = cheb_align = False

    def mult(self, a, b):
        return a

    add = sub = mult

    def square(self, a):
        return a

    def inplace_add(self, a, b):
        pass


def cheb_mask_scales_terms(coeffs, eps: float | None = None, leaf_terms: str = "budget"):
    """The distinct scalars s of every `mask(ct, s)` and `add_mask(ct, s)` eval_chebyshev_masked takes with an
    add_mask and `leaf_terms` (1.0 first): the term-by-term leaves bring their coefficients."""
    out = []

    def rec(ct, s):
        out.append(float(s))
        return ct
    eval_chebyshev_masked(_ScaleRec(), 0.0, coeffs, -1.0, 1.0, eps, rec, rec, leaf_terms)
    return [1.0] + sorted({s for s in out if s != 1.0})


def _cheb_leaf_masked(ops, T, y, c, mask, add_mask):
    """sum_i c_i T_i times M with the mask in every term's product (T_i (c_i M), c_0 M added): the leaf's own depth."""
    r = None
    for i in range(1, len(c)):
        if c[i] != 0.0:
            t = mask(T[i], float(c[i]))
            r = t if r is None else ops.add(r, t)
    if r is None:
        r = ops.sub(y, y)
    return add_mask(r, float(c[0])) if c[0] != 0.0 else r


def _cheb_leafdep(c, dt) -> int:
    return max((dt[i] + 1 for i in range(1, len(c)) if c[i] != 0.0), default=0)


def _cheb_rec_budget(ops, T, y, m, c, dt, mask, add_mask, budget):
    """_cheb_rec(c) times the mask within `budget` levels (the depth its unmasked sibling sets): as _cheb_rec_masked,
    but a leaf takes the mask after its sum (one plaintext product) when that fits the budget and term by term only
    when it does not."""
    d = _deg(c)
    c = c[: d + 1]
    if d < m:
        if _cheb_leafdep(c, dt) + 1 <= budget:
            return mask(_cheb_leaf(ops, T, y, c), 1.0)
        return _cheb_leaf_masked(ops, T, y, c, mask, add_mask)
    k = 1 << (d.bit_length() - 1)
    q, r = _cheb_split(c, k)
    dq = _cheb_dep(q, m, dt)
    if _deg(q) == 0:
        prod = mask(T[k], float(q[0]))
    elif max(dq, dt[k] + 1) + 1 <= budget:
        prod = ops.mult(_cheb_rec(ops, T, y, m, q, None), mask(T[k], 1.0))
    else:
        prod = ops.mult(_cheb_rec_budget(ops, T, y, m, q, dt, mask, add_mask, budget - 1), T[k])
    return ops.add(prod, _cheb_rec_budget(ops, T, y, m, r, dt, mask, add_mask, budget))


def _cheb_rec_masked(ops, T, y, m, c, leaves, dt, mask, add_mask=None):
    """_cheb_rec(c) times the mask at _cheb_rec's own depth where a level of slack allows: a split takes the mask on
    its giant when the giant is shallower than the quotient (q (T_k M)), else inside the quotient ((q M) T_k); the
    remainder recursively; a leaf after its sum (one past the leaf, where the sibling products land), or, with
    `add_mask` (ct + s M), in each of its terms' products (the leaf's own depth: no slack needed)."""
    d = _deg(c)
    c = c[: d + 1]
    if d < m:
        if add_mask is not None and leaves is None:
            return _cheb_leaf_masked(ops, T, y, c, mask, add_mask)
        return mask(_cheb_leaf(ops, T if leaves is None else leaves, y, c), 1.0)
    k = 1 << (d.bit_length() - 1)
    q, r = _cheb_split(c, k)
    if _deg(q) == 0:
        prod = mask(T[k], float(q[0]))
    elif dt[k] < _cheb_dep(q, m, dt):
        prod = ops.mult(_cheb_rec(ops, T, y, m, q, leaves), mask(T[k], 1.0))
    else:
        prod = ops.mult(_cheb_rec_masked(ops, T, y, m, q, leaves, dt, mask, add_mask), T[k])
    return ops.add(prod, _cheb_rec_masked(ops, T, y, m, r, leaves, dt, mask, add_mask))


def eval_chebyshev_masked(ops, x, coeffs, a: float, b: float, eps: float | None, mask, add_mask=None,
                          leaf_terms: str = "always"):
    """eval_chebyshev_bsgs times a plaintext mask M, at the series' own depth instead of a level more: M rides the
    giants and leaves that have a level of slack (_cheb_rec_masked); a constant quotient q_0 rides its giant's mask
    (T_k (q_0 M)). `mask(ct, s)` returns ct times s M (s from cheb_mask_scales). `add_mask(ct, s)` (ct plus s M):
    every leaf takes the mask in its terms' products instead of after its sum (any scale s: the coefficients), so a
    series whose leaves have no slack keeps its depth too; `leaf_terms="budget"` takes that term-by-term form only for
    the leaves that need it (the others: one product after the sum). Same value as mult(eval_chebyshev(...), M) up to
    rounding; needs CHEB_BSGS (degree > 3)."""
    coeffs, n, m, dt = _cheb_geometry(coeffs, eps)
    if n <= 3 or not getattr(ops, "cheb_bsgs", False):
        raise ValueError("eval_chebyshev_masked: a BSGS series of degree > 3 (CHEB_BSGS=1)")
    alpha = 2.0 / (b - a)
    beta = (a + b) / (b - a)
    y = x if alpha == 1.0 else ops.mult(x, alpha)
    if beta != 0.0:
        y = ops.add(y, -beta)
    T = {1: y}
    shared = getattr(ops, "realize_shared", False)
    need = _cheb_needed(coeffs, m, n) if getattr(ops, "dead_ops", False) else None
    for i in range(2, m):
        if need is not None and i not in need:
            continue
        if i % 2 == 0:
            sq = ops.square(T[i // 2])
            T[i] = ops.add(ops.add(sq, sq), -1.0)
        else:
            j = i // 2
            prod = ops.mult(T[j + 1], T[j])
            T[i] = ops.sub(ops.add(prod, prod), y)
        if shared:
            ops.realize(T[i])
    k = m
    while k <= n:
        if need is not None and k not in need:
            k *= 2
            continue
        sq = ops.square(T[k // 2])
        T[k] = ops.add(ops.add(sq, sq), -1.0)
        if shared:
            ops.realize(T[k])
        k *= 2
    leaves = _AlignedBabies(ops, T, m, shared) if getattr(ops, "cheb_align", False) else None
    if add_mask is not None and leaf_terms == "budget" and leaves is None:
        # every leaf masked after its sum where that fits the series' own depth, term by term where it does not
        return _cheb_rec_budget(ops, T, y, m, coeffs, dt, mask, add_mask, _cheb_dep(coeffs, m, dt))
    return _cheb_rec_masked(ops, T, y, m, coeffs, leaves, dt, mask, add_mask)


class _NoBsgs:
    """ops view with the BSGS switch off (tiny series take the direct recursion)."""
    cheb_bsgs = False

    def __init__(self, ops):
        self._ops = ops

    def __getattr__(self, name):
        return getattr(self._ops, name)


def taylor_inv_sqrt_coeffs(z0: float):
    """polynomial.cu."""
    s = math.sqrt(z0)
    return [1.0 / s, -1.0 / (2.0 * z0 * s), 3.0 / (8.0 * z0 * z0 * s),
            -5.0 / (16.0 * z0 * z0 * z0 * s)]


def eval_taylor_inv_sqrt(ops, x, coeffs, z0: float):
    """polynomial.cu."""
    return eval_polynomial(ops, ops.add(x, -z0), coeffs)


# ── iterative inverses ───────────────────────────────────────────────────────────────

def goldschmidt_inv_ndf(ops, N_init, D_init, F_init, iters: int):
    """N/D by Goldschmidt with a seeded F (primitives.cu)."""
    N = ops.mult(N_init, F_init)
    F = ops.negate(F_init)
    D_neg = ops.mult(D_init, F)
    F = ops.add(D_neg, 2.0)
    for i in range(1, iters):
        N = ops.mult(N, F)
        if i + 1 < iters:
            D_neg = ops.mult(D_neg, F)
            F = ops.add(D_neg, 2.0)
    return N


def goldschmidt_recip(ops, D, alpha: float, beta: float, iters: int, scale: float = 1.0, Dh=None, cheb=None, num=None):
    """1/D by the goldschmidt_inv_ndf recurrence with its numerator left out, the seed
    F_init = alpha - beta x calibrated for x = scale D (F_k = 2 - D_k, D_{k+1} = D_k F_k on
    scale D; the product of the F's, times scale, is 1/D). A caller dividing a wide payload by a
    narrow D then multiplies the payload once instead of at every iteration. On a complex payload
    the running D and the reciprocal share one ciphertext, P = D_neg/2 + i R/2, so one product
    (P <- P F, F = 2 + P + conj P) and one refresh serve both; R = i (conj P - P). A real payload
    carries them as two ciphertexts. `Dh` = (b/2) D supplied by the caller (a second mask on D's reduction,
    SM_FOLD) takes the seed's ciphertext x constant products off the chain: one level less per call.
    `cheb` = (kappas, mu) (SM_CHEB_GS, impl smcheb): the Chebyshev-scaled steps, F = 2 kappa_j + P + conj P, on a
    seed already scaled by kappa_0 (alpha, beta); the reciprocal's seed is scaled by mu = 1/lambda_K, which on a
    complex payload rides the seed product itself: P = G (D - i mu) = -i (G (i D + mu)) (no extra level or product).
    `num` (SM_CHEB_GS on a complex payload only): a real numerator N the reciprocal multiplies, folded into the seed
    product, P = -i (G (i D + mu N)): the recursion's imaginary part carries N R, so the result is N / D with no final
    product (one level and one product less) and the running state is the one ciphertext P throughout (a refresh
    anywhere inside the recursion refreshes all of it). A callable `num(ct, mu)` adds mu times a plaintext numerator to ct
    instead (a mask: the result is mask / D, one product with a value made beside the recursion finishes the division)."""
    a, b = alpha * scale, beta * scale * scale        # scale F_init(scale D) = a - b D
    if cheb is not None:
        kap, mu = cheb
        if ops.complex_payload:
            G = ops.add(ops.mult(D, 0.5 * b), -0.5 * a) if Dh is None else ops.add(Dh, -0.5 * a)
            if callable(num):
                X = num(ops.mult_i(D), mu)
            else:
                m = mu if num is None else (num if mu == 1.0 else ops.mult(num, mu))
                X = ops.add(ops.mult_i(D), m)
            P = ops.negate(ops.mult_i(ops.mult(G, X)))   # -kappa_0 D F / 2 + i mu kappa_0 F / 2 (x N)
            for j in range(iters - 1):
                P = ops.mult(P, ops.add(ops.add(P, ops.conjugate(P)), 2.0 * kap[j]))
            return ops.mult_i(ops.sub(ops.conjugate(P), P))
        if num is not None:
            raise ValueError("goldschmidt_recip: a folded numerator needs a complex payload")
        bD = ops.mult(D, b) if Dh is None else ops.add(Dh, Dh)
        R = ops.add(ops.mult(bD, -mu), mu * a)                                  # mu kappa_0 F
        D_neg = ops.mult(D, ops.add(bD, -a))                                   # -kappa_0 D F
        for j in range(iters - 1):
            F = ops.add(D_neg, 2.0 * kap[j])
            R = ops.mult(R, F)
            if j + 2 < iters:
                D_neg = ops.mult(D_neg, F)
        return R
    if num is not None:
        raise ValueError("goldschmidt_recip: a folded numerator needs SM_CHEB_GS")
    if ops.complex_payload:
        if Dh is None:
            G = ops.add(ops.mult(D, 0.5 * b), -0.5 * a)                   # -scale F_init / 2
            P = ops.add(ops.mult(D, G), ops.mult_i(ops.add(ops.mult(D, -0.5 * b), 0.5 * a)))
        else:
            G = ops.add(Dh, -0.5 * a)
            P = ops.add(ops.mult(D, G), ops.mult_i(ops.add(ops.negate(Dh), 0.5 * a)))
        for _ in range(1, iters):
            P = ops.mult(P, ops.add(ops.add(P, ops.conjugate(P)), 2.0))
        return ops.mult_i(ops.sub(ops.conjugate(P), P))
    bD = ops.mult(D, b) if Dh is None else ops.add(Dh, Dh)
    R = ops.add(ops.negate(bD), a) if Dh is not None else ops.add(ops.mult(D, -b), a)   # scale F_init
    D_neg = ops.mult(D, ops.add(bD, -a))                                  # -scale D F_init
    for i in range(1, iters):
        F = ops.add(D_neg, 2.0)
        R = ops.mult(R, F)
        if i + 1 < iters:
            D_neg = ops.mult(D_neg, F)
    return R


def goldschmidt_inv_x0(ops, a, x0_init, iters: int):
    """1/a from an initial guess (primitives.cu)."""
    x0 = x0_init
    E = ops.mult(a, x0)
    E = ops.negate(E)
    E = ops.add(E, 1.0)
    for i in range(iters):
        e_add = ops.add(E, 1.0)
        x0 = ops.mult(x0, e_add)
        if i + 1 < iters:
            E = ops.square(E)
    return x0


def eval_remez_31(ops, x, Ncoeffs, Dcoeffs, alpha: float, beta: float, gs_iters: int):
    """polynomial.cu: rational (3,1) init + Goldschmidt."""
    D = ops.mult(x, float(Dcoeffs[1]))
    D = ops.add(D, float(Dcoeffs[0]))
    F_init = ops.mult(D, -beta)
    F_init = ops.add(F_init, alpha)
    pos3 = abs(float(Ncoeffs[3]))
    sign3 = 1.0 if Ncoeffs[3] >= 0 else -1.0
    N = ops.mult(x, sign3 * pos3 ** (1.0 / 3.0))
    N = ops.add(N, float(Ncoeffs[2]) * pos3 ** (-2.0 / 3.0))
    x2 = ops.mult(x, pos3 ** (1.0 / 3.0))
    N = ops.mult(N, x2)
    N = ops.add(N, float(Ncoeffs[1]) * pos3 ** (-1.0 / 3.0))
    N = ops.mult(N, x2)
    N = ops.add(N, float(Ncoeffs[0]))
    return goldschmidt_inv_ndf(ops, N, D, F_init, int(gs_iters))


def inv_sqrt_newton(ops, x, ans_init, iters: int, x_scale: float = 1.0):
    """primitives.cu (product order (c*a)*ct)."""
    c = ops.mult(x, -0.5 * x_scale)
    ct = ans_init
    for _ in range(iters):
        a = ops.square(ct)
        b = ops.mult(c, a)
        b = ops.mult(b, ct)
        a = ops.mult(ct, 1.5)
        ct = ops.add(a, b)
    return ct


def inv_sqrt_newton_d2(ops, x, y, iters: int, x_scale: float = 1.0):
    """inv_sqrt_newton with the product order (c*y)*y^2: two levels per iteration, not three."""
    if iters <= 0 and getattr(ops, "dead_ops", False):
        return y                         # IMPL_DEAD_OPS: no iteration reads c
    c = ops.mult(x, -0.5 * x_scale)
    for _ in range(iters):
        a = ops.square(y)
        b = ops.mult(ops.mult(c, y), a)
        y = ops.add(ops.mult(y, 1.5), b)
    return y


def inv_sqrt_newton_safe(ops, x, y0, iters: int):
    """primitives.cu (inv_sqrt_newton_safe): the from-below Newton iteration for 1/sqrt(x).
    `y0=None` means the seed 1, and then the first iteration is closed-form: with y = 1 the
    cubic term is -0.5 x itself, so y1 = 1.5 - 0.5 x costs no ciphertext product and no
    level (the C++ spends a constant-one ciphertext and three products on it)."""
    xh = ops.mult(x, -0.5)
    if y0 is None:
        if iters <= 0:
            raise ValueError("inv_sqrt_newton_safe: iters must be >= 1 with the unit seed")
        y = ops.add(xh, 1.5)
        iters -= 1
    else:
        y = y0
    for _ in range(iters):
        b = ops.mult(ops.mult(ops.mult(xh, y), y), y)
        y = ops.add(ops.mult(y, 1.5), b)
    return y


def inv_sqrt_newton_scaled(ops, x, steps, scale: float = 1.0):
    """scale / sqrt(x) for x in (0, 1] by from-below Newton steps y <- y (a - b x y^2) from the seed 1, one (a, b)
    per step (`scaled_newton_steps`); the first step is closed form (a - b x, one level), the others take two (the
    d2 product order), and `scale` rides the last step's constants."""
    last = len(steps) - 1
    a, b = steps[0]
    k = scale if last == 0 else 1.0
    y = ops.add(ops.mult(x, -b * k), a * k)
    for i in range(1, last + 1):
        a, b = steps[i]
        k = scale if i == last else 1.0
        c = ops.mult(x, -b * k)
        y = ops.add(ops.mult(y, a * k), ops.mult(ops.mult(c, y), ops.square(y)))
    return y


def inv_sqrt_newton_folded(ops, w, steps, scale: float = 1.0, carry: float = 1.0):
    """inv_sqrt_newton_scaled from w = -b1 x instead of x (b1 = steps[0][1], applied before x's refresh): the
    closed-form first step is w + a1, no product and no level; the second step's cubic term reads w itself (its
    constant b2 / b1 carried into the next step's constants: y2 = (b2 / b1) (a2 b1 / b2 y1 + w y1^3)), so its
    critical path is (w y1) y1^2 from the landing, two levels below inv_sqrt_newton_scaled's; every later step's -b x
    is w b / b1, shallow beside y. `carry`: the steps between the second and the last hold y / carry (their constants
    take it, no product), so where x is small and y = 1 / sqrt(x) large, w b / b1 is not a tiny operand carried from
    the landing to a deep level (whose adjusted copy's rounding would dwarf it) and y stays near 1."""
    last = len(steps) - 1
    a1, b1 = steps[0]
    if last == 0:
        return ops.add(ops.mult(w, scale), a1 * scale)
    y = ops.add(w, a1)
    kappa = 1.0
    for i in range(1, last + 1):
        a, b = steps[i]
        k = scale if i == last else 1.0
        if i == 1 and last > 1:
            kappa = b / b1
            y = ops.add(ops.mult(y, a / kappa), ops.mult(ops.mult(w, y), ops.square(y)))
            continue
        # y holds y_true / kappa and leaves as y_true k / out
        out = carry if i < last else 1.0
        c = ops.mult(w, b * k * kappa ** 3 / b1 / out)
        y = ops.add(ops.mult(y, a * k * kappa / out), ops.mult(ops.mult(c, y), ops.square(y)))
        kappa = out
    return y


def _newton_image(tl: float, a: float, b: float):
    """[min, max] of q(t) = t (a - b t)^2 (t = x y^2 after the step) over t in [tl, 1]."""
    ts = [tl, 1.0] + ([a / (3.0 * b)] if tl < a / (3.0 * b) < 1.0 else [])
    qs = [t * (a - b * t) ** 2 for t in ts]
    return min(qs), max(qs)


def scaled_newton_steps(ratio: float, tol: float, zero: float = 3.0):
    """The (a, b) of inv_sqrt_newton_scaled for x in [1 / ratio, 1], to a relative error <= tol from below.
    The first step's zero a / b sits at `zero` times the band top (the result stays positive up to it: a value past
    the band is under-normalised, never sign-flipped); every later step is the Chebyshev-scaled pair that maps the
    band [tl, 1] of t = x y^2 onto the widest image under 1 (q peaks at 1 inside it and q(tl) = q(1)), or plain
    Newton once that is wider. Each step covers ~6.7x more band ratio (plain Newton: 2.25x)."""
    lo, hi = 1.0, 3.0
    for _ in range(100):                      # the largest first step with q <= 1 on [0, 1] and its zero at `zero`
        a = 0.5 * (lo + hi)
        lo, hi = (a, hi) if _newton_image(0.0, a, a / zero)[1] <= 1.0 else (lo, a)
    steps = [(lo, lo / zero)]
    tl = _newton_image(1.0 / ratio, *steps[0])[0]
    while 1.0 - math.sqrt(tl) > tol:
        lo, hi = 1.5, math.sqrt(6.75)          # b = 4 a^3 / 27 puts the peak q(a / 3b) at 1
        for _ in range(100):
            a = 0.5 * (lo + hi)
            lo, hi = (lo, a) if math.sqrt(tl) * (a - 4.0 * a ** 3 / 27.0 * tl) > a - 4.0 * a ** 3 / 27.0 else (a, hi)
        cands = [(a, 4.0 * a ** 3 / 27.0), (1.5, 0.5)]
        a, b = max(cands, key=lambda s: _newton_image(tl, *s)[0] if _newton_image(tl, *s)[1] <= 1.0 + 1e-12 else -1.0)
        steps.append((a, b))
        tl = _newton_image(tl, a, b)[0]
    return steps


def pow_odd(ops, y, p: int):
    """primitives.cu."""
    sq = ops.square
    mu = ops.mult
    if p == 3:
        return mu(sq(y), y)
    if p == 5:
        return mu(sq(sq(y)), y)
    if p == 7:
        s1 = sq(y)
        return mu(mu(sq(s1), s1), y)
    if p == 9:
        return mu(sq(sq(sq(y))), y)
    if p == 11:
        s1 = sq(y); s3 = sq(sq(s1))
        return mu(mu(s3, s1), y)
    if p == 13:
        s2 = sq(sq(y))
        return mu(mu(sq(s2), s2), y)
    if p == 15:
        y5 = mu(sq(sq(y)), y)
        return mu(sq(y5), y5)
    if p == 19:
        y2 = sq(y); y16 = sq(sq(sq(y2)))
        return mu(mu(y16, y2), y)
    raise ValueError(f"pow_odd: unsupported p={p}")


# ── bootstrapping helpers ────────────────────────────────────────────────────────────

def bts2(ops, ct, precision=None):
    """Two-iteration bootstrap (eval_bootstrap_iter, fideslib_wrapper.h). With a
    runtime whose `bootstrap` takes an iteration count it is ONE recorded op (plannable, the
    C++ CutMax form); otherwise it is emulated from the leaf ops: y = bts(ct);
    e = (ct - y) * 2^p; bts(e); y + e * 2^-p, p = bts_precision (the scalar product costs a
    level, skipped when the residual would reach the reactive ceiling). Returns a NEW ct."""
    if ops.native_bts_iters:
        y = ops.copy(ct)
        ops.fhe.bootstrap(y, 2)
        ops.n_bootstraps += 2
        return y
    if precision is None:
        precision = getattr(ops, "bts_precision", 0)
    y = ops.copy(ct)
    ops.bootstrap(y)
    e = ops.sub(ct, y)
    if precision and ops.lvl(e) + ops.unit < ops.level_limit():
        e = ops.mult(e, 2.0 ** precision)
        ops.bootstrap(e)
        e = ops.mult(e, 2.0 ** -precision)
    else:
        ops.bootstrap(e)
    return ops.add(y, e)


def hint(ops, ct, thr: int, acct: bool = False, iters: int = 1):
    """bootstrap_hint: refresh when the (pending-aware) level exceeds `thr`. iters=2 fires the
    two-iteration bootstrap instead of the runtime's one (CutMax's BtsItersScope)."""
    if iters <= 1:
        return ops.bootstrap_hint(ct, thr, acct)
    if iters == 2:
        if ops.native_bts_iters:
            before = ops.level(ct)
            ops.fhe.bootstrap_hint(ct, int(thr), bool(acct), 2)
            if ops.level(ct) < before:
                ops.n_bootstraps += 2
            return ct
        eff = ops.lvl(ct) if acct else ops.level(ct)
        if eff > thr:
            return bts2(ops, ct)
        return ct
    return ops.bootstrap_hint(ct, thr, acct)


# ── lane-wise algebra on a complex payload ───────────────────────────────────────────
#
# A ciphertext z = a + i b carries two real payloads. Additions, rotations, plaintext
# products and bootstraps act on both lanes at once; a product mixes them (z^2 = a^2 - b^2
# + 2ab i). The cross terms cancel against the conjugate:
#
#     z conj(z)   = a^2 + b^2
#     Re(z^2)     = a^2 - b^2                (z^2 + conj(z^2)) / 2
#     a^2 + i b^2 = (1+i)/2 (z conj z) + (1-i)/4 (z^2 + conj(z^2))
#
# and likewise for a product of two packed pairs. (1 +/- i) are Gaussian integers, so with
# the level-free multiply by i they cost no rescale; the 1/4 is one scalar level unless the
# caller folds it into what it multiplies next (`unscaled=True`). Per lane-wise product: two
# ciphertext products plus conjugations, against two products for two separate ciphertexts.
#
# Measured (converging Goldschmidt on two payloads, n32 chain): with the scaled form the
# packed pair spends 2 levels per lane product against 1, so it refreshes 1.5x MORE often
# than two separate chains (9 vs 6 bootstraps) and runs 1.75x slower; the shared refresh
# only pays when the 1/4 is folded away, i.e. when a polynomial's own scalars can absorb
# powers of two (a scaled Chebyshev recurrence). Nothing in decode packs two payloads through
# a polynomial, so the model does not use this; it is here as the tool for that experiment.


def _lane_guard(ops, z):
    """A packed operand two products from the ceiling (pending rescale included) is
    refreshed deliberately: ONE bootstrap for both lanes. A product whose realized inputs
    reach the ceiling would be refreshed reactively at the edge of the bootstrap envelope,
    where the refresh comes back wrong (measured: a 44-level operand with a pending rescale
    times another lands at 48)."""
    if hasattr(ops, "level_limit") and ops.lvl(z) > ops.level_limit() - 2 * ops.unit:
        z = ops.copy(z)                  # never refresh in place: the caller may still hold z
        ops.bootstrap_hint(z, ops.level_limit() - 2 * ops.unit, True)
        # Measured on the GPU runtime: a conjugate or monomial multiply issued right after a
        # refresh of a complex-payload ciphertext can read it before the refresh has landed
        # (the chain is exact with a device fence here and wrong without one). Fence.
        ops.device_sync()
    return z


def lane_square(ops, z, unscaled=False):
    """a^2 + i b^2 for z = a + i b (twice that with `unscaled`)."""
    z = _lane_guard(ops, z)
    zc = ops.conjugate(z)
    u = ops.mult(z, zc)                       # a^2 + b^2
    w = ops.square(z)                         # a^2 - b^2 + 2ab i
    r = ops.add(w, ops.conjugate(w))          # 2 (a^2 - b^2)
    # 2 (a^2 + i b^2) = (1+i) u + (1-i) r / 2  -> with r2 = r/2 folded: (1+i) u + (1-i) (a^2-b^2)
    # keep it integer: 4 (a^2 + i b^2) = 2 (1+i) u + (1-i) r
    t = ops.add(ops.add(u, ops.mult_i(u)), ops.add(u, ops.mult_i(u)))   # 2 (1+i) u
    t = ops.add(t, ops.sub(r, ops.mult_i(r)))                          # + (1-i) r
    return t if unscaled else ops.mult(t, 0.25)


def lane_mult(ops, z1, z2, unscaled=False):
    """a1 a2 + i b1 b2 for z1 = a1 + i b1, z2 = a2 + i b2 (four times that with `unscaled`)."""
    z1, z2 = _lane_guard(ops, z1), _lane_guard(ops, z2)
    p = ops.mult(z1, z2)                      # a1a2 - b1b2 + i (a1b2 + a2b1)
    q = ops.mult(z1, ops.conjugate(z2))       # a1a2 + b1b2 + i (a2b1 - a1b2)
    rp = ops.add(p, ops.conjugate(p))         # 2 (a1a2 - b1b2)
    rq = ops.add(q, ops.conjugate(q))         # 2 (a1a2 + b1b2)
    # 4 (a1a2 + i b1b2) = (1+i) rq + (1-i) rp
    t = ops.add(ops.add(rq, ops.mult_i(rq)), ops.sub(rp, ops.mult_i(rp)))
    return t if unscaled else ops.mult(t, 0.25)


class LanePackedOps:
    """The ops protocol on a packed pair: ciphertext products become lane-wise (lane_mult /
    lane_square), a scalar add lands on both lanes, everything else passes through, so any
    kernel written on the protocol
    (eval_chebyshev, the Goldschmidt and Newton iterations, pow_odd) evaluates on both
    payloads of one ciphertext at once."""

    def __init__(self, ops):
        self._ops = ops

    def __getattr__(self, name):
        return getattr(self._ops, name)

    def _add_both(self, a, s):
        """a + s on both lanes without touching a's level: the real scalar add is free, and
        the imaginary one is i times (s ones) with s ones = (a + s) - a at a's own level and
        degree (a plaintext add would realize a pending rescale and cost the level)."""
        o = self._ops
        a_s = o.add(a, s)
        return o.add(a_s, o.mult_i(o.sub(a_s, a)))

    def add(self, a, b):
        if isinstance(b, (int, float, np.floating)):
            return self._add_both(a, float(b))
        return self._ops.add(a, b)

    def sub(self, a, b):
        if isinstance(b, (int, float, np.floating)):
            return self._add_both(a, -float(b))
        return self._ops.sub(a, b)

    def mult(self, a, b):
        if isinstance(b, (int, float, np.floating)):
            return self._ops.mult(a, b)
        return lane_mult(self._ops, a, b)

    def square(self, a):
        return lane_square(self._ops, a)

    def inplace_add(self, a, b):
        return self._ops.inplace_add(a, b)
