"""Two real halves carried through one operator in lockstep, refreshed together."""
from __future__ import annotations

from perseus.settings import switch

from .chunks import split


class Pair:
    """The two real halves (chunks 2c, 2c + 1) of a value under LockstepOps."""
    __slots__ = ("a", "b")

    def __init__(self, a, b):
        self.a, self.b = a, b


class LockstepOps:
    """Ops on Pairs, each op on both halves; an operand near the ceiling is joined, bootstrapped once and split back."""

    total = 0                             # joint refreshes since import

    def __init__(self, ops):
        self._o = ops
        self.refreshes = 0

    def __getattr__(self, name):
        return getattr(self._o, name)

    def _two(self, f, x, y=None):
        if y is None:
            return Pair(f(x.a), f(x.b))
        if isinstance(y, Pair):
            return Pair(f(x.a, y.a), f(x.b, y.b))
        return Pair(f(x.a, y), f(x.b, y))

    def _ceiling(self):
        """Two units under the refresh envelope (PF_LOCKSTEP_TOP, BTS_MAX_INPUT_LEVEL, or the session limit)."""
        o = self._o
        top = int(switch("PF_LOCKSTEP_TOP") or switch("BTS_MAX_INPUT_LEVEL") or o.level_limit())
        return top - 2 * o.unit

    def _guard(self, x):
        o = self._o
        if isinstance(x, Pair) and max(o.lvl(x.a), o.lvl(x.b)) > self._ceiling():
            X = o.add(x.a, o.mult_i(x.b))
            if getattr(o, "folds", False):
                o.fold_bootstrap(X, self._o.inf.slots, 2)     # the split's 1/2 inside the refresh
                half = None
            else:
                o.bootstrap(X)
                half = 0.5
            o.device_sync()               # a conjugate right after a complex refresh must see it landed (poly.py)
            A, B = split(o, X)
            x = Pair(A, B) if half is None else Pair(o.mult(A, half), o.mult(B, half))
            self.refreshes += 1
            LockstepOps.total += 1
        return x

    def add(self, x, y): return self._two(self._o.add, x, y)
    def sub(self, x, y): return self._two(self._o.sub, x, y)
    def negate(self, x): return self._two(self._o.negate, x)
    def conjugate(self, x): return self._two(self._o.conjugate, x)
    def copy(self, x): return self._two(self._o.copy, x)

    def mult(self, x, y):
        x = self._guard(x)
        y = self._guard(y) if isinstance(y, Pair) else y
        return self._two(self._o.mult, x, y)

    def square(self, x):
        return self._two(self._o.square, self._guard(x))

    def inplace_add(self, x, y):
        if isinstance(y, Pair):
            self._o.inplace_add(x.a, y.a); self._o.inplace_add(x.b, y.b)
        else:
            self._o.inplace_add(x.a, y); self._o.inplace_add(x.b, y)

    def mult_pt(self, x, v, key=None, kind="weight", tagged=True):
        x = self._guard(x)
        return Pair(self._o.mult_pt(x.a, v, key=key, kind=kind, tagged=tagged),
                    self._o.mult_pt(x.b, v, key=key, kind=kind, tagged=tagged))

    def add_pt(self, x, v, key=None, kind="weight", tagged=True):
        return Pair(self._o.add_pt(x.a, v, key=key, kind=kind, tagged=tagged),
                    self._o.add_pt(x.b, v, key=key, kind=kind, tagged=tagged))

    def lvl(self, x): return max(self._o.lvl(x.a), self._o.lvl(x.b)) if isinstance(x, Pair) else self._o.lvl(x)
    def level(self, x): return max(self._o.level(x.a), self._o.level(x.b)) if isinstance(x, Pair) else self._o.level(x)

    def bootstrap_hint(self, x, thr, acct=False):
        return x                          # the refreshes are _guard's

    def tag_reduce(self, x, stride):
        return self._two(lambda c: self._o.tag_reduce(c, stride), x)

    def realize(self, x):
        return self._two(self._o.realize, x)


def lockstep_rt(rt):
    """rt with LockstepOps (shared mask caches)."""
    import copy
    r = copy.copy(rt)
    r.ops = LockstepOps(rt.ops)
    return r
