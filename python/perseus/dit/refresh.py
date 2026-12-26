"""Where refreshes may go: the hints the plan may take, sized to the products that follow them."""
from __future__ import annotations

from perseus.settings import switch_on

# the deepest nominal level a value may reach before its refresh: the StC-first dense refresh's input cap
# (PLAN_STC_FIRST_ENTRY)
GUARD = 46


def room_hint(rt, x, k):
    """A refresh site on x where fewer than k products (2 levels each) are left below GUARD."""
    return rt.ops.bootstrap_hint(x, GUARD - 2 * int(k), True)


def hint(rt, x, k):
    """A refresh site the plan may take: x with room for k products (blocked kernels' bootstrap_hint)."""
    ops = rt.ops
    return ops.bootstrap_hint(x, ops.headroom(k), True)


def joint_force():
    """PF_JOINT_FORCE=1 (Llama prefill's): the joint (complex-packed) refreshes a deliberate bootstrap, not a hint."""
    return switch_on("PF_JOINT_FORCE")


def series_units(deg):
    """Levels eval_chebyshev (CHEB_BSGS) spends on a degree-deg series from a deg-1 input, measured on the twin:
    2 per step of the baby-step giant-step ladder (degrees 121..124 take 14, not 12)."""
    for top, units in ((2, 2), (6, 4), (14, 6), (28, 8), (60, 10), (120, 12), (248, 14)):
        if deg <= top:
            return units
    raise ValueError(f"degree {deg}")


class Room:
    """Refresh sites only where a series does not fit: `need(x, coef, tail)` hints x when its level, plus the series'
    levels (+2 for a pending rescale on x, + `tail` for products after the series) would pass GUARD. On the twin the
    levels are the ciphertexts'; on the mirror (level 0) nothing fires."""

    def __init__(self, rt):
        self.rt = rt

    def need(self, x, coef, tail=0):
        ops = self.rt.ops
        cost = series_units(len(coef) - 1) + tail + (2 if ops.noise_deg(x) > 1 else 0)
        if ops.level(x) + cost > GUARD:
            x = ops.bootstrap_hint(x, GUARD - cost, True)
        return x

