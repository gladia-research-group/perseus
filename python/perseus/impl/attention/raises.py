"""Refreshes that raise below the top of the chain: the softmax numerator's (SM_NUM_RAISE) and the K/V push's
(KV_PUSH_RAISE)."""
from __future__ import annotations

import os
import re


def _num_refresh(ops, x, n: int):
    """A numerator refresh of gs_num_refresh, the block's `n`-th: the scores are real (im_cleanse right before),
    so it takes the real route (one EvalMod chain)."""
    d = _num_raise(ops, n)
    if not d:
        return ops.bootstrap_real(x)
    fhe = ops.fhe
    old, fhe.raise_drop = getattr(fhe, "raise_drop", 0), d
    try:
        return ops.bootstrap_real(x)
    finally:
        fhe.raise_drop = old


# SM_NUM_RAISE="6:0:4,31:1:5": those numerator refreshes (block:which of the block's:d) raise d composite levels below the
# top, as KV_PUSH_RAISE does for the K/V push: they land 2 d levels deeper, where the rounds after them have the slack
# (PLAN_RAISE_DELIB's probe, scripts/utils/delib_drops.py)
def _num_raise(ops, n: int) -> int:
    spec = os.environ.get("SM_NUM_RAISE", "")
    if not spec:
        return 0
    b = _block_of(ops.fhe)
    for e in filter(None, spec.split(",")):
        eb, en, ed = (int(v) for v in e.split(":"))
        if (eb, en) == (b, n):
            return ed
    return 0


def _block_of(fhe) -> int:
    """The block of the step under way (the scope `blk<b>`), -1 outside one."""
    for st in getattr(fhe, "steps", None) or ():
        m = re.fullmatch(r"blk(\d+)", str(st))
        if m:
            return int(m.group(1))
    return -1


# KV_PUSH_RAISE="4:1,5:1": the K/V push refresh of those blocks raises d composite levels below the top (the dense
# route's raise variant; FIDESLIB_BTS_RAISE_DROPS must list d): it lands 2 d levels deeper, where the attention has the
# slack (the planner's deliberate-drop probe, PLAN_RAISE_DELIB). The capture lands it there too (CapFhe.raise_drop)
# (read at the call: the served handler exports the plan's runtime line after importing this module)
def _kv_raise(rt) -> int:
    spec = os.environ.get("KV_PUSH_RAISE", "")
    if not spec:
        return 0
    table = {int(b): int(d) for b, d in (e.split(":") for e in spec.split(",") if e)}
    return table.get(_block_of(rt.ops.fhe), 0)
