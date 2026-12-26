"""What a planned run reads of its plan directories: rotation scope, position windows, the V states' levels."""
from __future__ import annotations

import functools
import json
import os

from perseus.settings import switch

from ..attention import pv_product_name


def plan_rot_scope(plan_dir, progs, dyn_rot=(), half=1 << 15):
    """The rotation steps a planned Session generates keys for (its programs' rotations + `dyn_rot`, mod N/2; the
    refresh routes' LT keys are added by the Session per route) checked against the plan's `plan_rot_steps.json` (the
    key set the plan was made for): a step outside it raises, naming it. Returns
    (program steps, plan steps or None when the plan ships no list)."""
    steps = {int(s) % half for p in progs for s in p.rot_steps()} | {int(s) % half for s in dyn_rot}
    steps.discard(0)
    f = os.path.join(str(plan_dir), "plan_rot_steps.json")
    if not os.path.exists(f):
        return len(steps), None
    with open(f) as fh:
        scope = {int(s) % half for s in json.load(fh)} - {0}
    out = sorted(steps - scope)
    if out:
        raise RuntimeError(f"{f}: the programs rotate by {out[:8]} ({len(out)} steps) outside the plan's rotation keys")
    return len(steps), len(scope)


def parse_plan_windows(spec):
    """`--plan-windows 128:dirA,256:dirB,...` as [(bound, plan dir)] by bound: a window's plan serves the positions
    below its bound and at or above the bound before it."""
    out = []
    for item in str(spec).split(","):
        bound, sep, d = item.strip().partition(":")
        if not sep or not d.strip() or not bound.strip().isdigit():
            raise ValueError(f"plan window {item!r}: expected <bound>:<plan dir>")
        out.append((int(bound), d.strip()))
    out.sort(key=lambda w: w[0])
    bounds = [b for b, _d in out]
    if bounds[0] <= 0 or len(set(bounds)) != len(bounds):
        raise ValueError(f"plan windows {spec!r}: the bounds must be positive and distinct")
    return out


def v_state_levels(plan_dirs, n, unit):
    """Per block, the level the V cache states are pushed and kept at under the plans `plan_dirs` (one dir, or a tuple:
    the plan window a state is pushed under and every later one, which read it too; 0: the refresh's own). One product
    reads them, with the softmax's output (attention.pv_product_name): at its level they hold the limbs it reads and no
    more; over several plans the richest level any of them reads (a block one of them does not plan so: 0).
    `unit`: primes per level (FheOps.unit). KV_V_LEVEL=0: off."""
    if switch("KV_V_LEVEL") == "0":
        return [0] * n
    dirs = (plan_dirs,) if isinstance(plan_dirs, (str, os.PathLike)) else tuple(plan_dirs)
    return list(_v_state_levels(tuple(str(d) for d in dirs), n, unit))


@functools.lru_cache(None)
def _v_state_levels(dirs, n, unit):
    out = [0] * n
    for b in range(n):
        lv = []
        for d in dirs:
            path = os.path.join(d, f"block_{b}_placement.json")
            if not os.path.exists(path):
                lv.append(0)
                continue
            with open(path) as f:
                s = json.load(f)["summary"]
            name = pv_product_name(b)
            # the product's level with its rescale pending is its operands' (one unit under the rescaled level); a
            # state waits for its own rescale
            lv.append(int(s["final_named_levels"][name]) - unit if s["final_named_degs"].get(name) == 2 else 0)
        out[b] = 0 if not lv or 0 in lv else min(lv)
    return tuple(out)


def window_index(windows, pos):
    """The index of the window serving position `pos` (the first whose bound exceeds it)."""
    for i, (bound, _d) in enumerate(windows):
        if pos < bound:
            return i
    raise ValueError(f"position {pos} is past the last plan window (positions < {windows[-1][0]})")


def check_plan_windows(dirs):
    """The plans of one windowed run differ only in the magnitudes their refreshes were sized from, and one session
    serves them all: their PLAN_CMD.txt `runtime=` switches and `configs=` line, their placements' Config stamp and
    their block set must be equal (raises naming the first plan that differs). Returns the union of their
    `plan_rot_steps.json` (None when none ships one). The session's rotation keys, refresh routes and bootstrap
    variants are those of the compiled programs of every class, so they cover every window's plan."""
    import shlex

    def facts(d):
        cmd = {}
        p = os.path.join(d, "PLAN_CMD.txt")
        if os.path.exists(p):
            with open(p) as f:
                for line in f.read().splitlines():
                    k, sep, v = line.partition("=")
                    if sep and k.isidentifier():
                        cmd[k] = v
        blocks = sorted(f for f in os.listdir(d) if f.startswith("block_") and f.endswith("_placement.json"))
        if not blocks:
            raise ValueError(f"plan window {d}: no block_*_placement.json")
        with open(os.path.join(d, blocks[0])) as f:
            stamp = json.load(f).get("config")
        return {"runtime": dict(kv.split("=", 1) for kv in shlex.split(cmd.get("runtime", ""))),
                "configs": cmd.get("configs", "").split()[:1], "stamp": stamp, "blocks": blocks}

    dirs = [str(d) for d in dirs]
    ref = facts(dirs[0])
    for d in dirs[1:]:
        f = facts(d)
        for k in ("runtime", "configs", "stamp", "blocks"):
            if f[k] != ref[k]:
                what = k
                if k == "runtime":
                    what = "runtime switches " + ", ".join(sorted(x for x in set(f[k]) | set(ref[k])
                                                                  if f[k].get(x) != ref[k].get(x))[:6])
                raise ValueError(f"plan windows: {d} differs from {dirs[0]} in its {what}")
    rot = None
    for d in dirs:
        p = os.path.join(d, "plan_rot_steps.json")
        if os.path.exists(p):
            with open(p) as f:
                rot = (rot or set()) | {int(s) for s in json.load(f)}
    return None if rot is None else sorted(rot)
