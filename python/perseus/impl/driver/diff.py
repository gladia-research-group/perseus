"""What changes between two tokens' recorded streams: scalars, rotations, empty caches; anything else does not bind."""
from __future__ import annotations


def _canon(pos, names, keys=None):
    """Input names as their position among the block's inputs (anon names differ from token to token); a cache state
    as its cache key (`keys`: its position moves with how many states the token reads before it, e.g. a fixed state
    after the K/V a first token does not read yet)."""
    keys = keys or {}
    return [keys[x] if x in keys else f"in{pos[x]}" if x in pos else
            ("const" if x.startswith("const(") else "rot" if x.startswith("rot(") else x) for x in names]


def _cache_keys(r, fixed):
    """{input name: cache key} of a block record's fixed-state inputs (keys in `fixed`)."""
    return {n: r.kv_pre[id(o)] for n, o in r.objs.items() if r.kv_pre.get(id(o)) in fixed}


def diff_block(ref, rec, fixed=()):
    """(scalars {name: v}, rotations {name: k}, zero-cache input positions) that turn the reference program into
    this token's stream; raises on any other difference (the plan does not bind). `fixed`: the block's fixed-state
    cache keys (PlannedRun.kv_fixed), compared by key, not position."""
    if len(ref.nodes) != len(rec.nodes):
        raise RuntimeError(f"op stream of {len(rec.nodes)} nodes, the program's has {len(ref.nodes)}")
    scal, rots, zero = {}, {}, set()
    rin, yin = ref.pos(), rec.pos()
    rk, yk = (_cache_keys(ref, fixed), _cache_keys(rec, fixed)) if fixed else ({}, {})
    for x, y in zip(ref.nodes, rec.nodes):
        xi, yi = _canon(rin, x["inputs"], rk), _canon(yin, y["inputs"], yk)
        same = x["op_type"] == y["op_type"] and xi == yi and x["output"] == y["output"]
        ax, ay = x.get("args", {}), y.get("args", {})
        if same:
            if ax.get("scalar") != ay.get("scalar"):
                scal[x["output"]] = float(ay["scalar"])
            if x["op_type"] == "rotate" and x["inputs"][1] != y["inputs"][1]:
                rots[x["output"]] = int(y["inputs"][1][4:-1])
            continue
        if x["output"] == y["output"] and y["op_type"] == "add" and ay.get("scalar") == 0.0:
            if x["op_type"] == "rotate" and xi[0] == yi[0]:            # a rotation by 0 written as x + 0
                rots[x["output"]] = 0
                continue
            if x["op_type"] == "add_inplace" and xi[1] == yi[0] and x["inputs"][0] in rin:
                zero.add(rin[x["inputs"][0]])                         # x + (empty cache)
                continue
        raise RuntimeError(f"node {x['output']} ({x.get('step')}): {x['op_type']} {xi} vs {y['op_type']} {yi}")
    return scal, rots, zero


def _sig(r):
    return tuple((n["op_type"], len(n["inputs"]), n.get("step")) for n in r.nodes)
