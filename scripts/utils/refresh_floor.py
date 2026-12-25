"""refresh_floor.py PLAN[:GRAPH] ... [--noise 8e-6]: the refreshes of a plan that sit where their error is scaled up.

1. Softmax: a refresh leaves every slot an absolute floor error. A squaring after it shrinks the floor of the small
   per-key entries; with no squaring left, the last product by 1/sum scales it up and P.V adds it over the keys. Listed:
   the refreshes of per-key values (not of sums or reciprocals) that reach P.V through a product by a reciprocal and no
   squaring, the largest reciprocal of the capture (the factor), and noise x max(1, value) x factor, the error on a
   probability. The cure is FORBID_STEPS .sq (plan/placer/round_sq.py).
2. The planner's refreshes (placed, or hints that fire) in the steps .var, .mean and .qkv, its default forbid list, which
   a recipe's FORBID_STEPS replaces.
PLAN: a plan dir; GRAPH: its captured graphs (default: the graph= line of PLAN_CMD.txt). Exits 1 when it lists any."""
import argparse
import collections
import json
import os
import re
import sys

DEFAULT_FORBID = (".var", ".mean", ".qkv")


def softmax_floor(nodes: list[dict], plan: dict) -> list[tuple]:
    """[(refreshed value, its op, "dense" or its slots, its magnitude, the largest factor)] of one block."""
    at = {n["output"]: n for n in nodes if n.get("output")}
    use = collections.defaultdict(list)
    for n in nodes:
        for v in set(n.get("inputs", ())):
            use[v].append(n)

    def soft(n):
        return re.search(r"softmax(\.|$)", n.get("step", "")) is not None

    def mag(v):
        return at[v].get("output_max_abs") or 0.0

    sums: set = set()        # the sums over the keys and what is computed from them alone
    for n in nodes:
        ct = [v for v in n.get("inputs", ()) if v in at]
        if soft(n) and n.get("output") and (n["op_type"] == "rotate_sum" or (ct and all(v in sums for v in ct))):
            sums.add(n["output"])
    fired = {p["target_var"] for p in plan.get("placements", [])} | set(plan.get("hint_fire") or ())
    fired |= {n["output"] for n in nodes if n["op_type"] == "deliberate_bootstrap"}
    slots, out = plan.get("sparse_slots") or {}, []
    for v in sorted(fired):
        if v not in at or v in sums or "softmax" not in at[v].get("step", ""):
            continue
        best, gain, todo = 0.0, {v: 1.0}, [v]
        while todo:
            x = todo.pop()
            for n in use[x]:
                y = n.get("output")
                if not y or "softmax" not in n.get("step", ""):
                    continue
                if soft(n) and (n["op_type"] in ("square", "rotate_sum") or y in fired):
                    continue
                g = gain[x]
                ct = [i for i in n["inputs"] if i in at]
                if n["op_type"].startswith("mult") and len(ct) == 2 and ct[0] != ct[1]:
                    other = ct[1] if ct[0] == x else ct[0]
                    if other in sums:
                        g *= max(1.0, mag(other))
                if "softmax_v" in n["step"]:
                    best = max(best, g)
                if g > gain.get(y, 0.0):
                    gain[y] = g
                    todo.append(y)
        if best > 1.0:
            out.append((v, at[v]["op_type"], f"{slots[v]}-slot" if v in slots else "dense", mag(v), best))
    return out


def report(plan: str, graph: str | None, noise: float) -> int:
    if graph is None:
        graph = re.search(r"^graph=(\S+)", open(os.path.join(plan, "PLAN_CMD.txt")).read(), re.M)[1]
    print(f"{plan} (graphs {graph})")
    files = [f for f in os.listdir(plan) if re.fullmatch(r"block_\d+_placement\.json", f)]
    bad = other = 0
    for f in sorted(files, key=lambda f: int(f.split("_")[1])):
        b = f.split("_")[1]
        g = os.path.join(graph, f"block_{b}", "graph.json")
        if not os.path.exists(g):
            print(f"  block {b}: no graph {g}")
            continue
        nodes, p = json.load(open(g))["nodes"], json.load(open(os.path.join(plan, f)))
        if not any(n.get("output_max_abs") for n in nodes):
            print(f"  block {b}: the graph has no magnitudes, so no factor: skipped")
            continue
        rows, kinds = softmax_floor(nodes, p), collections.defaultdict(list)
        for _v, op, route, m, k in rows:
            kinds[op, route].append((m, k, noise * max(1.0, m) * k))
        for (op, route), r in kinds.items():
            m, k, e = (max(x[i] for x in r) for i in range(3))
            print(f"  block {b}: {len(r)} {route} refreshes after {op} reach P.V without a squaring: value up to {m:.3g}, "
                  f"factor up to {k:.3g}, error on a probability up to {e:.1e}")
        step = {n["output"]: n.get("step", "") for n in nodes if n.get("output")}
        put = [q["target_var"] for q in p.get("placements", [])] + list(p.get("hint_fire") or ())
        c = collections.Counter(s for v in put for s in DEFAULT_FORBID if s in step.get(v, ""))
        if c:
            print(f"  block {b}: planner refreshes in " + ", ".join(f"{s} {n}" for s, n in c.items()))
        bad, other = bad + len(rows), other + sum(c.values())
    print(f"  total: {bad} softmax refreshes scaled by 1/sum, {other} in {', '.join(DEFAULT_FORBID)}")
    return bad + other


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("plans", nargs="+", metavar="PLAN[:GRAPH]")
    ap.add_argument("--noise", type=float, default=8e-6, help="a dense refresh's rms error on a value of size 1")
    a = ap.parse_args()
    return int(any([report(*(p.split(":", 1) + [None])[:2], a.noise) for p in a.plans]))


if __name__ == "__main__":
    sys.exit(main())
