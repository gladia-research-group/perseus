#!/usr/bin/env python3
"""check_sched.py DIR: every slot hazard between the compute and side lanes of the schedules dumped by PC_SCHED_DUMP=DIR has its event wait.
check_sched.py --order DIR: every block reordered by PC_LANE_ORDER (dumped by PC_LANE_DUMP=DIR) holds the program order's ops once each,
after everything they read, and finds in its operands' (renamed) slots the values it reads."""
import collections, glob, json, sys


def check(rows):
    """(cross-lane hazards, [uncovered (step, producer)], steps per op on the side lane) of one block"""
    writer, readers, bad, n, side = {}, collections.defaultdict(list), [], 0, collections.Counter()
    for i, r in enumerate(rows):
        if r["dyn"]:
            writer, readers = {}, collections.defaultdict(list)
            continue
        lane = r["lane"]
        side[r["op"]] += lane == 1
        need = {writer[s] for s in r["r"] + r["w"] if s in writer} | {p for s in r["w"] for p in readers[s] if p != i}
        for p in need:
            q = rows[p]["lane"]
            if q != lane:
                n += 1
                if r["wait"][q] < p:  # stream order covers what the producer lane issued before the awaited step
                    bad.append((i, p))
        for s in r["r"]:
            readers[s].append(i)
        for s in r["w"]:
            writer[s], readers[s] = i, []
    return n, bad, side


def order(d):
    """errors of one reordered block: the ops, their dependencies, the slots' contents in the new order, the atoms"""
    err, new, slot = [], d["new"], d["slot"]
    if sorted(map(str, d["old"])) != sorted(map(str, new)) and sorted(str(o[:2]) for o in d["old"]) != sorted(str(o[:2]) for o in new):
        err.append("not the same ops")
    made, holds = set(d["inputs"]), {slot[v]: v for v in d["inputs"]}
    if len(holds) != len(d["inputs"]):
        err.append("two inputs in one slot")
    for i, (r, w, inplace, *_) in enumerate(new):
        err += [f"op {i} reads {v} before it is made" for v in r if v not in made]
        err += [f"op {i} reads {v} from slot {slot[v]} holding {holds.get(slot[v])}" for v in r if holds.get(slot[v]) != v]
        outs = [slot[v] for v in w]
        if len(set(outs)) != len(outs) or (not inplace and set(outs) & {slot[v] for v in r}) or made & set(w):
            err.append(f"op {i} writes over its operands, or a value twice")
        made |= set(w)
        holds.update(zip(outs, w))
    err += [f"output {v} overwritten" for v in d["outputs"] if holds.get(slot[v]) != v]
    if max(s for s in slot if s is not None) >= d["slots"]:
        err.append("a slot past the end")
    # an atom is one run of ops on one lane, in the program order's order
    runs, last, at = set(), None, {tuple(o[1]): i for i, o in enumerate(d["old"])}
    for i, o in enumerate(new):
        a = d["atom"][o[1][0]]
        if a != last and a in runs or a == last and (d["lane"][o[1][0]] != d["lane"][new[i - 1][1][0]] or at[tuple(o[1])] != at[tuple(new[i - 1][1])] + 1):
            err.append(f"op {i}: atom {a} split")
        runs.add(a)
        last = a
    return err


if __name__ == "__main__":
    if sys.argv[1] == "--order":
        files, wrong, moved = sorted(glob.glob(sys.argv[2] + "/*.json")), 0, 0
        for f in files:
            d = json.load(open(f))
            if not d["lane"]:
                print(f, "kept its program order")
                continue
            e = order(d)
            wrong += len(e)
            print(f"{f}: {len(d['new'])} ops, {sum(d['lane'][o[1][0]] for o in d['new'])} on the side lane, slots {d['slots0']} -> {d['slots']}, {len(e)} errors", e[:3])
        sys.exit(bool(wrong) or not files)
    files, tot, wrong, side = sorted(glob.glob(sys.argv[1] + "/*.jsonl")), 0, 0, collections.Counter()
    for f in files:
        n, bad, s = check([json.loads(x) for x in open(f)])
        tot, wrong, side = tot + n, wrong + len(bad), side + s
        if bad:
            print(f, "uncovered", bad[:5])
    print(f"{len(files)} blocks, {tot} cross-lane hazards, {wrong} without a wait; side lane: {dict(side)}")
    sys.exit(bool(wrong) or not files)
