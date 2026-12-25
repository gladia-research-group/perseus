#!/usr/bin/env python3
"""Per-launch split of key switches from an nsys sqlite export: ks_trace.py <trace.sqlite> [<min count>]

For every shape of a key switch (ModUp, inner products, ModDown back to back on one stream), the median over its runs of each
kernel's advance (its end minus the end of the kernel before it: these sum to the operation's time), its own run time and the
wait between the two. A switch whose inner product is split over two streams shows the second half as the wait of the
ModDown's first kernel; a ModUp directly followed by the next ModUp (sums ModDowned once) is matched as well. Record one with
  nsys profile -t cuda -o ops ./pc-bench ops --reps 40 --seeds 1 && nsys export -t sqlite -o ops.sqlite ops.nsys-rep
"""
import collections
import re
import sqlite3
import statistics as st
import sys

LETTER = (("ntt_inv_rows", "i"), ("ntt_inv", "j"), ("bconv", "b"), ("ntt_fwd_rows", "g"), ("ntt_fwd", "f"), ("cols_rs", "f"), ("ks_dot", "D"), ("tensor", "t"), ("wsum", "w"))
SWITCH = re.compile(r"t?ijbfgDw?ijbfg")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    least = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
    streams = collections.defaultdict(list)
    q = "select k.streamId, s.value, k.start, k.end, k.gridY * k.gridZ from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName order by k.start"
    for stream, name, a, b, rows in db.execute(q):
        streams[stream].append((name, a, b, rows))
    shapes = collections.defaultdict(list)
    for ks in streams.values():
        text = "".join(next((c for p, c in LETTER if k[0].startswith(p)), ".") for k in ks)
        for m in SWITCH.finditer(text):
            if m.start() == 0:
                continue
            run, end = ks[m.start():m.end()], ks[m.start() - 1][2]
            row = []
            for _, a, b, _ in run:
                row.append((b - end, b - a, a - end))
                end = b
            # the first kernel follows an idle device in a bench: count it from its own start
            if row[0][2] > 3000:
                row[0] = (row[0][1], row[0][1], 0)
            shapes[tuple((k[0], k[3]) for k in run)].append(row)
    for shape, runs in sorted(shapes.items(), key=lambda x: -len(x[1])):
        if len(runs) < least:
            continue
        med = [[st.median(r[i][j] for r in runs) / 1e3 for j in range(3)] for i in range(len(shape))]
        print(f"{len(runs)} x  {sum(m[0] for m in med):.1f} us")
        for (name, rows), (adv, dur, wait) in zip(shape, med):
            print(f"  {name:22s} rows {rows:4d}  advance {adv:6.1f}  runs {dur:6.1f}  after the end of the one before {wait:6.1f}")


if __name__ == "__main__":
    main()
