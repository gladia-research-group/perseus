#!/usr/bin/env python
"""Llama's CutMax schedules (decoder/argmax.py CUTMAX): the whole vocabulary and its first n ids, on logit rows.

    python scripts/utils/fit_cutmax_llama.py OUT_CONFIGS HEAD.npy ROWS.npy [ROWS.npy ...] [--first 32768 16384]

ROWS: hidden states after the final norm [N, dim] (logits = rows @ HEAD.T, HEAD [vocab, dim]) or logit rows [N, vocab];
tens of thousands, for the tails. The outer schedule is SCHEDULES below with every m from the rows: y peaks at 8 / 1.15
over them (1 / 1.15 in the last iteration), since the one-hot's y grows with sqrt(vocab). The normalisers are calibrate
... cutmax.fit_scaled's on the rows with the largest spreads and a random sample, without those whose spread (or final sum)
is in an iteration's lowest LOW: under its band a normaliser only falls short (a softer step), over it it diverges.
Against GPT-2's (9, 3, 3, 3, 7): the first c is large for the tokens 20 sigma under the mean that Llama's rows have
(an odd power keeps them), and the last two powers are larger, so fewer near ties stay mixed."""
import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python"))
from perseus.calibrate.approximations.cutmax import fit_scaled  # noqa: E402

# p, c of the five iterations: the whole vocabulary (0), its first n ids
SCHEDULES = {0: ((9, 3, 3, 5, 13), (8.0, 10.0, 3.0, 5.0, 3.0)),
             32768: ((9, 3, 3, 5, 13), (10.0, 5.0, 3.0, 14.0, 3.0)),
             16384: ((9, 3, 3, 5, 13), (10.0, 7.0, 3.0, 10.0, 3.0))}
MARGIN, SHIFT_MAX, ENTRY, LOW, TOP, SAMPLE = 1.15, 8.0, 1.0 / 256, 1e-3, 16, 1000
WIDEST = 1.8        # the first normaliser's argument at the widest row of all, the dropped ones too: it diverges near 2.7
# y of an iteration times this factor (its power's output then has a usable centring mask), and what the Newton steps
# carry y / of, by their count (CutMaxCfg.out_scale, newton_carry)
OUT_SCALE = (0.25, 0.5, 0.5, 0.35, 1.0)


def carry(steps):
    return 1.0 if len(steps) < 6 else 8.0 if len(steps) < 8 else 64.0


def power(y, p):
    out = None
    while p:
        if p & 1:
            out = y if out is None else out * y
        p >>= 1
        y = y * y if p else y
    return out


def forward(x, P, C, m):
    """The outer schedule with exact normalisers on [N, n] logits: per row the spread sum (x - mu)^2 of every iteration
    and, last, the final sum; and the largest |1 + (x - mu) / (c sigma)| of every iteration."""
    x, n, spread, peak = x * ENTRY, x.shape[1], [], []
    for p, c, mi in zip(P, C, m):
        d = x - x.mean(axis=1, keepdims=True)
        t = (d * d).sum(axis=1)
        y = 1.0 + d / (c * np.sqrt(t / n))[:, None]
        spread.append(t)
        peak.append(np.maximum(y.max(axis=1), -y.min(axis=1)))
        x = power(y / mi, p)
    spread.append(x.sum(axis=1))
    return np.stack(spread, 1), np.stack(peak, 1)


def outer_m(peak):
    """Every iteration's m: MARGIN x the rows' largest |y|, / SHIFT_MAX before the last."""
    return [round(MARGIN * float(v) / (SHIFT_MAX if i + 1 < peak.shape[1] else 1.0), 3)
            for i, v in enumerate(peak.max(axis=0))]


def fit(logits, count, sched, pool, batch=128):
    """The "cutmax" section on `count` rows, logits(i) -> [len(i), n] of the row indices i."""
    P, C = sched
    idx = [np.arange(s, min(s + batch, count)) for s in range(0, count, batch)]
    m = [1.0] * len(P)                                   # a spread and a peak of any m: they only rescale the next x
    out = list(pool.map(lambda i: forward(logits(i).astype(np.float64), P, C, m), idx))
    spread, peak = (np.concatenate([o[k] for o in out]) for k in (0, 1))
    low = (spread < np.quantile(spread, LOW, axis=0))[:, 1:].any(axis=1)
    keep = set(np.argsort(-spread, axis=0)[:TOP].ravel()) | set(np.argsort(-peak, axis=0)[:TOP].ravel())
    keep |= set(np.random.default_rng(0).choice(count, min(SAMPLE, count), replace=False))
    for j in range(1, len(P) + 1):                         # the lowest spreads that stay
        keep |= set(np.where(~low)[0][np.argsort(spread[~low, j])[:TOP]])
    keep = np.array(sorted(i for i in keep if not low[i]))
    rows = logits(keep)
    sec = fit_scaled([rows], {"entry_scale": ENTRY, "p": list(P), "c": list(C), "m": outer_m(peak)}, sum_tol=1e-4)
    sec["x_scale"][0] = min(sec["x_scale"][0], WIDEST / float(spread[:, 0].max()))
    n = rows.shape[1]
    sec.update(spru_mean=1, newton_fold=1, conj_once=1, entry_dd=1, out_scale=list(OUT_SCALE),
               newton_carry=[carry(s) for s in sec["newton"]])
    fold = 1.0
    for i in range(len(P)):                              # the centring masks' size, what OUT_SCALE is for
        k = 0.5 * math.sqrt(n * sec["x_scale"][i]) / (sec["c"][i] * sec["m"][i]) / fold * (ENTRY if i == 0 else 1.0)
        print(f"  iteration {i}: m {sec['m'][i]}, {len(sec['newton'][i])} Newton steps, centring mask "
              f"2^{math.log2(0.5 * k / n):.1f}", flush=True)
        fold = OUT_SCALE[i] ** P[i]
    print(f"  sum: {len(sec['sum_newton'])} Newton steps; {len(keep)} of {count} rows, {int(low.sum())} too low",
          flush=True)
    return sec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("head")
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--first", nargs="*", type=int, default=[32768, 16384])
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    W = np.load(a.head, mmap_mode="r")
    src = [np.load(p, mmap_mode="r") for p in a.rows]
    at = np.cumsum([0] + [len(r) for r in src])
    out = {}
    with ThreadPoolExecutor(a.threads) as pool:
        for n in [W.shape[0]] + list(a.first):
            Wn = np.asarray(W[:n], dtype=np.float32).T

            def logits(i):
                parts = []
                for r, lo, hi in zip(src, at, at[1:]):
                    j = i[(i >= lo) & (i < hi)] - lo
                    if len(j):
                        x = np.asarray(r[j], dtype=np.float32)
                        parts.append(x[:, :n] if x.shape[1] == W.shape[0] else x @ Wn)
                return np.concatenate(parts)

            print(f"{n} ids, {at[-1]} rows", flush=True)
            whole = n == W.shape[0]
            out["cutmax" if whole else f"cutmax_{n}"] = fit(logits, int(at[-1]), SCHEDULES[0 if whole else n], pool)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
