"""What a run is judged by: logit distributions against the reference's, per-block errors."""
from __future__ import annotations

import time

import numpy as np


def kl(p_logits, q_logits):
    p = np.asarray(p_logits, dtype=np.float64); q = np.asarray(q_logits, dtype=np.float64)
    p = np.exp(p - p.max()); p /= p.sum()
    q = np.exp(q - q.max()); q /= q.sum()
    return float(np.sum(p * (np.log(np.maximum(p, 1e-30)) - np.log(np.maximum(q, 1e-30)))))


def dist_report(ours, ref):
    ours = np.asarray(ours, dtype=np.float64); ref = np.asarray(ref, dtype=np.float64)
    top1, rtop = int(np.argmax(ours)), int(np.argmax(ref))
    ref_rank = int((ours > ours[rtop]).sum())
    return {"ref": rtop, "ref_rank": ref_rank, "kl": kl(ref, ours), "hit": top1 == rtop}


def dist_gate(results, kl_max=5.0, rank_max=8):
    bad = [r for r in results if "kl" in r and (r["kl"] > kl_max or r["ref_rank"] > rank_max)]
    return not bad, bad


def report(logits, gt_logits):
    """Per-position dist_report rows and the summary (top1 hits, median / max KL)."""
    rows = [dist_report(lg, gt) for lg, gt in zip(logits, gt_logits)]
    kls = sorted(r["kl"] for r in rows)
    return rows, {"top1": sum(r["hit"] for r in rows), "n": len(rows),
                  "medianKL": kls[len(kls) // 2], "maxKL": kls[-1]}


def max_error(got, ref, pos="tok"):
    """Decrypted rows against the reference's: the largest error, where, and the reference's range."""
    err = np.abs(got - ref).max(1)
    return f"maxerr={err.max():.3g} ({pos} {int(err.argmax())}) |x|={np.abs(ref).max():.3g}"


def tapped(fn, b, cb):
    """Stage fn with cb(b, its output, its seconds) after it."""
    def compute(x):
        t0 = time.time()
        x = fn(x)
        cb(b, x, time.time() - t0)
        return x
    return compute
