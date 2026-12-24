"""The receipt of an encrypted run: what ran, how secure, how exact, how fast, how much memory, and how to run it again.

A model's `measure` (perseus.verify.models) gives a `Measurement`; `judge` holds it against a `Spec` and writes the
`Receipt`. Nothing here is taken from a model's own summary: the security comes from the run's key request, the accuracy
from its decrypted outputs against the plaintext model's.
"""
from __future__ import annotations

import dataclasses
import datetime
import hashlib
import os
import statistics
import subprocess
from pathlib import Path

from . import security

SWITCHES = ("PC_", "PF_", "SM_", "FIDESLIB_", "PERSEUS_", "CHAIN", "BTS_", "KV_", "LN_", "GELU_", "CKKS_")
NOT_SWITCHES = ("PC_WORK_DIR", "PERSEUS_DATA")


@dataclasses.dataclass
class Spec:
    """What the run must meet."""
    security_bits: float = 128.0
    max_error: float = 1e-2             # the worst output's error, in the model's metric (Measurement.metric)
    max_seconds: float | None = None
    max_gpu_gb: float | None = None


@dataclasses.dataclass
class Output:
    """One input's decrypted output against the plaintext model's."""
    name: str
    agree: bool
    error: float
    seconds: list[float]


@dataclasses.dataclass
class Measurement:
    model: str
    task: str
    plan: str | list[str]               # its plan directories
    metric: str                         # what `Output.error` is
    timed: str                          # what `Output.seconds` covers
    outputs: list[Output]
    manifests: list[str]                # the key request of every session opened
    bootstraps: int
    gpu_gb: float
    switches: dict[str, str]
    client: str = "in process"          # who held the secret: the server's process ("in process") or its own


def _git(*args) -> str:
    root = Path(__file__).resolve().parent
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _tree_hash(*dirs: str) -> str:
    h = hashlib.sha256()
    for d in dirs:
        for f in sorted(p for p in Path(d).rglob("*") if p.is_file()):
            h.update(f.relative_to(d).as_posix().encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()[:16]


def switches() -> dict[str, str]:
    """The run's switches in the environment, so that a receipt shows what differs from another's."""
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(SWITCHES) and k not in NOT_SWITCHES}


def judge(m: Measurement, spec: Spec, command: str, gpu: str) -> dict:
    """The receipt (JSON-ready): the measurement, the verdict on each requirement of `spec`, `pass` if all hold."""
    plans = [m.plan] if isinstance(m.plan, str) else m.plan
    keys: dict[tuple, dict] = {}
    for man in m.manifests:
        for r in security.report(man):
            k = (r["key"], r["estimate"])
            if k not in keys or r["count"] > keys[k]["count"]:
                keys[k] = r
    rows = sorted(keys.values(), key=lambda r: (r["bits"], r["key"]))
    bits = security.min_bits(rows)
    times = [s for o in m.outputs for s in o.seconds]
    seconds = statistics.median(times) if times else float("inf")
    worst = max((o.error for o in m.outputs), default=float("inf"))
    agree = sum(o.agree for o in m.outputs)
    checks = {"security": bits >= spec.security_bits,
              "accuracy": bool(m.outputs) and agree == len(m.outputs) and worst <= spec.max_error}
    if spec.max_seconds is not None:
        checks["speed"] = seconds <= spec.max_seconds
    if spec.max_gpu_gb is not None:
        checks["memory"] = m.gpu_gb <= spec.max_gpu_gb
    return {
        "format": 1, "pass": all(checks.values()), "checks": checks, "spec": dataclasses.asdict(spec),
        "model": m.model, "task": m.task,
        "security": {"bits": bits, "keys": rows, "client": m.client},
        "accuracy": {"agree": agree, "of": len(m.outputs), "metric": m.metric, "worst": worst,
                     "outputs": [dataclasses.asdict(o) for o in m.outputs]},
        "speed": {"seconds": seconds, "timed": m.timed, "runs": len(times)},
        "memory": {"gpu_gb": m.gpu_gb}, "bootstraps": m.bootstraps,
        "run": {"command": command, "gpu": gpu, "commit": _git("rev-parse", "HEAD"),
                "clean": not _git("status", "--porcelain", "--untracked-files=no"),
                "plan": ", ".join(os.path.basename(os.path.normpath(d)) for d in plans), "plan_hash": _tree_hash(*plans),
                "switches": m.switches, "date": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")},
    }


def text(r: dict) -> str:
    """The receipt as a person reads it."""
    ok = {True: "ok", False: "FAILED"}
    acc, sp, c, run = r["accuracy"], r["speed"], r["checks"], r["run"]
    weakest = r["security"]["keys"][0]["key"] if r["security"]["keys"] else "no keys"
    rows = [
        ("model", f"{r['model']}, {r['task']}", None),
        ("security", f"{r['security']['bits']:.0f} bits (weakest key: {weakest})", c["security"]),
        ("accuracy", f"{acc['agree']}/{acc['of']} outputs agree with the plaintext model, worst {acc['metric']} "
                     f"{acc['worst']:.2g}", c["accuracy"]),
        ("speed", f"{sp['seconds']:.2f} s (median of {sp['runs']}; {sp['timed']})", c.get("speed")),
        ("GPU memory", f"{r['memory']['gpu_gb']:.1f} GiB", c.get("memory")),
        ("bootstraps", str(r["bootstraps"]), None),
        ("secret key", f"held {r['security']['client']}", None),
        ("ran on", f"{run['gpu']}, commit {run['commit'][:8]}{'' if run['clean'] else ' + local changes'}, plan "
                   f"{run['plan']} ({run['plan_hash'][:8]})", None),
        ("reproduce", run["command"], None)]
    w = max(len(k) for k, _v, _o in rows)
    lines = [f"  {k:<{w}}  {v}" + ("" if o is None else f"  [{ok[o]}]") for k, v, o in rows]
    return "\n".join([f"{'PASS' if r['pass'] else 'FAIL'}  {r['model']}", *lines])
