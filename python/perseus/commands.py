"""The commands on a model, by its Hugging Face name (perseus.verify.models):

    perseus verify <model>       what Perseus has for it and what is missing; runs nothing
    perseus run <model>          the encrypted run and its receipt, when nothing is missing
    perseus implement <model>    makes what is missing
"""
from __future__ import annotations

import argparse
import json
import secrets
import shlex
import sys


def _parser(cmd: str, what: str) -> argparse.ArgumentParser:
    from perseus.verify.models import SHIPPED
    ap = argparse.ArgumentParser(prog=f"perseus {cmd}", description=what)
    ap.add_argument("model", help=f"the Hugging Face name of a decoder, or {', '.join(sorted(SHIPPED))}")
    ap.add_argument("--tokens", type=int, default=15, help="a decoder: the positions a run covers")
    return ap


def report(model: str, tokens: int, file=None) -> list:
    """Print the model's parts; returns the missing ones."""
    from perseus.verify.models import parts
    ps = parts(model, tokens)
    print(f"{model}, {tokens} tokens" if len(ps) > 1 else model, file=file)
    for p in ps:
        print(f"  {'have   ' if p.ready else 'missing'}  {p.what:<16}  {p.detail}", file=file)
    missing = [p for p in ps if not p.ready]
    code = [p for p in missing if p.by == "agent"]
    print(f"ready: perseus run {model}" if not missing else f"not ready: {len(code)} of these need new code" if code else
          "shipped, outside these commands for now" if any(p.by == "perseus" for p in missing) else
          f"not ready, no new code needed: perseus implement {model} --tokens {tokens}", file=file)
    return missing


def verify(argv) -> int:
    a = _parser("verify", "what Perseus has for a model and what is missing").parse_args(argv)
    return 1 if report(a.model, a.tokens) else 0


def _fresh(argv, cwd) -> str | None:
    """A Perseus command on the code as it is on disk now; its last lines when it fails."""
    import subprocess
    r = subprocess.run([sys.executable, "-m", *argv], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return None if r.returncode == 0 else "\n".join(r.stdout.splitlines()[-40:])


# bootstraps in a decoder block, on average: the shipped ones take 7 to 12
SLOW = 13


def _drop(paths, repo) -> None:
    """Delete what an earlier round built; a file git knows is never touched."""
    import os
    import shutil
    import subprocess
    for p in paths:
        if not subprocess.run(["git", "ls-files", "--", p], cwd=repo, capture_output=True, text=True, check=True).stdout.strip():
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)


def write_code(a, missing) -> None:
    """The agent's rounds: it writes the missing parts, Perseus judges them on its own (the untouched judge, the tests, the port
    with its check against the original model) and hands back what failed. The code stays uncommitted, for the user."""
    from perseus import agent
    from perseus._paths import PKG
    if a.rounds < 1:
        raise RuntimeError("new code is still needed")
    repo = PKG.parent.parent
    agent.snapshot(repo)
    who = agent.choose(a.agent)
    env = agent.environment(who)
    from perseus.decoder import port
    task = f"The model: {a.model}. Missing:\n" + "\n".join(f"- {p.detail}" for p in missing)
    why = right = None
    for k in range(a.rounds):
        print(f"[implement] {who.title}, round {k + 1} of {a.rounds}", flush=True)
        agent.work(who, env, repo, task if why is None else f"{task}\n\nYour last attempt was refused:\n{why}")
        _drop(port.outputs(a.model), repo)          # made with the code of the round before
        # the code just written is read by new processes only
        why = (agent.review(repo) or _fresh(["pytest", "-q", "python/tests/test_decoder_arch.py"], repo)
               or _fresh(["perseus", "implement", a.model, "--tokens", str(a.tokens), "--max-error", str(a.max_error),
                          "--rounds", "0"], repo))
        if why is None:
            n = port.refreshes(a.model, a.tokens)
            mean = sum(n) / len(n)
            print(f"[implement] right; {mean:.1f} bootstraps in a block, {sum(n)} in all blocks", flush=True)
            if mean > SLOW and k + 1 < a.rounds:
                right = agent.patch(repo, repo / "logs" / "port" / f"{port.slug(a.model)}_right.patch")
                why = (f"The model is right but slow: {mean:.1f} bootstraps in a block (by block: {n}), and the dearest shipped model has "
                       f"12. Compare with your estimate, find the steps that cost them and improve them, keeping it right.")
                print(f"[implement] slow, sent back; this version is kept in {right}", flush=True)
                continue
            if mean > SLOW:
                print("[implement] still slower than the shipped models: read the agent's reasons", flush=True)
            print("[implement] accepted; read it before you commit it:\n  " + "\n  ".join(agent.changes(repo)), flush=True)
            return
        print(f"[implement] refused:\n{why}", flush=True)
    raise RuntimeError(f"not solved in {a.rounds} rounds; the agent's changes are left uncommitted"
                       + (f"; a slower version that was right: {right}" if right else ""))


def implement(argv) -> int:
    from perseus import agent
    from perseus.decoder import port
    from perseus.verify.models import SHIPPED
    ap = _parser("implement", "make what a model misses")
    ap.add_argument("--max-error", type=float, default=1e-2, help="largest KL of the approximations alone")
    ap.add_argument("--agent", choices=sorted(agent.CONNECTIONS), default=None, help="who writes new code (default: ask)")
    ap.add_argument("--rounds", type=int, default=3, help="how often the agent may correct its work")
    a = ap.parse_args(argv)
    missing = report(a.model, a.tokens)
    if not missing:
        return 0
    if a.model in SHIPPED or any(p.by == "perseus" for p in missing):
        return 1
    if any(p.by == "agent" for p in missing):
        write_code(a, [p for p in missing if p.by == "agent"])
    else:
        port.build(a.model, a.tokens, a.max_error)
    return 1 if report(a.model, a.tokens) else 0


def _gpu(device) -> str:
    import subprocess

    from perseus.runner.env import physical_device
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", physical_device(device)],
                              capture_output=True, text=True, timeout=20, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown GPU"


def run(argv) -> int:
    from perseus.verify import receipt
    from perseus.verify.models import SHIPPED, Request, measure
    ap = _parser("run", "run a model encrypted as its client would, and print the receipt")
    ap.add_argument("--inputs", type=int, default=2, help="how many inputs the judge draws")
    ap.add_argument("--seed", type=int, default=None, help="what it draws them with (default: fresh randomness)")
    ap.add_argument("--repeat", type=int, default=1, help="timed runs per input")
    ap.add_argument("--device", type=int, default=None, help="GPU index (default: the first visible)")
    ap.add_argument("--security", type=float, default=128.0, help="fewest bits any key may have")
    ap.add_argument("--max-error", type=float, default=1e-2, help="largest error of an output, in the model's metric")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--max-gpu-gb", type=float, default=None)
    ap.add_argument("--json", default=None, help="also write the receipt here")
    a, extra = ap.parse_known_args(argv)
    if report(a.model, a.tokens, sys.stderr):
        return 2
    seed = secrets.randbits(32) if a.seed is None else a.seed
    m = measure(Request(a.model, a.inputs, seed, a.repeat, a.device, a.tokens, extra))
    spec = receipt.Spec(a.security, a.max_error, a.max_seconds, a.max_gpu_gb)
    cmd = ["perseus", "run", a.model, "--inputs", str(a.inputs), "--seed", str(seed), "--repeat", str(a.repeat),
           *([] if a.model in SHIPPED else ["--tokens", str(a.tokens)]), *extra]
    r = receipt.judge(m, spec, shlex.join(cmd), _gpu(a.device))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(r, f, indent=1)
    print("\n" + receipt.text(r), flush=True)
    return 0 if r["pass"] else 1


COMMANDS = {"verify": verify, "run": run, "implement": implement}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        return COMMANDS[argv[0]](argv[1:])
    except (ValueError, RuntimeError) as e:
        print(f"perseus {argv[0]}: {e}", file=sys.stderr, flush=True)
        return 2
