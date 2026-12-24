"""Any decoder for `perseus run`: its encrypted decode on text the judge draws."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from perseus.settings import switch


def drawn(count: int, seed: int, tokens: int):
    """`count` starts of public documents, `tokens` positions after the first (public) token each."""
    from .tune import sink_docs
    return [np.asarray(d, dtype=np.int64) for d in sink_docs(tokens + 1, count, seed=seed)]


def measure(req):
    from perseus._paths import ASSETS, PKG
    from perseus.verify.receipt import Measurement, Output

    from . import hf
    from .arch import port_entry
    m = port_entry(req.model)
    hf.select(m.name)
    rows = []
    with tempfile.TemporaryDirectory(dir=switch("PC_WORK_DIR")) as tmp:
        for i, toks in enumerate(drawn(req.inputs, req.seed, req.tokens)):
            w, out = os.path.join(tmp, f"{i}.npy"), os.path.join(tmp, f"{i}.jsonl")
            np.save(w, toks)
            for k in range(req.repeat):
                argv = [sys.executable, "-m", "perseus.decoder.run_decode", "--model", m.name, "--tokens",
                        str(req.tokens), "--window", w, "--argmax", "--results", out, *req.extra]
                if req.device is not None:
                    argv += ["--device", str(req.device)]
                env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(PKG.parent), switch("PYTHONPATH", "")])}
                rc = subprocess.run(argv, env=env, cwd=ASSETS).returncode
                if rc:
                    raise RuntimeError(f"the encrypted decode ended with {rc}")
                got = [json.loads(x) for x in open(out)]
                if len(got) != req.tokens:
                    raise RuntimeError(f"{len(got)} positions of {req.tokens}")
                rows += [(f"text {i}, token {r['pos']}", r) for r in got]
    r0 = rows[0][1]
    return Measurement(
        model=m.name, task=f"next token, {req.tokens} positions of each text", plan=r0["plan"],
        metric="KL divergence",
        timed="a token: every block, the LM head and the encrypted argmax; apart: the next token's embedding lookup, "
              "the client's encryption and decryption, setup",
        # the server's choice is the encrypted argmax's
        outputs=[Output(nm, r["hit"] and r["cutmax"] == r["ref"], r["kl"], [r["token_s"]]) for nm, r in rows],
        manifests=sorted({r["keys"] for _n, r in rows}), bootstraps=max(r["bts"] for _n, r in rows),
        gpu_gb=max(r["gpu_gb"] for _n, r in rows), switches=r0["switches"])
