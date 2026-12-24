"""BERT-base (SST-2, 128 tokens) for `perseus run`: the default run of run_bert on text the judge draws."""
from __future__ import annotations


def measure(req):
    from perseus.verify.receipt import Measurement, Output, switches

    from . import run_bert
    got = []
    argv = ["--text", "", "--draw", str(req.inputs), "--draw-seed", str(req.seed), "--repeat", str(req.repeat), "--graphs"]
    if req.device is not None:
        argv += ["--device", str(req.device)]
    rc = run_bert.main(argv + req.extra, results=got.append)
    if rc or not got:
        raise RuntimeError(f"run_bert ended with {rc} and {len(got)} results")
    return Measurement(
        model="BERT-base", task="SST-2 sentiment, 128 tokens", plan=got[0]["plan"],
        metric="KL divergence",
        timed="encryption of the input and the 12 blocks; the embeddings, the classifier and decryption are the client's",
        outputs=[Output(r["name"], bool(r["agree"]), float(r["kl"]), r["walls"]) for r in got],
        manifests=sorted({r["keys"] for r in got}), bootstraps=got[0]["bts"], gpu_gb=max(r["gpu_gb"] for r in got),
        switches=switches())
