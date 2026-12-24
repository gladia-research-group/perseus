"""Capture the server's loop stages of a decode (the encrypted argmax, the chosen token's lookup) into its graph dir,
from exact logits: neither depends on the blocks beyond the logits' values, so no forward runs (CPU, minutes).
The chosen token may be in any of the vocabulary's ciphertexts, and every one of them needs the refreshes the winner's
does: the stages are recorded once per ciphertext with the winner in it, and keep the largest magnitudes.

    .venv/bin/python -m perseus.decoder.capture_loop graphs/X --plan bootstrap_placements/P --logits L.npy --pos 100

`--logits`: fp32 logits (T, vocab), as hf.oracle_logits caches them. Writes block_<n + 1> (argmax), block_<n + 2>
(lookup), n = the model's layers; plan them with make_plan.sh's `loop` stage."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import numpy as np


MAGNITUDES = ("output_max_abs", "output_max_dev", "output_max_coeff", "output_max_coeff_ac")


def winners(row, width: int):
    """`row` with its largest value in each ciphertext of `width` ids in turn (swapped with the id there), as recorded first."""
    top = int(np.argmax(row))
    out = [row]
    for m in range(-(-len(row) // width)):
        if m != top // width:
            at = min(m * width + top % width, len(row) - 1)
            r = np.array(row)
            r[[top, at]] = r[[at, top]]
            out.append(r)
    return out


def largest(graph, others):
    """`graph` with every node's largest magnitudes over it and `others`, recordings of the same circuit."""
    for g in others:
        if [(n["op_type"], n["output"]) for n in g["nodes"]] != [(n["op_type"], n["output"]) for n in graph["nodes"]]:
            raise RuntimeError("the recordings are not of one circuit")
        for a, b in zip(graph["nodes"], g["nodes"]):
            for k in MAGNITUDES:
                if k in a or k in b:
                    a[k] = max(a.get(k, 0.0), b.get(k, 0.0))
    return graph


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graph_dir")
    ap.add_argument("--plan", required=True, help="the blocks' plan dir: its runtime and configs")
    ap.add_argument("--logits", required=True)
    ap.add_argument("--pos", type=int, default=1)
    ap.add_argument("--model", default=None)
    a = ap.parse_args(argv)
    from perseus._paths import resolve
    from perseus.impl import fakecap
    from perseus.impl.layout import cutmax_tile_col_of_slot

    from . import env, hf
    from . import weights as W
    from .config import load_configs
    from .model import LlamaModel
    hf.select(a.model)
    plan = resolve(a.plan)
    configs = next(x[len("configs="):].split()[0] for x in open(os.path.join(plan, "PLAN_CMD.txt")) if x.startswith("configs="))
    store, cfgs = W.SafetensorsStore(hf.NAME), load_configs(configs)
    dims = W.llama_dims(store.config)
    over = {**env.plan_runtime(plan, "n32"), "LLAMA_PACKING": "cachemir_complex"}
    for k, v in env.dims_env(dims).items():
        over.setdefault(k, v)
    with open(os.path.join(a.graph_dir, "capture_env.json")) as f:
        theirs = json.load(f)
    # a capture-only switch (no runtime= line names it): the blocks' capture decides
    if theirs["env"].get("CORRECTION_FACTOR"):
        over.setdefault("CORRECTION_FACTOR", theirs["env"]["CORRECTION_FACTOR"])
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    env.export_env(None, chain="n32", **{"CKKS_COMPLEX": "1", **over})
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    fakecap.session_env(env.ENV, {"CKKS_COMPLEX": "1", **over})
    _, inf = fakecap.make_session(dims, set(env.rot_steps(dims)))
    lw = W.LlamaWeights(store, cfgs, configs, dims, "cachemir_complex")
    model = LlamaModel(inf, lw, cfgs, core=fakecap.core, kv_offload=False)
    n = model.n_layers
    # the blocks' capture keeps its own env stamp: this session's must equal it
    from perseus.plan import contract
    ours = contract.capture_contract(inf)
    if ours["env"] != theirs["env"] or ours["session"] != theirs["session"]:
        diff = {k: (theirs["env"].get(k), v) for k, v in ours["env"].items() if theirs["env"].get(k) != v}
        print(f"the capture's session differs: {diff or (theirs['session'], ours['session'])}", file=sys.stderr)
        return 2
    row = np.array(np.load(a.logits, mmap_mode="r")[a.pos], dtype=np.float64)

    def record(row, out):
        """The two stages on one row of logits, into `out`; whether the argmax picks its largest."""
        model.rt.begin_step(a.pos)            # every recording names its values alike
        os.environ.update(FHE_GRAPH_DIR=out, FHE_GRAPH_CAPTURE_TOKEN=str(a.pos))
        lg = np.zeros(-(-model.vocab // (2 * dims.N)) * 2 * dims.N)
        lg[:model.vocab] = row
        t = lg.reshape(-1, dims.N)[:, cutmax_tile_col_of_slot(np.arange(dims.N), dims.hid, dims.N)]
        # the LM head's outputs: complex, degree 2 (the level is the plan's: make_plan.sh enters at the tail's exit)
        tiles = [fakecap.CapCt(t[k] + 1j * t[k + 1], 48, 2) for k in range(0, len(t), 2)]
        z = model.argmax_encrypted(tiles, a.pos)
        zd = model.decode_z(z)
        x = model.feedback(z, a.pos + 1)
        want = lw.embedding(int(np.argmax(row)))
        err = float(np.abs(np.real(model.rt.ops.decrypt_slots_complex(x))[::dims.t][:len(want)] - want).max())
        print(f"[loop] argmax {int(np.argmax(zd))} (exact {int(np.argmax(row))}), one-hot {zd.max():.4f}, embedding error "
              f"{err:.2g} (max |E| {np.abs(want).max():.2g}); blocks {n + 1}, {n + 2} in {out}", flush=True)
        return int(np.argmax(zd)) == int(np.argmax(row))

    first, *moved = winners(row, 2 * dims.N)
    good = record(first, a.graph_dir)
    with tempfile.TemporaryDirectory() as tmp:
        dirs = [os.path.join(tmp, str(i)) for i in range(len(moved))]
        for r, d in zip(moved, dirs):
            good &= record(r, d)
        for b in (n + 1, n + 2):
            f = os.path.join(f"block_{b}", "graph.json")
            g = largest(json.load(open(os.path.join(a.graph_dir, f))), (json.load(open(os.path.join(d, f))) for d in dirs))
            with open(os.path.join(a.graph_dir, f), "w") as out:
                json.dump(g, out)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
