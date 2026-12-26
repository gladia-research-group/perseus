"""GPT-2 generation with encrypted feedback, planned on the device: the prompt rows run teacher-forced through the
decode programs, then per generated token the encrypted CutMax argmax, the feedback embed (the one-hot z through the
LM head's transpose plus the next position's wpe row, refreshed) and the next forward entered from it: the generated
token never leaves the ciphertext domain. The client decrypts the logits and z of every step only to check them.

    .venv/bin/python -m perseus.examples.gpt2.run_generate --prompt 3 --tokens 4

Gate: at every step CutMax's token equals the argmax of the decrypted logits, and the tokens equal greedy decoding
of the plaintext model (numpy GPT-2 on the same weights) from the same prompt.

GPT2_SAMPLER=<head plan> samples by TFHE instead (tfhe_head.Sampler; a plan whose block 13 is that head, e.g.
bootstrap_placements/gpt2_gen_topk with --stc-cache 64): the gate is valid one-hots.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from perseus.runner import token_decode as R
from perseus.runner.env import gpu_busy
from perseus.settings import switch


def greedy_reference(store, ids, n_tokens):
    """Greedy decoding of the plaintext GPT-2 (float64 numpy, exact GELU / softmax / LayerNorm) from `ids`."""
    from perseus.transformer.weights import WPE, WTE

    from .prefill import exact_blocks, plain_logits
    wte, wpe = store.tensor(WTE), store.tensor(WPE)
    n_layers = sum(1 for k in store.names() if k.endswith(".ln_1.weight"))
    ids, out = list(ids), []
    for _ in range(n_tokens):
        x = exact_blocks(store, wte[ids] + wpe[:len(ids)], n_layers)[-1]
        out.append(int(np.argmax(plain_logits(store, x[-1:])[0])))
        ids.append(out[-1])
    return out


def _sampled_ref(smp, lg, pos):
    """The plaintext sample: the Gumbel-max (the sampler's draw at `pos`) over the bucket maxima in the exact set."""
    from types import SimpleNamespace
    from .tfhe_head import VOCAB, _exact_set
    a = smp.args
    lg = lg[:VOCAB]
    exact = _exact_set(SimpleNamespace(mode=smp.mode, k=a.k, minp=a.minp, topp=a.topp), lg)
    bt = smp.head.buckets(lg)
    g = smp.gumbel(pos)
    best = [(lg[t] + g[j], int(t)) for j, t in enumerate(bt) if int(t) in exact]
    return max(best)[1] if best else -1


def prompt_ids(store, rows):
    """The token ids of embedding rows wte[id] + wpe[pos] (the oracle stores rows, not ids)."""
    from perseus.transformer.weights import WPE, WTE
    wte, wpe = store.tensor(WTE), store.tensor(WPE)
    d = wte.shape[1]
    return [int(np.argmin(((wte - (np.asarray(r[:d]) - wpe[p])) ** 2).sum(1))) for p, r in enumerate(rows)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=int, default=3, help="prompt length (the oracle's first rows)")
    ap.add_argument("--tokens", type=int, default=4, help="tokens to generate")
    ap.add_argument("--device", type=int, default=None,
                    help="GPU index (default: the first of CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--plan", default=None, help="decode plan dir with block_0_feedback (default: the decode default)")
    ap.add_argument("--weights", default=switch("WEIGHTS_PATH"))
    ap.add_argument("--configs", default=switch("CONFIGS_PATH"))
    ap.add_argument("--io-dir", default=switch("ALL_BLOCKS_IO_DIR"))
    ap.add_argument("--packing", choices=("cachemir", "cachemir_complex"), default="cachemir_complex")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override one of the port's session env values (env.ENV), repeatable")
    ap.add_argument("--key-layout", choices=("dense", "packed"), default=None, help="default by card: defaults.apply_card")
    ap.add_argument("--pt-rows", type=int, default=28, help="rows per plaintext slot (0 = every prime)")
    ap.add_argument("--stc-cache", type=int, default=8, help="StC-first last-stage cache entries")
    ap.add_argument("--no-graphs", action="store_true", help="replay every block eagerly (exec.use_graphs=0)")
    ap.add_argument("--work-dir", default=None, help="where the reference token's stream and the plan overlay go")
    ap.add_argument("--compile-only", action="store_true", help="record and compile on the CPU, no device")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tfhe-chunk", type=int, default=4096, help="GPT2_SAMPLER: values per TFHE switch pass")
    a = ap.parse_args(argv)
    from perseus.defaults import apply_card, default_plan
    apply_card("gpt2_decode", a)
    a.plan = a.plan or default_plan("gpt2_decode")
    if not a.compile_only:
        busy = gpu_busy(a.device)
        if busy and not a.force:
            print(f"GPU {a.device} has other processes: {busy}; refusing (use --force)", file=sys.stderr)
            return 2

    from perseus import _pc
    from perseus._paths import resolve
    from perseus.impl import config, fakecap
    from perseus.impl.layout import Dims
    from perseus.runner import env
    from perseus.transformer import weights
    from perseus.transformer.generate import GenerateRun, GenRecorder

    from . import oracle_io
    from .model import Gpt2Model
    from .tfhe_head import sampler_env
    over = R.arm(a.plan, a.packing, a.set, a.device)
    if not a.configs:
        a.configs = env.plan_configs(a.plan, "n32", env.CONFIGS_N32)
    smp = sampler_env()                 # GPT2_SAMPLER: the selection stage samples by TFHE
    inf = R.twin(Dims.gpt2(), over, extra=smp.rotations() if smp else ())       # records the op streams
    store = weights.RawStore(a.weights)
    cfgs = config.load_configs(a.configs)
    rmodel = Gpt2Model(inf, store, cfgs, core=fakecap.core, packing=a.packing, kv_offload=False)
    rmodel.sampler = smp
    n = rmodel.n_layers

    # the twin records every position the run reaches with the oracle's rows; only the prompt's are run inputs
    os.environ["ALL_BLOCKS_IO_DIR"] = a.io_dir or ""
    os.environ.setdefault("STEPS_T", "128")
    os.environ["MULTI_T"] = str(a.prompt + a.tokens)
    rows = oracle_io.read_teacher_forced_inputs(oracle_io.RunConfig.from_env())[:a.prompt + a.tokens]
    ids = prompt_ids(store, rows[:a.prompt])
    ref = greedy_reference(store, ids, a.tokens) if smp is None else [-1] * a.tokens
    print(f"[generate] prompt ids {ids}; plaintext greedy {ref}", flush=True)

    cfg = R.run_config(a.plan, graphs=not a.no_graphs)
    work = a.work_dir or os.path.join(switch("PC_WORK_DIR", "/tmp"), f"gen_ref_{os.getpid()}")
    keys = None if a.compile_only else _pc.KeySource.generate([], conj=True, layout=a.key_layout)
    run = GenerateRun(GenRecorder(rmodel, n), resolve(a.plan), cfg, keys, work_dir=work, pt_rows=a.pt_rows,
                      stc_cache=a.stc_cache)
    run.tfhe_chunk = a.tfhe_chunk if smp is not None else 0
    t0 = time.time()
    run.prepare(rows, argmax=True)
    print(f"[generate] compiled {len(run.progs)} programs in {time.time() - t0:.1f}s; refreshes: feedback stage "
          f"{run.progs[run.labels[n + 2]].n_bootstraps}, block_0_feedback {run.progs[run.FB_VARIANT].n_bootstraps} "
          f"(block_0 {run.progs[run.labels[0]].n_bootstraps})", flush=True)
    if a.compile_only:
        return 0
    run.setup(rows, argmax=True)
    dmodel = Gpt2Model(run.fhe, store, cfgs, core=_pc, n_layers=n, packing=a.packing, kv_offload=False)

    t0 = time.time()
    for p in range(a.prompt):
        reg, _ = run.token(p, rows, argmax=True)
    res = []
    for j in range(a.tokens):
        pos = a.prompt - 1 + j
        ts = time.time()
        lg = dmodel.logits([run.ct(reg)])             # decrypting waits for the forward
        th = time.time()
        z = run.argmax(pos)
        zdec = dmodel.decode_z([run.ct(z)])
        head_s = time.time() - th                      # the selection stage (+ z's decryption)
        cm, am = int(np.argmax(zdec)), int(np.argmax(lg))
        r = {"pos": pos, "cutmax": cm, "fhe_argmax": am, "ref": ref[j], "z_mass": float(zdec[cm]),
             "z_off_max": float(np.abs(np.delete(zdec, cm)).max())}
        if smp is not None:             # the sample vs the same Gumbel draw's Gumbel-max over the exact set's buckets
            r["fhe_argmax"] = r["ref"] = _sampled_ref(smp, np.asarray(lg, dtype=np.float64), pos)
            r["ok_onehot"] = r["z_off_max"] < 0.1 and abs(r["z_mass"] - 1) < 0.1
        if j + 1 < a.tokens:
            x = run.feedback(pos)
            reg, _ = run.token(pos + 1, rows, argmax=True, entry=x, variant=run.FB_VARIANT)
        r["step_s"], r["head_s"] = time.time() - ts, head_s
        res.append(r)
        ok = r["cutmax"] == r["fhe_argmax"] == r["ref"]
        print(f"[generate] pos={pos} cutmax={cm} fhe_argmax={am} ref={r['ref']} {'OK' if ok else 'MISS'} "
              f"z_mass={r['z_mass']:.4f} z_off_max={r['z_off_max']:.3e} step={r['step_s']:.2f}s head={head_s:.2f}s", flush=True)
    ok = all(r["cutmax"] == r["fhe_argmax"] == r["ref"] for r in res)
    if smp is not None:                 # sampling: valid one-hots; agreement with the plaintext draw is reported
        ok = all(r["ok_onehot"] for r in res)
        print(f"[generate] {smp.mode} samples == plaintext Gumbel-max on the exact set {sum(r['cutmax'] == r['ref'] for r in res)}"
              f"/{len(res)}; steps median {np.median([r['step_s'] for r in res]):.2f}s"
              f", heads median {np.median([r['head_s'] for r in res]):.2f}s", flush=True)
    print(f"[generate] tokens={[r['cutmax'] for r in res]} ref={ref} wall={time.time() - t0:.0f}s "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    run.close()
    return 0 if ok else 1


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)


if __name__ == "__main__":
    sys.exit(main())
