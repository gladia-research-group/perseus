"""Fill a magnitude-suppressed GPT-2 capture with the numpy fake's exact magnitudes (perseus/impl/magtape.py):
the device capture records the structure only, the fake runs the same kernels on the same oracle rows.

    .venv/bin/python -m perseus.examples.gpt2.run_decode --tokens 1 --capture graphs/X --structure-only
    .venv/bin/python -m perseus.examples.gpt2.capture_mags graphs/X [--argmax]

The env is env.ENV plus the plan runtime and the same --set overrides. `--check REF_DIR` compares with a capture
that carries the device's own magnitudes. `--argmax --rows R.npy` sizes CutMax (block 13) as the per-node max over
logit rows (graphs/gpt2_decode/cutmax_rows.json, scripts/utils/cutmax_rows.py); `--blocks 13` writes that block.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from perseus.runner import mags
from perseus.settings import switch


def fake_model(store_path, configs_path, packing):
    """The GPT-2 port on the numpy fake at full size: (model, fhe, inf)."""
    from perseus.impl import config, fake
    from perseus.impl.layout import Dims
    from perseus.transformer import weights

    from .model import Gpt2Model
    fhe, inf = mags.fake_session(Dims.gpt2())
    model = Gpt2Model(inf, weights.RawStore(store_path), config.load_configs(configs_path), core=fake.core,
                      packing=packing, kv_offload=False)
    return model, fhe, inf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graph_dir")
    ap.add_argument("--packing", choices=("cachemir", "cachemir_complex"), default="cachemir_complex")
    ap.add_argument("--argmax", action="store_true", help="also tape CutMax (block 13), as run_decode --argmax")
    ap.add_argument("--weights", default=switch("WEIGHTS_PATH"))
    ap.add_argument("--configs", default=switch("CONFIGS_PATH"))
    ap.add_argument("--plan", default=None, help="the plan dir whose runtime the device capture ran under, if any")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--pos", type=int, default=0, help="the captured position (FHE_GRAPH_CAPTURE_TOKEN)")
    ap.add_argument("--check", default=None, help="a capture with device magnitudes to compare against")
    ap.add_argument("--rows", nargs="+", default=[], metavar="NPY",
                    help="with --argmax: logit rows [N, vocab] whose CutMax also runs; block 13 takes the per-node max")
    ap.add_argument("--blocks", default=None, help="comma-separated stages to write (default: every taped stage)")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--keep-differing", action="store_true",
                    help="a step whose op list differs at this position keeps the capture's statistics (position 1's "
                         "K / V push)")
    a = ap.parse_args(argv)
    from perseus.runner import env
    mags.export({**env.plan_runtime(a.plan, "n32"), "GPT2_PACKING": a.packing,
                 **dict(kv.split("=", 1) for kv in a.set)})
    if not a.configs:
        a.configs = env.plan_configs(a.plan, "n32", env.CONFIGS_N32)
    from perseus.impl import magtape

    from . import oracle_io
    model, _fhe, inf = fake_model(a.weights, a.configs, a.packing)
    if a.argmax:
        mags.ladder_keys(inf)
    os.environ.setdefault("STEPS_T", "128")
    os.environ["MULTI_T"] = str(a.pos + 1)
    rows = oracle_io.read_teacher_forced_inputs(oracle_io.RunConfig.from_env())[:a.pos + 1]
    tapes, meta = mags.tape_decode(model, rows, a.pos, argmax=a.argmax)
    if a.argmax and a.rows:
        recs = []
        for path in a.rows:
            t0 = time.time()
            got = mags.cutmax_rows(model, tapes, meta, a.pos, path, a.procs)
            print(f"[mags] {path}: {len(got)} CutMax rows, {time.time() - t0:.0f}s", flush=True)
            recs += got
        tapes[model.n_layers + 1] = magtape.merge_max(recs)
    if a.blocks:
        tapes = {b: r for b, r in tapes.items() if b in {int(x) for x in a.blocks.split(",")}}
    done = magtape.fill_dir(a.graph_dir, tapes, ".filled" if a.check else "", keep_differing=a.keep_differing)
    if a.check:
        for b in done:
            print(f"[mags] block {b} vs {a.check} (median, p99, max rel diff):",
                  magtape.compare(os.path.join(a.check, f"block_{b}", "graph.json"),
                                  os.path.join(a.graph_dir, f"block_{b}", "graph.json.filled")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
