"""Fill a structure-only GPT-2 prefill capture with the numpy fake's magnitudes:

    .venv/bin/python -m perseus.examples.gpt2.run_prefill --tokens 64 --capture graphs/X --structure-only
    .venv/bin/python -m perseus.examples.gpt2.capture_mags_prefill graphs/X --tokens 64
"""
from __future__ import annotations

import argparse
import os
import sys

from perseus.runner import mags
from perseus.settings import switch


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("graph_dir")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--weights", default=switch("WEIGHTS_PATH"))
    ap.add_argument("--configs", default="configs/model/approximation/gpt2_base_n32_thor/configs.json")
    ap.add_argument("--plan", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--check", default=None)
    a = ap.parse_args(argv)
    from perseus.runner import env
    mags.export({**env.plan_runtime(a.plan, "n32"), "GPT2_PACKING": "cachemir",
                 **dict(kv.split("=", 1) for kv in a.set)})
    import numpy as np

    from perseus.impl import config, fake, magtape
    from perseus.impl.layout import Dims
    from perseus.transformer import weights

    from . import oracle_io
    from .prefill import Gpt2Prefill
    _, inf = mags.fake_session(Dims.gpt2(), a.graph_dir)
    model = Gpt2Prefill(inf, weights.RawStore(a.weights), config.load_configs(a.configs), core=fake.core)
    os.environ.setdefault("STEPS_T", "128")
    os.environ["MULTI_T"] = str(a.tokens)
    rows = np.asarray(oracle_io.read_teacher_forced_inputs(oracle_io.RunConfig.from_env())[:a.tokens])
    done = magtape.fill_dir(a.graph_dir, mags.tape(model, lambda: model.prefill(rows)), ".filled" if a.check else "")
    if a.check:
        for b in done:
            print(f"[mags] block {b} vs {a.check}:", magtape.compare(
                os.path.join(a.check, f"block_{b}", "graph.json"),
                os.path.join(a.graph_dir, f"block_{b}", "graph.json.filled")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
