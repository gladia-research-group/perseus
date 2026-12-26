"""Fill a structure-only ViT capture with the numpy fake's magnitudes (one image):

    .venv/bin/python -m perseus.examples.vit.run_prefill --n 1 --capture graphs/X --structure-only
    .venv/bin/python -m perseus.examples.vit.capture_mags_prefill graphs/X --image logs/vit/img/0.jpg
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from perseus.runner import mags


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("graph_dir")
    ap.add_argument("--image", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    from perseus.runner import env
    mags.export({**env.plan_runtime(a.plan, "n32"), "GPT2_PACKING": "cachemir",
                 **dict(kv.split("=", 1) for kv in a.set)})
    from perseus.impl import config, fake, magtape
    from perseus.impl.layout import Dims
    from . import weights as V
    from .model import VitPrefill
    _, inf = mags.fake_session(Dims.gpt2(), a.graph_dir)
    model = VitPrefill(inf, V.VitStore(), config.load_configs(a.configs), core=fake.core)
    os.environ.setdefault("STEPS_T", "128")
    os.environ["MULTI_T"] = str(V.T)
    model.preload_prefill()
    rows = V.patch_rows(np.load(a.image) if a.image.endswith(".npy") else V.pixels(a.image))
    magtape.fill_dir(a.graph_dir, mags.tape(model, lambda: model.prefill(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
