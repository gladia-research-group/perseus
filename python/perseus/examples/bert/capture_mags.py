"""Fill a structure-only BERT capture with the numpy fake's magnitudes (the 128-token text):

    .venv/bin/python -m perseus.examples.bert.run_bert --capture graphs/X --structure-only
    .venv/bin/python -m perseus.examples.bert.capture_mags graphs/X
"""
from __future__ import annotations

import argparse
import sys

from perseus.runner import mags


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("graph_dir")
    ap.add_argument("--configs", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    from .run_bert import ARM, CONFIGS
    mags.export({**ARM, "GPT2_PACKING": "cachemir", **dict(kv.split("=", 1) for kv in a.set)})
    from perseus.impl import config, fake, magtape
    from perseus.impl.layout import Dims
    from . import data as D
    from .model import BertEncoder
    _, inf = mags.fake_session(Dims.gpt2(), a.graph_dir)
    model = BertEncoder(inf, D.store(), config.load_configs(a.configs or CONFIGS), core=fake.core)
    ids, n = D.text128()
    magtape.fill_dir(a.graph_dir, mags.tape(model, lambda: model.prefill(D.embed(ids), n)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
