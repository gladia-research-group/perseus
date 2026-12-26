"""BERT-base on perseus.impl: transformer.encoder.Encoder in the post-norm order (the export maps
attention.output.LayerNorm to ln_1, output.LayerNorm to ln_2, perseus/export.py), one 128-token page. The client embeds
the tokens; [CLS] (position 0) feeds its classifier."""
from __future__ import annotations

from perseus.transformer.encoder import Encoder


class BertEncoder(Encoder):
    post_norm = True
    paged = False


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)
