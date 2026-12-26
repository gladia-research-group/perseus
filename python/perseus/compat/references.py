"""BERT's and ViT's float64 helpers under their earlier names (perseus/compat). No model code is imported here: it reads
its PF_* switches when it is."""
from __future__ import annotations

import numpy as np

from perseus.examples.vit import weights as V
from perseus.transformer import ref


def unscale(rows):
    """Decrypted residual rows (VIT_MASSIVE scaled) -> the model's."""
    return np.asarray(rows) / V.residual_scale(np.asarray(rows).shape[1])


def block0_taps(store, x, b=0):
    """weights.block_taps with the GELU's input `u`."""
    out = V.block_taps(store, x, b)
    out["u"] = ref.block_values(store, b, x, **V._ref_args(store))["gelu_in"]
    return out
