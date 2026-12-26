"""The block functions examples.gpt2.prefill held, on perseus.transformer's."""
from __future__ import annotations

from perseus.impl.pcmm import run as pcmm_run  # noqa: F401
from perseus.transformer.blocks import pre_norm_block
from perseus.transformer.dense import diag_block as prefill_block_diag, pair_block as prefill_block  # noqa: F401


def prefill_block_blocked(rt, Xs, w, cfgs, ch, B, last=None):
    """prefill_block_diag on the channel-blocked layout. `last`: the only position the block's output must hold."""
    return pre_norm_block(rt, Xs, w, cfgs, ch, B, last=last)
