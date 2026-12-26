"""examples.vit.prefill / .planned as they were: the block, and the model as a Gpt2Prefill, with its arguments and its
decode half beside the encoder's forward. On the code of perseus.transformer."""
from __future__ import annotations

import functools

from perseus.examples.gpt2.prefill import Gpt2Prefill
from perseus.examples.vit import model as M
from perseus.examples.vit import weights as V
from perseus.impl import blocked as BL
from perseus.impl.pcmm import run as pcmm_run
from perseus.impl.prefill import Chunks
from perseus.settings import switch
from perseus.transformer.blocks import add_rows, pre_norm_block, rescale
from perseus.transformer.planned import EncoderPlanned as VitPlannedPrefill  # noqa: F401
from perseus.transformer.whole_input import WholeInput

from .references import unscale


def unscale_blocked(rt, Xg, B, site="vit.unscale"):
    """Xg times 1 / residual_scale per channel (VIT_MASSIVE): the LayerNorm's true input."""
    return rescale(rt, Xg, B, 1.0 / V.residual_scale(B.d.dim), site) if V.MASSIVE else Xg


def vit_block(rt, Xs, w, cfgs, ch: Chunks, B, tap=None, layer=0, last=None):
    """The pre-norm block with the VIT_MASSIVE unscale at both LayerNorm inputs; tap(name, decrypted rows) at the
    hidden-width points. `last`: the only position the block's output must hold."""
    attention = see = None
    if switch("PF_ATTN", "") == "ccmm":
        from perseus.impl import ccmm_mha_paged
        attention = functools.partial(ccmm_mha_paged.attention, layer=layer, h_real=B.d.H_real)
    if tap:
        def see(name, Xg):
            h = BL.decrypt_blocked(rt, Xg, ch, B, rt.dims.dim)
            tap(name, unscale(h) if name in ("attn_out", "mlp_out") else h)
    return pre_norm_block(rt, Xs, w, cfgs, ch, B, attention=attention, last=last,
                          norm_input=lambda Xg: unscale_blocked(rt, Xg, B), tap=see)


class VitPrefill(M.VitPrefill, Gpt2Prefill):
    """`embed_weights` returns the patch PCMM alone; `prefill` takes `on_block` before `n_keys` (either order works)."""
    residual = property(lambda self: V.residual_scale(self.rt.dims.dim) if V.MASSIVE else None)
    prefill_stages = WholeInput.prefill_stages      # the blocks alone, whatever `with_tail`

    def __init__(self, inf, store, cfgs, **kw):
        Gpt2Prefill.__init__(self, inf, store, cfgs, **kw)

    def embed_weights(self):
        return super().embed_weights()[0]

    def extra_linears(self):
        return [self.embed_weights()]

    def embed(self, Xg, ch: Chunks):
        Xg = [pcmm_run(self.rt, x, self.embed_weights()) for x in Xg]
        return add_rows(self.rt, Xg, super().embed_weights()[1], ch, self.blocks, "vit.emb")

    def prefill(self, rows, on_block=None, n_keys=None):
        if on_block is not None and not callable(on_block):
            on_block, n_keys = n_keys, on_block
        return super().prefill(rows, n_keys, on_block)
