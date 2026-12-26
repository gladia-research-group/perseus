"""ViT-B/16 on perseus.impl: transformer.encoder.Encoder whose block 0 opens with the patch embedding. The client
encrypts the patch pixels (CLS row zero); the server embeds them by one PCMM plus the per-token offsets (CLS, position
embeddings, conv bias) as plaintext. The [CLS] row feeds the client's classifier."""
from __future__ import annotations

from perseus.impl.pcmm import run as pcmm_run
from perseus.impl.prefill import Chunks
from perseus.transformer.blocks import add_rows
from perseus.transformer.encoder import Encoder
from perseus.transformer.linears import pcmm
from perseus.transformer.weights import pad_matrix

from . import weights as V


class VitPrefill(Encoder):
    residual = V.residual_scale() if V.MASSIVE else None

    def embed_weights(self):
        """(the patch embedding PCMM, the rows added after it), carried times the residual gains."""
        if not hasattr(self, "_emb"):
            d = self.rt.dims
            r = V.residual_scale(d.dim)
            self._emb = (pcmm("emb", pad_matrix(V.patch_matrix(self.store) * r, d.hid, d.hid), self.blocks, 1.0),
                         V.embed_offsets(self.store) * r)
        return self._emb

    def extra_linears(self):
        return [self.embed_weights()[0]]

    def embed(self, Xg, ch: Chunks):
        lin, offsets = self.embed_weights()
        return add_rows(self.rt, [pcmm_run(self.rt, x, lin) for x in Xg], offsets, ch, self.blocks, "vit.emb")
