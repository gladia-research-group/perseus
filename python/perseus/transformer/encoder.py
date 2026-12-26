"""A bidirectional LayerNorm + GELU transformer over a whole input (BERT, ViT, Whisper's encoder): the encrypted rows
through the blocks of blocks.py in one pass, every query over the input's real positions.

A model subclasses `Encoder` and gives its description: `post_norm`, `paged`, `residual`, and, when the server embeds
the input, `embed` with its `extra_linears`. The plaintext forward records on the CPU twin; planned.EncoderPlanned runs
it compiled."""
from __future__ import annotations

import numpy as np

from perseus.impl import blocked as BL
from perseus.impl.driver import ImplModel
from perseus.impl.prefill import Chunks
from perseus.settings import switch, switch_on

from .blocks import post_norm_block, pre_norm_block, rescale
from .linears import post_norm_linears, pre_norm_linears
from .whole_input import WholeInput

# PF_LAST_QUERY=1 (blocked attention): the last block computes position 0 ([CLS]) alone past its K / V (the head reads
# nothing else)
_LAST_QUERY = switch_on("PF_LAST_QUERY", at_import=True)
PAGE = 128                  # tokens of a CCMM attention page


def pad_to_page(rows):
    """The rows padded to whole pages with copies of the last ones (their keys masked), so no ciphertext slice is
    identically zero (a zero-magnitude value is not refreshable by the planner)."""
    n = len(rows)
    full = -(-n // PAGE) * PAGE
    return np.vstack([rows, rows[n - (full - n):]]) if full > n else rows


class Encoder(WholeInput, ImplModel):
    post_norm = False       # BERT's order (blocks.py)
    paged = True            # inputs of any length, padded to whole pages (VIT_PAD=0: not), CCMM attention over two pages
    residual = None         # gains (dim,) the residual stream is carried times; each LayerNorm undoes them
    tap = None              # diagnostic: tap(name, float rows) at block `tap_block`'s hidden-width points
    tap_block = 0
    dbg_embed = None        # diagnostic: dbg_embed(float rows) after `embed`

    def __init__(self, inf, store, cfgs, *, core=None, n_layers=None, profile=False):
        super().__init__(inf, core=core, profile=profile, kv_offload=False)
        self.store, self.cfgs = store, cfgs
        self.n_layers = int(n_layers if n_layers is not None else cfgs.model.n_layers)
        self._w = {}

    # ── weights ──
    def diag_weights(self, b):
        """Block b's linears (linears.py)."""
        if b not in self._w:
            args = (self.store, self.cfgs, b, self.rt.dims, self.blocks, self.gelu_folded)
            if self.post_norm:
                self._w[b] = post_norm_linears(*args)
            else:
                r = None
                if self.residual is not None:
                    r = np.ones(self.rt.dims.hid)
                    r[:self.rt.dims.dim] = self.residual
                self._w[b] = pre_norm_linears(*args, residual=r)
        return self._w[b]

    def extra_linears(self):
        """The PCMM linears outside the transformer blocks (`embed`'s, a head's)."""
        return []

    def preload_prefill(self):
        """Build every weight before the clock."""
        self.extra_linears()
        for b in range(self.n_layers):
            self.diag_weights(b)

    # ── the forward ──
    def embed(self, Xg, ch: Chunks):
        """Block 0's input from the encrypted rows Xg[g][k] (the default: the client embeds)."""
        return Xg

    def unscale(self, h):
        """Decrypted residual rows -> the model's."""
        return h if self.residual is None else np.asarray(h) / self.residual

    def _norm_input(self, Xg):
        return Xg if self.residual is None else rescale(self.rt, Xg, self.blocks, 1.0 / self.residual, "vit.unscale")

    def _attention(self, b):
        """Block b's CCMM attention (PF_ATTN=ccmm), else None: blocked."""
        if switch("PF_ATTN", "") != "ccmm":
            return None
        from perseus.impl import ccmm_mha, ccmm_mha_paged
        mod = ccmm_mha_paged if self.paged else ccmm_mha
        return lambda rt, Q, K, V, sm, ch: mod.attention(rt, Q, K, V, sm, ch, layer=b, h_real=self.blocks.d.H_real)

    def _tap(self, b, ch):
        if self.tap is None or b != self.tap_block:
            return None

        def see(name, Xg):
            h = BL.decrypt_blocked(self.rt, Xg, ch, self.blocks, self.rt.dims.dim)
            self.tap(name, self.unscale(h) if name in ("attn_out", "mlp_out") else h)
        return see

    def _block(self, b, Xg, ch):
        kw = {"attention": self._attention(b), "last": 0 if _LAST_QUERY and b == self.n_layers - 1 else None}
        args = (self.rt, Xg, self.diag_weights(b), self.cfgs.block(b), ch, self.blocks)
        if self.post_norm:
            return post_norm_block(*args, site=(f"bert.ln1.{b}", f"bert.ln2.{b}"), **kw)
        return pre_norm_block(*args, norm_input=self._norm_input, tap=self._tap(b, ch), **kw)

    def block_forward(self, b, Xs, ch: Chunks):
        Xg = self.groups(Xs)
        if b == 0:
            with self.rt.step("embed"):
                Xg = self.embed(Xg, ch)
            if self.dbg_embed is not None:
                self.dbg_embed(self.unscale(BL.decrypt_blocked(self.rt, Xg, ch, self.blocks, self.rt.dims.dim)))
        return [x for row in self._block(b, Xg, ch) for x in row]

    def pad_rows(self, rows):
        rows = np.asarray(rows, dtype=np.float64)
        return pad_to_page(rows) if self.paged and switch_on("VIT_PAD", "1") else rows

    def prefill(self, rows, n_keys=None, on_block=None):
        """The input rows (T, width), the first `n_keys` of them real (default: all) -> (the last stage's ciphertexts,
        the chunks, the timing record)."""
        n = len(rows) if n_keys is None else int(n_keys)
        rows = self.pad_rows(rows)
        ch = self.last_ch = Chunks(len(rows), self.blocks.t, bidir=True, keys=n)
        Xs, rec = self.run_blocks(lambda: self.encode_blocked(rows, ch), ch, on_block)
        return Xs, ch, rec

    def hidden(self, Xs, ch):
        """(n_keys, dim) decrypted rows of a block's output (carried rescaled when `residual` is set)."""
        return self.decrypt_blocked(Xs, ch)[:ch.n_keys]
