"""GPT-2 prefill on ``perseus.impl.prefill``: the prompt as complex chunk pairs through the pre-norm blocks of
perseus.transformer, then the last position's encrypted tail (`with_tail`). The plaintext reference in GPT-2's terms."""
from __future__ import annotations

import numpy as np

from perseus.impl import blocked as BL
from perseus.impl.head import centre_lm, final_ln, lm_head
from perseus.impl.prefill import Chunks, decrypt_prompt, encode_prompt
from perseus.settings import switch, switch_on
from perseus.transformer import dense, ref
from perseus.transformer import weights as W
from perseus.transformer.blocks import pre_norm_block
from perseus.transformer.linears import pre_norm_linears
from perseus.transformer.whole_input import WholeInput

from .model import Gpt2Model

# PF_LAST_QUERY=1 (with the tail): the last block computes the last position alone past its K / V (the tail reads
# nothing else)
_LAST_QUERY = switch_on("PF_LAST_QUERY", at_import=True)
EXACT = {"causal": True, "gelu": ref.gelu_tanh}         # transformer.ref's GPT-2


def _layout_blocked():
    return switch("PF_LAYOUT", "") == "blocked"


class Gpt2Prefill(WholeInput, Gpt2Model):
    """Gpt2Model with the prefill block; real linears (the complex payload carries the second chunk)."""

    with_tail = False

    def __init__(self, inf, store, cfgs, **kw):
        kw.setdefault("packing", "cachemir")
        kw.setdefault("kv_offload", False)
        super().__init__(inf, store, cfgs, **kw)
        self._w, self._pairs = {}, {}

    def stage_caches(self, i):
        return None

    def diag_weights(self, b):
        """Block b's fused linears: the blocked layout's, or the dense diagonal (PCMM) ones."""
        if b not in self._w:
            if _layout_blocked():
                self._w[b] = pre_norm_linears(self.store, self.cfgs, b, self.rt.dims, self.blocks, self.gelu_folded,
                                              fold=self.fold[:2])
            else:
                self._w[b] = dense.diag_linears(self, b)
        return self._w[b]

    def prefill_weights(self, b):
        """Block b's linears of the token layout on chunk pairs (PF_LINEAR=pairs)."""
        if b not in self._pairs:
            self._pairs[b] = dense.pair_linears(self, b)
        return self._pairs[b]

    def block_linears(self, b):
        """Block b's linears as the switches ask for."""
        if _layout_blocked() or switch("PF_LINEAR", "pairs") in ("diag", "pcmm"):
            return self.diag_weights(b)
        return self.prefill_weights(b)

    def preload_prefill(self):
        """Build every block's prefill weights before the clock."""
        for b in range(self.n_layers):
            self.block_linears(b)

    def block_forward(self, b, Xs, ch: Chunks):
        w, cfgs = self.block_linears(b), self.cfgs.block(b)
        if _layout_blocked():
            last = ch.T - 1 if _LAST_QUERY and self.with_tail and b == self.n_layers - 1 else None
            Xg = pre_norm_block(self.rt, self.groups(Xs), w, cfgs, ch, self.blocks, last=last)
            return [x for row in Xg for x in row]
        block = dense.diag_block if isinstance(w, dict) else dense.pair_block
        return block(self.rt, Xs, w, cfgs, ch)

    def prefill_stages(self, ch: Chunks):
        return super().prefill_stages(ch) + (self.tail_stages(ch) if self.with_tail else [])

    def tail_stages(self, ch: Chunks, p=None):
        """Prefill-128's encrypted tail as two more stages (with_tail): stage n_layers moves prompt position p (default
        the last) out of the blocked layout into the decode's (blocked.token_of), then ln_f and the LM head as the
        decode's tail runs them; stage n_layers + 1 is the decode's CutMax on those tiles."""
        p = ch.T - 1 if p is None else p
        B, n = self.blocks, self.n_layers

        def tail(Xs):
            cap = self.enter_stage(n, p)
            with self.rt.step("tail"):
                x = BL.token_of(self.rt, self.groups(Xs), ch, B, p)
                h = final_ln(self.rt, x, self.cfgs.ln_f, self.lnf_params(), p, self.lmhead_cap)
                tiles = lm_head(self.rt, h, self.lm_tiles_paired())
            self.exit_stage(n, cap)
            self.tail_tiles = tiles               # the logits, read before CutMax (the quality check)
            return tiles

        return [("tail", None, tail), ("cutmax", None, lambda tiles: self.argmax_encrypted(tiles, p))]

    def lm_tiles_paired(self):
        """The decode's paired complex LM-head tile (cachemir_complex) whatever this model's packing: the tail's
        CutMax then runs on one tile, as the decode's does."""
        if getattr(self, "_lm_paired", None) is None:
            Wlm = W.lm_head_matrix(self.store, self.cfgs.ln_f, self.rt.dims, self.vocab, self.fold[2])
            Wlm = centre_lm(Wlm, self.vocab) if self.lm_centre() else Wlm
            self._lm_paired = W.lm_head_tiles(Wlm, self.rt.dims, self.vocab, self.W_tile, paired=True)
        return self._lm_paired

    def prefill(self, rows, on_block=None):
        """Embedding rows (T, 768) -> the dense residual stream after the last block."""
        blk = _layout_blocked()
        ch = Chunks(len(rows), self.blocks.t if blk else self.rt.dims.t)
        encode = (lambda: self.encode_blocked(rows, ch)) if blk else (lambda: encode_prompt(self.rt, rows, ch))
        Xs, rec = self.run_blocks(encode, ch, on_block)
        return Xs, ch, rec

    def hidden(self, Xs, ch):
        if _layout_blocked():
            return self.decrypt_blocked(Xs, ch)
        return decrypt_prompt(self.rt, Xs, ch, self.rt.dims.dim)


def plain_logits(store, hidden):
    """ln_f + the tied LM head in float64 on decrypted hidden rows (T, 768)."""
    h = ref.layer_norm(np.asarray(hidden, dtype=np.float64), store.tensor(W.LNF + ".weight"),
                       store.tensor(W.LNF + ".bias"))
    return h @ store.tensor(W.WTE).T


def exact_blocks(store, rows, n_layers=12):
    """GPT-2's blocks in float64 on embedding rows (T, 768): the per-block hidden states."""
    return ref.exact_blocks(store, rows, n_layers, **EXACT)


def block0_taps(store, rows, d):
    """Float64 block-0 tap values in the prefill layouts (q / k / v at 1/2, head-interleaved); (T, features) each."""
    v = ref.block_values(store, 0, rows, **EXACT)

    def inter(a):
        out = np.zeros((len(a), d.hid))
        for hh in range(d.H_real):
            for j in range(d.d_head):
                out[:, j * d.H + hh] = a[:, hh * d.d_head + j]
        return out
    return {**{n: 0.5 * inter(v[n]) for n in "qkv"}, "attn": inter(v["attn"]), "res1": v["ln2_in"]}


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)
