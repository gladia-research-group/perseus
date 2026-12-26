"""examples.bert.model / .planned as they were: the block functions, and the model whose residual stream is the nested
rows Xs[g][k]. On the code of perseus.transformer."""
from __future__ import annotations

import functools

import numpy as np

from perseus.examples.bert.model import BertEncoder
from perseus.impl import blocked as BL
from perseus.impl.pcmm import run as pcmm_run  # noqa: F401
from perseus.impl.prefill import Chunks
from perseus.runner.planned import EncoderPlannedPrefill
from perseus.settings import switch
from perseus.transformer.blocks import post_norm_block
from perseus.transformer.planned import EncoderPlanned
from perseus.transformer.report import tapped


def affine_blocked(rt, Xs, gamma, beta, ch: Chunks, B, site):
    """LN output rows: gamma / 2 x (the norm's 2 n / descale, gamma descaled) + beta on the filled lanes."""
    g = np.zeros(B.d.hid)
    g[:len(gamma)] = gamma
    out = []
    for gi, row in enumerate(Xs):
        r = []
        for k, x in enumerate(row):
            if B.real(k) == 0:
                r.append(x)
                continue
            gk = g[k * B.nch:(k + 1) * B.nch]
            y = rt.mult_mask(x, (site + ".g", k), lambda gk=gk: np.repeat(0.5 * gk, B.t))
            r.append(BL.shift_blocked(rt, y, beta, ch, gi, k, B, 1.0))
        out.append(r)
    return out


def bert_block(rt, Xs, w, cfgs, ch: Chunks, B, b: int, last=None):
    """`last`: the only position the block's output must hold (blocked.attention_last)."""
    attention = None
    if switch("PF_ATTN", "") == "ccmm":
        from perseus.impl import ccmm_mha
        attention = functools.partial(ccmm_mha.attention, layer=b, h_real=B.d.H_real)
    return post_norm_block(rt, Xs, w, cfgs, ch, B, site=(f"bert.ln1.{b}", f"bert.ln2.{b}"), attention=attention,
                           last=last)


def _flat(Xs):
    return [x for row in Xs for x in row]


class BertPrefill(BertEncoder):
    """BertEncoder with the earlier methods beside its own (`prefill`, on flat lists)."""

    def weights(self, b):
        return super().diag_weights(b)

    def diag_weights(self, b):
        return self.weights(b)

    def preload(self):
        self.preload_prefill()

    def stages(self, ch: Chunks):
        """`prefill_stages` on nested rows."""
        def nested(fn):
            return lambda Xs: self.groups(fn(_flat(Xs)))
        return [(lab, None, nested(fn)) for lab, _pre, fn in self.prefill_stages(ch)]

    def encode(self, rows, n_keys):
        """The embedded rows (T, 768; the client's embeddings + LayerNorm) as the blocked prompt."""
        ch = Chunks(len(rows), self.blocks.t, bidir=True, keys=int(n_keys))
        return BL.encode_blocked(self.rt, rows, ch, self.blocks), ch

    def forward(self, rows, n_keys, on_block=None):
        Xs, ch = self.encode(rows, n_keys)
        self.start()
        self.token_begin(0)
        st = self.stages(ch)
        if on_block is not None:
            st = [(lab, pre, tapped(fn, b, on_block)) for b, (lab, pre, fn) in enumerate(st)]
        Xs = self.run_stages(Xs, 0, st)
        return Xs, ch, self.token_end(0)

    def hidden(self, Xs, ch):
        """Nested rows: all T positions; `prefill`'s flat list: the real ones."""
        if Xs and isinstance(Xs[0], (list, tuple)):
            return self.decrypt_blocked(_flat(Xs), ch)
        return super().hidden(Xs, ch)


class BertPlannedPrefill(EncoderPlanned):
    """BERT-base: `n_keys` real tokens (the rest [PAD], masked as keys) fix the recorded stream."""

    def __init__(self, model, plan_dir, config, keys, *, n_keys, **kw):
        super().__init__(model, plan_dir, config, keys, n_keys=int(n_keys), **kw)

    def hidden(self, b=None):
        """All T rows of block b's output, the padding's too."""
        return EncoderPlannedPrefill.hidden(self, b)
