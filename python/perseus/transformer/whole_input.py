"""The forward of a model over a whole input, one stage a block: what the encoder (encoder.py) and GPT-2's prefill share."""
from __future__ import annotations

from perseus.impl import blocked as BL
from perseus.impl.prefill import evict_block_masks, name_inputs
from perseus.settings import switch

from .report import tapped


class WholeInput:
    """Mixed into an ImplModel. A model gives `block_forward(b, Xs, ch)`, block b on the residual stream's flat list of
    ciphertexts, and `diag_weights(b)`, its linears."""

    @property
    def blocks(self):
        return BL.Blocks(self.rt.dims, int(switch("PF_NCH", "512")))

    def groups(self, Xs):
        """A stage's flat ciphertexts as the blocks' rows Xg[g][k]."""
        K = self.blocks.K
        return [Xs[g * K:(g + 1) * K] for g in range(len(Xs) // K)]

    def gelu_folded(self, ge):
        """GELU_FOLD carries this approximation's 1 / xmax in the linear before it."""
        return bool(self.rt.ops.gelu_fold) and ge.method in ("thor_composite", "chebyshev")

    def prefill_stages(self, ch):
        def block_fn(b):
            def compute(Xs):
                cap = self.enter_stage(b, 0)
                name_inputs(self.inf, Xs)
                with self.rt.step(f"blk{b}"):
                    Xs = self.block_forward(b, Xs, ch)
                self.exit_stage(b, cap)
                evict_block_masks(self.rt)
                return Xs
            return compute
        return [(f"blk{b}", f"b{b}.", block_fn(b)) for b in range(self.n_layers)]

    def run_blocks(self, encode, ch, on_block=None):
        """`encode()`'s ciphertexts through the stages, `on_block(b, its output, its seconds)` after each: (the last
        stage's output, the timing record)."""
        self.start()
        self.token_begin(0)
        Xs = encode()
        stages = self.prefill_stages(ch)
        if on_block is not None:
            stages = [(lab, pre, tapped(fn, b, on_block)) for b, (lab, pre, fn) in enumerate(stages)]
        Xs = self.run_stages(Xs, 0, stages)
        return Xs, self.token_end(0)

    def encode_blocked(self, rows, ch):
        return [x for row in BL.encode_blocked(self.rt, rows, ch, self.blocks) for x in row]

    def decrypt_blocked(self, Xs, ch):
        return BL.decrypt_blocked(self.rt, self.groups(Xs), ch, self.blocks, self.rt.dims.dim)
