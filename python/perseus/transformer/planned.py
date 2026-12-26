"""An encoder's compiled run: runner.planned.EncoderPlannedPrefill on encoder.Encoder. One recorded stream serves every
input of one length: the op stream depends on the number of positions and of real keys only."""
from __future__ import annotations

from perseus.runner.planned import EncoderPlannedPrefill


class EncoderPlanned(EncoderPlannedPrefill):
    """`n_keys`: the real positions of a padded input (default: every row given)."""

    def __init__(self, model, plan_dir, config, keys, *, n_keys=None, **kw):
        super().__init__(model, plan_dir, config, keys, **kw)
        self.n_keys = n_keys

    def _forward(self, rows):
        return self.model.prefill(rows, self.n_keys)

    def _rows_in(self, rows):
        return self.model.pad_rows(rows)

    def linears(self):
        return {**super().linears(), **{lin.name: lin for lin in self.model.extra_linears()}}

    def hidden(self, b=None):
        """(n_keys, dim) rows of block b's output (default: the last), a rescaled residual stream left as carried."""
        return super().hidden(b)[:self.ch.n_keys]
