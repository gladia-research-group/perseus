"""BERT-base planned: runner.planned.EncoderPlannedPrefill on its model (model.py)."""
from __future__ import annotations

from perseus.runner.planned import EncoderPlannedPrefill


class BertPlannedPrefill(EncoderPlannedPrefill):
    """BERT-base: `n_keys` real tokens (the rest [PAD], masked as keys) fix the recorded stream."""
    _stages_attr = "stages"

    def __init__(self, model, plan_dir, config, keys, *, n_keys, **kw):
        super().__init__(model, plan_dir, config, keys, **kw)
        self.n_keys = int(n_keys)

    def _forward(self, rows):
        return self.model.forward(rows, self.n_keys)

    def linears(self):
        from perseus.impl.pcmm import PcmmLinear
        out = {}
        for b in range(self.n_layers):
            for lin in self.model.weights(b).values():
                if isinstance(lin, PcmmLinear):
                    out[lin.name] = lin
        return out
