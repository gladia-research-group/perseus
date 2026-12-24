"""ResNet-18 on the impl driver: examples/resnet's `ResnetImpl` with the input encrypted at a chosen level (the stem
conv's plaintexts are encoded at its input level: a deep input keeps them small) and, for the streamed convs
(mconv.StreamBank), the CPU twin's fused sums recorded as streamed rows; `Resnet18Planned` serves those rows."""
from __future__ import annotations

import time

import numpy as np

from perseus.settings import switch

from perseus.examples.resnet.impl import ResnetImpl, ResnetPlanned


class Resnet18Impl(ResnetImpl):
    input_level = None

    def __init__(self, inf, net, **kw):
        super().__init__(inf, net, **kw)
        if getattr(net, "bank", None) is not None:
            from perseus.impl.stream import stream_sum_recorder
            self.inf.mult_coeff_sum = stream_sum_recorder(self.inf)

    def encode(self, img):
        ops = self.rt.ops
        out = []
        for v in self.net.encode(img):
            zero = ops.core.encode_token_input(ops.inf, np.zeros(self.rt.dims.dim))
            if self.input_level is not None:
                ops.level_drop(zero, self.input_level)
            out.append(ops.add_pt(zero, v))
        return out


class Resnet18Planned(ResnetPlanned):
    """ResnetPlanned with the streamed convs' rows (Session(streams=...), one weight frame: the one block's rows stay
    in it after the first image)."""

    @property
    def bank(self):
        return getattr(self.model.net, "bank", None)

    def session_kw(self):
        kw = super().session_kw()
        if self.bank is not None:
            kw.update(streams=self.bank.counts(), stream_frames=1)
        return kw

    def after_setup(self):
        super().after_setup()
        if self.bank is None:
            return
        import os
        path = switch("R18_TAG_CACHE")
        if path and not os.path.exists(path):
            self.bank.save_tags(path)
        t0, nb = time.time(), 0
        for name in self.bank.counts():
            rows = self.bank.coeff_rows(name)
            nb += rows.nbytes
            self.sess.stream_weights(name, rows)
            del rows
        self.sess.stream_order([self.progs[lab] for lab in self.labels])
        self.log(f"[resnet18] streamed rows {nb / 2 ** 30:.2f} GiB ({sum(self.bank.counts().values())} rows, "
                 f"{len(self.bank.counts())} convs) pinned in {time.time() - t0:.1f}s")
