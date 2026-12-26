"""The transformer's linears: `Lin`, a weight on the blocked layouts, and `Pcmms`, which encodes each once
(impl.pcmm.PcmmLinear) and applies it per chunk pair."""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from perseus.settings import switch, switch_on

from .hidden import BLOCKS, FOLD, Folded, Rows, fold_out_cols, fold_weight, group, n_folded
from .layout import N, NCH

# SANA_PREDIV_FOLD=1: a pre-divided linear (stamp w_scale 2^shift above 2^20) costs its inputs a level: they must come
# in one level above the StC-first entry so the runtime can lower their scale by the stamp over 2^20. The same is had
# for free by feeding it x / 2^s (s = log2 stamp - 20) from a plaintext product its producer already has, and reading
# the same integer planes at w_scale / 2^s: the stamp is then 2^20, nothing is pre-divided, and the input may sit at
# the entry itself. For the linears named here (their producers: the reciprocals' unpack mask, the gate's series)
PREDIV_FOLD = tuple(x for x in switch("SANA_PREDIV_FOLD", "", at_import=True).split(",") if x and x != "0")


@dataclasses.dataclass
class Lin:
    """y = (in_scale x) W + b on the padded blocked layouts: W (n_in nch, n_out nch), b (n_out nch,); nch: the
    layout's channels per block (N / nch token lanes: NCH for SANA's, the Gemma layout's GNCH)."""
    name: str
    W: np.ndarray
    b: np.ndarray
    in_scale: float = 1.0
    nch: int = NCH

    @property
    def n_in(self): return self.W.shape[0] // self.nch
    @property
    def n_out(self): return self.W.shape[1] // self.nch


class Pcmms:
    """Lin -> PcmmLinear (encoded once, on its layout's N / lin.nch token lanes), applied per chunk pair with the
    bias."""

    def __init__(self):
        self._enc = {}
        self._meta = {}

    def weights(self, lin: Lin):
        """lin's weights as encoded: W in_scale, the rows a pre-divided producer hands it scaled back up
        (lin.row_div: [(row slice, the linear whose in_div that producer applies)], SANA_ATTN_MERGE's qx reading the
        attention output divided for the merged out)."""
        W = lin.W * lin.in_scale
        for rows, other in getattr(lin, "row_div", None) or ():
            W = W.copy()
            W[rows] *= self.in_div(other)
        return W

    def get(self, lin: Lin):
        from perseus.impl.pcmm import PcmmLinear, band_shift
        if lin.name not in self._enc:
            p = PcmmLinear.encode(self.weights(lin), N // lin.nch, 1.0, lin.b,
                                  shift=band_shift(lin.name), name=lin.name)
            # the StC-first input's factors are set for a stamp w_scale 2^shift of 2^20, and only a band shift above 1
            # is pre-divided down to it (pc-gpu matmul::pcmm::prediv_log2, planner.pcmm_prediv_caps): a larger stamp at
            # shift <= 1 (24-bit weights on a small |y|: ff_in) came out 2.7% wrong, so it takes shift 2
            # PF_PREDIV_SHIFT_FIX=1 (set by the shipped plans)
            if (switch_on("PF_PREDIV_SHIFT_FIX") and p.shift <= 1
                    and round(math.log2(p.w_scale * 2.0 ** p.shift)) > 20):
                p.shift = 2
            s = self._prediv(lin.name, p.w_scale, p.shift)         # its producer hands it x / 2^s (in_div)
            if s is not None:
                p.w_scale /= 2.0 ** s
                p.in_div = 2.0 ** s
            self._enc[lin.name] = p
        return self._enc[lin.name]

    @staticmethod
    def _prediv(name, w_scale, shift):
        """log2 of what a linear named in SANA_PREDIV_FOLD has its input divided by; None for the others."""
        if name.rsplit(".", 1)[-1] in PREDIV_FOLD:
            return max(0, round(math.log2(w_scale * 2.0 ** shift)) - 20)

    def in_div(self, lin: Lin):
        """What lin's producer divides its input by (SANA_PREDIV_FOLD; 1: nothing)."""
        if FOLD:
            return self.meta(lin)[2]
        return getattr(self.get(lin), "in_div", 1.0)

    def meta(self, lin: Lin):
        """(weight scale, shift, in_div) that `get` gives the unsplit linear, without encoding it: the parts of a
        linear split by the hidden fold share them (one stamp, one band, one pre-division)."""
        from perseus.impl.pcmm import band_shift, weight_bits
        if lin.name not in self._meta:
            wbits = weight_bits()
            nb = (wbits + 7) // 8
            top = min(2 ** (wbits - 1) - 1, 127 * (256 ** nb - 1) // 255)
            ws = 2.0 ** math.floor(math.log2(top / np.abs(self.weights(lin)).max()))
            shift = band_shift(lin.name)
            if (switch_on("PF_PREDIV_SHIFT_FIX") and shift <= 1
                    and round(math.log2(ws * 2.0 ** shift)) > 20):
                shift = 2
            s = self._prediv(lin.name, ws, shift)
            in_div = 1.0 if s is None else 2.0 ** s
            self._meta[lin.name] = (ws, shift, in_div)
        return self._meta[lin.name]

    def part(self, lin: Lin, name, W, b, m_orig):
        """A part of lin (weights W, bias b already in lin's input scale) under `name`, on lin's scale / shift /
        pre-division; its outputs keep the unsplit linear's indices for the raise tables (m_orig)."""
        from perseus.impl.pcmm import PcmmLinear
        if name not in self._enc:
            ws, shift, in_div = self.meta(lin)
            p = PcmmLinear.encode(W, N // lin.nch, 1.0, b, shift=shift, name=name, ws=ws)
            if in_div != 1.0:
                p.w_scale /= in_div
                p.in_div = in_div
            p.m_orig, p.n_out_orig = list(m_orig), lin.n_out
            self._enc[name] = p
        return self._enc[name]

    def _run(self, rt, row, p, b_real, lanes, nch, prepped=False):
        """p on one chunk pair's blocks, its bias on the filled lanes. The finish's pending rescale is realized in the
        graph: the plan and the compile then agree on the degree."""
        from perseus.impl.pcmm import run as pcmm_run
        t = N // nch
        a, b = lanes or (t, t)
        fac = (np.arange(N) % t < a).astype(float) + 1j * (np.arange(N) % t < b)
        return [rt.ops.realize(rt.add_mask(y, ("sana.bias", p.name, m, a, b), lambda m=m: p.bias[m] * fac)
                               if np.any(b_real[m * nch:(m + 1) * nch]) else y)
                for m, y in enumerate(pcmm_run(rt, row, p, prepped=prepped))]

    def __call__(self, rt, X, lin: Lin, lanes=None, hidden=False, fold_out=False):
        """lin on X (a hidden-width tensor, or [g][blocks]); `lanes` (a, b): the filled lanes of each half (default
        all). Returns [g][blocks], or with `hidden` its hidden-width output (a list of them where it has
        several); `fold_out`: `hidden` where the hidden width is folded, else nothing."""
        hidden = hidden or fold_out and FOLD
        rows = X.pcmm_rows(rt, N // lin.nch) if isinstance(X, (Rows, Folded)) else X
        if hidden and FOLD:
            outs = self._to_folded(rt, rows, lin, lanes)
        else:
            p = self.get(lin)
            out = [self._run(rt, row, p, lin.b, lanes, lin.nch) for row in rows]
            if not hidden:
                return out
            outs = [Rows(row[m:m + BLOCKS] for row in out) for m in range(0, lin.n_out, BLOCKS)]
        return outs[0] if len(outs) == 1 else outs

    def _to_folded(self, rt, rows, lin: Lin, lanes):
        """lin's hidden outputs, folded: blocks 0, 1 per pair (the main part, lin's name) and each group's folded block
        from one block-diagonal linear over the group's inputs."""
        from perseus.impl.pcmm import prep
        nch = lin.nch
        W = self.weights(lin)
        fcols = fold_out_cols(lin.n_out)
        mcols = [m for m in range(lin.n_out) if m not in fcols]
        Wm = np.concatenate([W[:, m * nch:(m + 1) * nch] for m in mcols], axis=1)
        bm = np.concatenate([lin.b[m * nch:(m + 1) * nch] for m in mcols])
        pm = self.part(lin, lin.name, Wm, bm, mcols)
        # each pair's blocks feed its main call and its group's folded call: rotated and hinted once for both
        rows = [prep(rt, row, N // nch) for row in rows]
        mains = [self._run(rt, row, pm, bm, lanes, nch, prepped=True) for row in rows]
        pre, _, tail = lin.name.rpartition(".")
        G, fouts = len(rows), []
        for f in range(n_folded(G)):
            gs = group(f, G)
            Wf, bf = fold_weight(W, lin.b, len(rows[0]), nch, len(gs), fcols)
            name = f"{pre}.f{len(gs)}.{tail}" if pre else f"{tail}.fold{len(gs)}"
            pf = self.part(lin, name, Wf, bf, fcols)
            fouts.append(self._run(rt, [x for g in gs for x in rows[g]], pf, bf, lanes, nch, prepped=True))
        per = len(mcols) // len(fcols)
        return [Folded([mains[g][per * k:per * (k + 1)] for g in range(G)], [fo[k] for fo in fouts])
                for k in range(len(fcols))]

    def linears(self):
        return dict(self._enc)
