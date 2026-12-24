"""Weights streamed to the device as coefficient rows (Session.stream_weights): how the CPU twin records a sum over
them, and the packing tag of a plaintext."""
from __future__ import annotations

import numpy as np


class StreamRows:
    """A streamed linear's coefficient rows by reference (the planned run's CPU twin): what
    EncodedLinear.coeffs slices into without reading a row. `name` is the slot-cache entry (`b3.gate`), `idx` the
    plaintext rows; the device holds the float32 rows (Session.stream_weights) and expands them inside the sum."""
    __slots__ = ("name", "idx", "pts")

    def __init__(self, name, idx, pts=None):
        self.name, self.idx, self.pts = name, np.asarray(idx, dtype=np.int64), pts

    def __getitem__(self, sl):
        return StreamRows(self.name, self.idx[sl], self.pts)

    def __len__(self):
        return len(self.idx)


def _tag_of_fields(f):
    """pt_tag_fields (slots, period, live, stride, window, offset, field 0 real / 1 imag / 2 complex) -> Tag."""
    from perseus.impl import fakecap as fc
    t = fc.T.from_signature(int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]), int(f[5]))
    t.field = (fc.F_REAL, fc.F_IMAG, fc.F_COMPLEX)[int(f[6])]
    return t


def stream_sum_recorder(inf):
    """`inf.mult_coeff_sum` for the CPU twin (fakecap): records the loop the device's fused sum stands for (a
    product per term, then add_inplace into the first), each plaintext named by its streamed row (v2
    `args.pt = {kind: stream, name: <linear>#<row>}`) and tagged from the cached pt_tag_fields. Structure only
    under CapCt.novec (no slot vector read); with values (the planned debug check) the rows' slot vectors."""
    from perseus.impl import fakecap as fc
    fhe = inf.fhe
    tag_cache = {}

    def rec(cts, rows, tags):
        acc = None
        for c, i, f in zip(cts, rows.idx, np.asarray(tags)):
            key = tuple(int(x) for x in f)
            t = tag_cache.get(key)
            if t is None:
                t = tag_cache[key] = _tag_of_fields(key)
            lv, dg = inf._like(c)
            vec = np.zeros(1) if fc.CapCt.novec or rows.pts is None else inf._full(rows.pts[int(i)])
            prod = fhe.mult(c, fc.Pt(vec, lv, dg, t, src=("stream", f"{rows.name}#{int(i)}")))
            if acc is None:
                acc = prod
            else:
                fhe.inplace_add(acc, prod)
        return acc
    return rec


def pt_tag_fields(values):
    """The packing signature of a plaintext's slot values as the 7 ints of the old `_core.pt_tag_fields` (slots,
    period, live, stride, window, offset, field 0 real / 1 imag / 2 complex): fakecap.pt_tag's measurement, which
    `Tag.from_signature` + the field rebuild."""
    v = np.asarray(values)
    cplx = np.iscomplexobj(v)
    re_ = v.real.astype(np.float64)
    im = v.imag.astype(np.float64) if cplx else np.zeros_like(re_)
    n = re_.shape[0]
    amax, imax = float(np.abs(re_).max(initial=0.0)), float(np.abs(im).max(initial=0.0))
    im_data = imax > 1e-3 * max(amax, 1e-300)
    tol = max(1e-2 * (max(amax, imax) if im_data else amax), 1e-12)
    period, p = n, 1
    while p < n:
        a = re_.reshape(-1, p)
        ok = np.abs(a - a[0]).max() <= tol
        if ok and im_data:
            b = im.reshape(-1, p)
            ok = np.abs(b - b[0]).max() <= tol
        if ok:
            period = p
            break
        p <<= 1
    nz = np.flatnonzero((re_ != 0.0) | (im != 0.0))
    live = int(nz.size)
    window = int(nz[-1]) + 1 if live else 0
    offset = int(nz[0]) if live else 0
    stride = int(np.gcd.reduce(nz - nz[0])) if live >= 2 else (n if live == 1 else 0)
    if cplx:
        r, i = bool((re_ != 0).any()), bool((im != 0).any())
        field = (2 if r else 1) if i else 0
    else:
        field = 0
    return (n, period, live, stride, window, offset, field)
