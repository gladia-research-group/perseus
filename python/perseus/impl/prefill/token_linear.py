"""The decode's linears on every token pair of dense ciphertexts: unpack to one pair per ciphertext, BSGS, pack."""
from __future__ import annotations

import dataclasses

import numpy as np

from ..layout import cm_params, stride_mask
from ..linear import _baby_sum, linear_multi
from .chunks import Chunks


def _lane0(rt, stride, scale, site):
    N = rt.dims.N
    return (site, stride, scale), lambda: stride_mask(N, N // stride, stride, scale)


def unpack(rt, X, stride: int, n: int, scale: float = 1.0):
    """Lanes 0..n-1 of a dense ciphertext as n ciphertexts with the lane on lane 0 (stride mask times `scale`)."""
    ops = rt.ops
    rots = [X] + ops.rotate_many(X, list(range(1, n)))
    key, build = _lane0(rt, stride, scale, "pf.unpack")
    return [rt.mult_mask(r, key, build) for r in rots]


def pack(rt, ys, stride: int, scale: float = 1.0):
    """sum_l rotate(lane0(ys[l]), -l): the inverse of unpack (lane 0 of each, times `scale`)."""
    ops = rt.ops
    key, build = _lane0(rt, stride, scale, "pf.pack")
    acc = None
    for lane, y in enumerate(ys):
        m = rt.mult_mask(y, key, build)
        if lane:
            m = ops.rotate(m, -lane)
        if acc is None:
            acc = m
        else:
            ops.inplace_add(acc, m)
    return acc


def dense_linear(rt, Xs, ws, ch: Chunks, in_stride: int, out_stride: int, in_scale=1.0, out_scale=1.0,
                 headroom=3):
    """Decode linears `ws` on every token pair of dense Xs (layout in_stride); per weight, dense outputs (out_stride).
    Inputs are refreshed when fewer than `headroom` units are left."""
    if any(w is None or getattr(w, "fold", 0) for w in ws):
        raise ValueError("dense_linear: a decode's fused weights (LLAMA_QKV_FUSE, LLAMA_OUT_FOLD) do not serve the prefill")
    ops = rt.ops
    P = ch.n_pairs
    pairs = []
    for X in Xs:
        if len(pairs) >= P:
            break
        ops.bootstrap_hint(X, ops.headroom(headroom), True)
        n = min(in_stride, P - len(pairs))
        pairs += unpack(rt, X, in_stride, n, in_scale)
    # a bias would land on the real chunk only: added to the dense outputs on both axes
    nobias = [dataclasses.replace(w, bias=None) if w.bias is not None else w for w in ws]
    if any(np.iscomplexobj(w.pts) for w in ws):
        ys = [pair_linears(rt, p, nobias) for p in pairs]
        # an unhalved fused weight's outputs carry a factor 2
        fac = [0.5 if _n_out(w) == 2 else 1.0 for w in ws for _ in range(_n_out(w))]
        ws = [w for w in ws for _ in range(_n_out(w))]
    else:
        ys = [linear_multi(rt, p, nobias) for p in pairs]
        fac = [1.0] * len(ws)
    outs = []
    for j, w in enumerate(ws):
        dense = []
        for g in range(0, P, out_stride):
            y = pack(rt, [y[j] for y in ys[g:g + out_stride]], out_stride, out_scale * fac[j])
            if w.bias is not None:
                y = _add_bias(rt, y, w, ch, g, out_stride, out_scale)
            dense.append(y)
        outs.append(dense)
    return outs


def _n_out(w):
    """Outputs per token pair: two for a complex weight that is not output-packed."""
    return 2 if np.iscomplexobj(w.pts) and not w.outputpack else 1


def _bsgs(rt, x_rot, w, ks, idx_of):
    """BSGS accumulators of output blocks `ks`; idx_of(g, k) gives the plaintext indices."""
    ops = rt.ops
    p = cm_params(rt.dims.N, w.d_in, w.d_out)
    giant_rot = p.bstep_c * p.t * p.t
    out = []
    for k in ks:
        acc = None
        for g in range(p.gstep_c):
            tmp = _baby_sum(ops, x_rot, w, idx_of(g, k))
            if g > 0:
                tmp = ops.rotate(tmp, g * giant_rot)
            if acc is None:
                acc = tmp
            else:
                ops.inplace_add(acc, tmp)
        out.append(acc)
    return out


def _tail(rt, w, cy):
    """apply_linear's cascade over the output blocks and its tp_out ladder."""
    ops = rt.ops
    p = cm_params(rt.dims.N, w.d_in, w.d_out)
    cascade_rot = p.t * p.tp
    for k in range(len(cy) - 1, 0, -1):
        ops.inplace_add(cy[k - 1], ops.rotate(cy[k], cascade_rot))
    y = cy[0]
    if p.tp_out > 1:
        y = ops.rotate_and_sum(y, 1, p.tp_out)
    return y


def pair_linears(rt, x, ws):
    """Decode linears on a token pair z = a + i b; a complex weight W0 + i W1 uses S = BSGS(z), S' = BSGS(conj z):
    S + conj S' = a W0 + i b W0, -i (S - conj S') = a W1 + i b W1."""
    ops = rt.ops
    w0 = ws[0]
    # conjugates before the realize: a conjugate's degree is its input's, as the planner predicts
    p0 = cm_params(rt.dims.N, w0.d_in, w0.d_out)
    xi = ops.copy(x) if p0.tp_in == 1 else ops.rotate_and_sum(x, p0.t - 1, p0.tp_in * (p0.t - 1))
    x_rot = [xi] + ops.rotate_many(xi, [b * p0.t * p0.t for b in range(1, p0.bstep_c)])
    x_cj = None
    if any(np.iscomplexobj(w.pts) for w in ws):
        x_cj = [ops.conjugate(r) for r in x_rot]
        for r in x_cj:
            ops.realize(r)
    for r in x_rot:
        ops.realize(r)
    outs = []
    for w in ws:
        p = cm_params(rt.dims.N, w.d_in, w.d_out)
        if not np.iscomplexobj(w.pts):
            outs.append(_tail(rt, w, _bsgs(rt, x_rot, w, range(p.r_o),
                                           lambda g, k: [(g * p.bstep_c + b) * p.r_o + k for b in range(p.bstep_c)])))
            continue
        if w.outputpack:
            rop = p.r_o // 2
            idx = lambda g, k: [(g * p.bstep_c + b) * rop + k for b in range(p.bstep_c)]
            Sa = _bsgs(rt, x_rot, w, range(rop), idx)
            Sb = _bsgs(rt, x_cj, w, range(rop), idx)
            cy = []
            for a, b in zip(Sa, Sb):
                cb = ops.conjugate(b)
                cy += [ops.add(a, cb), ops.mult_i(ops.sub(cb, a))]
            outs.append(_tail(rt, w, cy))
        else:
            idx = lambda g, k: [(g * p.bstep_c + b) * p.r_o + k for b in range(p.bstep_c)]
            Sa = _bsgs(rt, x_rot, w, range(p.r_o), idx)
            Sb = _bsgs(rt, x_cj, w, range(p.r_o), idx)
            c0, c1 = [], []
            for a, b in zip(Sa, Sb):
                cb = ops.conjugate(b)
                c0.append(ops.add(a, cb))
                c1.append(ops.mult_i(ops.sub(cb, a)))
            outs += [_tail(rt, w, c0), _tail(rt, w, c1)]
    return outs


def _add_bias(rt, y, w, ch: Chunks, g0: int, stride: int, scale: float):
    """Bias on the lanes of pairs g0.. of a dense output: scale (b + i b) where the real / imaginary token exists."""
    d = rt.dims
    P = ch.n_pairs
    fac = np.zeros(stride, dtype=np.complex128)
    for lane in range(stride):
        p = g0 + lane
        if p < P:
            c, l = divmod(p, ch.t)
            fac[lane] = scale * (1.0 + (1j if (2 * c + 1) * ch.t + l < ch.T else 0.0))
    key = ("pf.bias", w.name or id(w), g0, stride, scale, ch.T)
    return rt.add_mask(y, key, lambda: np.asarray(w.bias) * fac[np.arange(d.N) % stride])
