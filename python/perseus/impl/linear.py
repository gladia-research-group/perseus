"""The cachemir linear y = x @ W (src/algorithms/linear/cachemir/cachemir_linear.cu):
a BSGS over the interleaved packing whose weight plaintexts come from
layout.encode_weight_matrix. Hoisted rotations become plain rotations; plaintexts are
cached once per level (mult_pt with a key: the named-plaintext path)."""
from __future__ import annotations

import dataclasses

import numpy as np

from .layout import cm_params, encode_bias_vector, encode_weight_matrix_fast


@dataclasses.dataclass
class EncodedLinear:
    """A (d_in, d_out) weight as its n_pt slot vectors plus an optional bias slot vector."""
    d_in: int
    d_out: int
    pts: np.ndarray                  # (n_pt, N)
    bias: np.ndarray | None = None   # (N,)
    name: str | None = None          # plaintext cache prefix (None: encode at every use)

    outputpack: bool = False         # plaintexts pair output blocks (apply_linear_outputpack)
    # the plaintexts as coefficient rows (layout.coeff_rows, (n_pt, 2N) float32 in pinned memory) and their tags
    # (pt_tag_fields): a streamed weight's inner sums then encode on the device (FheOps.mult_coeff_sum)
    coeffs: np.ndarray | None = None
    tags: np.ndarray | None = None

    @classmethod
    def encode(cls, W, N: int, d_in: int, d_out: int, bias=None, fill=True, name=None,
               outputpack=False):
        """A real or complex W (W_re + i W_im: the fused K+iV linear) as its slot vectors;
        `outputpack` pairs output blocks into one complex plaintext instead, with the
        unpack's 1/2 folded in (apply_linear_outputpack's unpack then costs no level)."""
        pts = encode_weight_matrix_fast(W, N, d_in, d_out, outputpack)
        if outputpack:
            pts = 0.5 * pts
        b = None if bias is None else encode_bias_vector(bias, N, d_in, d_out, fill)
        return cls(d_in, d_out, pts, b, name, outputpack)

    def key(self, i):
        return None if self.name is None else f"{self.name}.{i}"


def _baby_sum(ops, x_rot, w: EncodedLinear, idx):
    """sum_b x_rot[b] * w.pts[idx[b]]: named weights through the plaintext caches one product at
    a time; a streamed weight (no name: encoded at use) as one fused call when the ops have it."""
    if w.name is None and hasattr(ops, "mult_pt_sum"):
        sl = slice(idx[0], idx[-1] + 1, idx[1] - idx[0]) if len(idx) > 1 else slice(idx[0], idx[0] + 1)
        if w.coeffs is not None and hasattr(ops, "mult_coeff_sum"):
            return ops.mult_coeff_sum(x_rot[:len(idx)], w.coeffs[sl], np.ascontiguousarray(w.tags[sl]), w.pts[sl])
        return ops.mult_pt_sum(x_rot[:len(idx)], w.pts[sl])
    if w.name is not None and getattr(ops, "pt_dot", False) and len(idx) > 1:
        return ops.mult_slot_pt_sum(x_rot[:len(idx)], [w.key(i) for i in idx], [w.pts[i] for i in idx])
    tmp = ops.mult_pt(x_rot[0], w.pts[idx[0]], key=w.key(idx[0]))
    for b in range(1, len(idx)):
        ops.inplace_add(tmp, ops.mult_pt(x_rot[b], w.pts[idx[b]], key=w.key(idx[b])))
    return tmp


def prepare_linear_input(rt, x, d_in: int, d_out: int):
    """cachemir_linear.cu: replicate ladder, baby-step rotations, realized rescale."""
    ops = rt.ops
    p = cm_params(rt.dims.N, d_in, d_out)
    if p.tp_in == 1:
        x = ops.copy(x)             # the C++ clones before the in-place ladder
    else:
        x = ops.rotate_and_sum(x, p.t - 1, p.tp_in * (p.t - 1))   # gaps step*(t-1), step < tp_in
    rot2 = p.t * p.t
    x_rot = [x] + ops.rotate_many(x, [b * rot2 for b in range(1, p.bstep_c)])   # rotate_hoisted
    for xr in x_rot:
        ops.realize(xr)
    return x_rot


def apply_linear(rt, x_rot, w: EncodedLinear):
    """cachemir_linear.cu."""
    ops = rt.ops
    p = cm_params(rt.dims.N, w.d_in, w.d_out)
    giant_rot = p.bstep_c * p.t * p.t
    cy = []
    for k in range(p.r_o):
        acc = None
        for g in range(p.gstep_c):
            j0 = g * p.bstep_c
            tmp = _baby_sum(ops, x_rot, w, [(j0 + b) * p.r_o + k for b in range(p.bstep_c)])
            if g > 0:
                tmp = ops.rotate(tmp, g * giant_rot)
            if acc is None:
                acc = tmp
            else:
                ops.inplace_add(acc, tmp)
        cy.append(acc)
    cascade_rot = p.t * p.tp
    for k in range(p.r_o - 1, 0, -1):
        ops.inplace_add(cy[k - 1], ops.rotate(cy[k], cascade_rot))
    y = cy[0]
    if p.tp_out > 1:
        y = ops.rotate_and_sum(y, 1, p.tp_out)
    if w.bias is not None:
        y = ops.add_pt(y, w.bias, key=None if w.name is None else w.name + ".bias")
    return y


def apply_linear_outputpack(rt, x_rot, w: EncodedLinear):
    """apply_linear_outputpack (cachemir_linear.cu): the BSGS over r_o/2 complex
    plaintexts, each accumulator unpacked into its two real output blocks before the cascade.
    The plaintexts carry the 1/2 (EncodedLinear.encode), so P = (A + iB)/2 unpacks as
    A = P + conj, B = i (conj - P): one conjugate, no constant product, no level."""
    ops = rt.ops
    p = cm_params(rt.dims.N, w.d_in, w.d_out)
    rop = p.r_o // 2
    giant_rot = p.bstep_c * p.t * p.t
    cy = [None] * p.r_o
    for kp in range(rop):
        acc = None
        for g in range(p.gstep_c):
            j0 = g * p.bstep_c
            tmp = _baby_sum(ops, x_rot, w, [(j0 + b) * rop + kp for b in range(p.bstep_c)])
            if g > 0:
                tmp = ops.rotate(tmp, g * giant_rot)
            if acc is None:
                acc = tmp
            else:
                ops.inplace_add(acc, tmp)
        # unpack_ri of acc = (A + iB)/2 (the 1/2 is in the weights): A = acc + conj,
        # B = i (conj - acc); one conjugate, no constant product, no level
        conj = ops.conjugate(acc)
        cy[2 * kp] = ops.add(acc, conj)
        cy[2 * kp + 1] = ops.mult_i(ops.sub(conj, acc))
    cascade_rot = p.t * p.tp
    for k in range(p.r_o - 1, 0, -1):
        ops.inplace_add(cy[k - 1], ops.rotate(cy[k], cascade_rot))
    y = cy[0]
    if p.tp_out > 1:
        y = ops.rotate_and_sum(y, 1, p.tp_out)
    if w.bias is not None:
        y = ops.add_pt(y, w.bias, key=None if w.name is None else w.name + ".bias")
    return y


def linear(rt, x, w: EncodedLinear):
    x_rot = prepare_linear_input(rt, x, w.d_in, w.d_out)
    return apply_linear_outputpack(rt, x_rot, w) if w.outputpack else apply_linear(rt, x_rot, w)


def linear_sum(rt, xs, ws):
    """sum_m linear(xs[m], ws[m]) for weights of one shape without biases: every input has its own baby steps, the giant
    steps, the cascade and the output ladder run once on the sums (one pair: linear's op stream)."""
    ops, w0 = rt.ops, ws[0]
    if any((w.d_in, w.d_out, w.outputpack) != (w0.d_in, w0.d_out, False) or w.bias is not None for w in ws):
        raise ValueError("linear_sum: weights of one shape, no bias, no output packing")
    p = cm_params(rt.dims.N, w0.d_in, w0.d_out)
    rots = [prepare_linear_input(rt, x, w0.d_in, w0.d_out) for x in xs]
    giant_rot = p.bstep_c * p.t * p.t
    cy = []
    for k in range(p.r_o):
        acc = None
        for g in range(p.gstep_c):
            idx = [(g * p.bstep_c + b) * p.r_o + k for b in range(p.bstep_c)]
            tmp = _baby_sum(ops, rots[0], w0, idx)
            for x_rot, w in zip(rots[1:], ws[1:]):
                ops.inplace_add(tmp, _baby_sum(ops, x_rot, w, idx))
            if g > 0:
                tmp = ops.rotate(tmp, g * giant_rot)
            if acc is None:
                acc = tmp
            else:
                ops.inplace_add(acc, tmp)
        cy.append(acc)
    for k in range(p.r_o - 1, 0, -1):
        ops.inplace_add(cy[k - 1], ops.rotate(cy[k], p.t * p.tp))
    return ops.rotate_and_sum(cy[0], 1, p.tp_out) if p.tp_out > 1 else cy[0]


def linear_multi(rt, x, ws):
    """linear.cu: one prepared input, one output per weight (K, V, Q share it)."""
    prep = prepare_linear_input(rt, x, ws[0].d_in, ws[0].d_out)
    return [apply_linear_outputpack(rt, prep, w) if w.outputpack else apply_linear(rt, prep, w)
            for w in ws]
