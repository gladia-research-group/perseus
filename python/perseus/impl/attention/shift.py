"""Shifted softmax (SoftmaxCfg.shift_vec, shift_quad): the public vector off the keys, the query's quadratic form off
the scores."""
from __future__ import annotations

import numpy as np

from ..config import SoftmaxCfg
from ..layout import rearrange_qkv_biases
from ..poly import rotsum
from .score_layout import sm_periodic


def shift_slots(d, cfg: SoftmaxCfg):
    """SoftmaxCfg.shift_vec as the K push's slot vector: head h's a_h on its features, token lane 0."""
    a = np.asarray(cfg.shift_vec, dtype=np.float64).reshape(-1, d.d_head_real)
    if a.shape[0] != d.H_real:
        raise ValueError(f"shift_vec: {a.shape[0]} heads, the model has {d.H_real}")
    full = np.concatenate([a.ravel(), np.zeros((d.H - d.H_real) * d.d_head_real)])
    out = np.zeros(d.N)
    out[np.arange(d.hid) * d.t] = rearrange_qkv_biases(full, d.H)
    return out


def _shift_quad(rt, scores, q, cfg: SoftmaxCfg, kc: int, scale: float):
    """SoftmaxCfg.shift_quad: minus the head's sum_j w_j (q_j^2 + q_(j + d_head/2)^2) / d_head, on every slot of the head
    (`q`: qkt_query's copy without a scale; `scale`: the scores' own). A mask, a product and the head-dimension ladder:
    the level of q.K^T's scores."""
    ops, d = rt.ops, rt.dims
    def build():
        w = np.asarray(cfg.shift_quad, dtype=np.float64).reshape(d.H_real, -1)
        full = np.zeros((d.H, d.d_head_real))
        full[:d.H_real] = np.concatenate([w, w], axis=1) * (-scale / d.d_head_real)
        return np.repeat(rearrange_qkv_biases(full.ravel(), d.H), d.t)
    tag = "%08x" % (hash(cfg.shift_quad) & 0xffffffff)
    x = ops.mult(q, rt.mult_mask(q, ("sm.shift.quad", tag, scale), build))
    x = ops.tag_reduce(rotsum(ops, x, d.tH, d.N), d.tH)
    return ops.tag_reduce(ops.add(scores, x), max(sm_periodic(rt, kc), 1) * d.tH)


def _shift_check(cfg, kv, kc: int):
    on = bool(getattr(cfg, "shift_vec", ()))
    if on != (getattr(kv, "shift", None) is not None):
        raise ValueError("softmax shift: the softmax config and the K cache disagree")
    if on and not 0 < kc <= cfg.ref_window:
        raise ValueError(f"the shifted softmax covers 1..{cfg.ref_window} keys, not {kc}")
