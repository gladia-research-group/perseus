"""The attention sublayer on un-expanded grouped-query (GQA) K/V caches."""
from __future__ import annotations

import os

import numpy as np

from ..config import SoftmaxCfg
from ..layout import Dims
from ..linear import linear, linear_multi
from ..poly import rotsum
from .pair_heads import _pair
from .push import kv_push
from .pv_product import complex_softmax_v
from .reference import _map_in_scale, _ref_sink_only
from .rope import Rope
from .score_layout import _key_lanes, sm_periodic
from .scores import complex_qkt
from .softmax import softmax_thor
from .softmax_masks import sm_fold_affine

_GQA_MERGE = os.environ.get("LLAMA_GQA_MERGE", "1") not in ("", "0")


def _gqa_psel(d: Dims, G: int, g: int):
    """tH blocks b with b % G == g (query head g of a merged GQA softmax)."""
    return ((np.arange(d.N) // d.tH) % G == g).astype(np.float64)


def gqa_dims(d: Dims, G: int) -> Dims:
    """Un-expanded K / V geometry for G query groups: hid / G channels, G times the token lanes."""
    return Dims(d.N, d.hid // G, d.dim // G, d.H // G, d.H_real // G, d.E, d.E_real, head_real=d.head_real)


def mha_gqa(rt, sub, G: int, x, w, kv, sm_cfg: SoftmaxCfg, rope: Rope | None = None, pos: int | None = None,
            pre_linear=None, pre_out=None, score_map=None):
    """mha on an un-expanded (GQA) K / V cache held by the sub-runtime `sub` (gqa_dims). A softmax centred on key 0
    takes the K side's centring (each query head's scores minus its own key-0 score); the self / previous-key
    references need the expanded cache."""
    if score_map is not None and getattr(sm_cfg, "ref_keys", ()):
        raise ValueError("mha_gqa: a softmax centred after a score map runs on mha (expanded K / V)")
    if getattr(sm_cfg, "ref_keys", ()) and not _ref_sink_only(sm_cfg):
        raise ValueError("mha_gqa: reference-key centring on the self / previous key needs the expanded cache")
    if rope is not None and pos is None:
        raise ValueError("mha: RoPE needs the token position")
    rp = dict(rope=rope, pos=pos)
    ops, d = rt.ops, rt.dims
    qkvl = getattr(ops, "kv_lanes", False) and getattr(ops, "qkv_lanes", False)
    with rt.step("qkv"):
        ops.bootstrap_hint(x, ops.headroom(0 if qkvl else 1), True)
        if pre_linear is not None:
            x = pre_linear(x)
        P, q = linear_multi(rt, x, [w.kv, w.q])
    qs = [q] + [ops.rotate(q, g * d.t) for g in range(1, G)]
    with rt.step("kv_push"):
        if qkvl:
            qs = kv_push(sub, kv, P, qs, **rp)
        else:
            kv_push(sub, kv, P, **rp)
    a = _map_in_scale(score_map, sm_fold_affine(sub, sm_cfg)[0])
    folded = bool(getattr(ops, "sm_fold", False))
    outs = []
    per = sm_periodic(sub, kv.k_count)
    if _GQA_MERGE and per == 1 and G * sub.dims.tH <= sub.dims.N:
        # one softmax for all G heads (tH block b: head b % G, tags G tH-periodic); P split per head for P.V
        shape = f"{len(kv.k_buckets)}x{len(kv.k_pend)}" if getattr(rt, "scoped_names", False) else None
        with rt.step("qkt", shape=shape):
            scores = None
            for g in range(G):
                s_g = complex_qkt(sub, kv, qs[g], a, merge=(G, g), cfg=sm_cfg, **rp)
                scores = s_g if scores is None else ops.add(scores, s_g)
            scores = ops.tag_reduce(scores, G * sub.dims.tH)
        if score_map is not None:       # mha's score map (the soft-cap), on the merged scores
            with rt.step("score_map"):
                scores = score_map(sub, scores, *sm_fold_affine(sub, sm_cfg))
        sub.gq_merge = G
        try:
            with rt.step("softmax"):
                probs = softmax_thor(sub, scores, sm_cfg, kv.k_count, folded)
        finally:
            sub.gq_merge = 1
        for g in range(G):
            with rt.step(f"g{g}"):
                with rt.step("softmax_v"):
                    d_s = sub.dims
                    p = sub.mult_mask(probs, ("gqa.psel", G, g), lambda g=g: _gqa_psel(d_s, G, g))
                    p = ops.tag_reduce(rotsum(ops, p, d_s.tH, G * d_s.tH), d_s.tH)
                    outs.append(complex_softmax_v(sub, kv, p, _key_lanes(d_s, sm_cfg, kv.k_count)))
        G_loop = 0
    else:
        G_loop = G
    for g in range(G_loop):
        with rt.step(f"g{g}"):
            shape = f"{len(kv.k_buckets)}x{len(kv.k_pend)}" if getattr(rt, "scoped_names", False) else None
            with rt.step("qkt", shape=shape):
                scores = complex_qkt(sub, kv, qs[g], a, cfg=sm_cfg, **rp)
            if score_map is not None:
                with rt.step("score_map"):
                    scores = score_map(sub, scores, *sm_fold_affine(sub, sm_cfg))
            with rt.step("softmax"):
                probs = softmax_thor(sub, scores, sm_cfg, kv.k_count, folded)
            with rt.step("softmax_v"):
                outs.append(complex_softmax_v(sub, kv, probs, _key_lanes(sub.dims, sm_cfg, kv.k_count),
                                              pair=_pair(sub, sm_cfg, kv.k_count)))
    with rt.step("gather"):
        x = outs[0]
        for g in range(1, G):
            ops.inplace_add(x, ops.rotate(outs[g], -g * d.t))
    with rt.step("out_proj"):
        ops.bootstrap_hint(x, ops.headroom(1), True)
        if pre_out is not None:
            x = pre_out(x)
        return linear(rt, x, w.out)
