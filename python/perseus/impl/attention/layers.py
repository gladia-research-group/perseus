"""The attention sublayer (src/model/mha.cu): qkv linear, cache push, q.K^T, softmax, P.V, out projection."""
from __future__ import annotations

from ..config import SoftmaxCfg
from ..linear import linear, linear_multi
from .caches import ComplexKVCache
from .diagonal import _KDIAG_B, kdiag_at
from .pair_heads import _pair
from .push import QAxis, QPad, kv_push
from .pv_product import complex_softmax_v, softmax_v
from .reference import _centre_mapped, _map_in_scale, _ref0_score, _ref_check, _ref_sink_only, uncentred_only
from .rope import Rope
from .score_layout import _key_lanes, sm_periodic
from .scores import complex_qkt, qkt, qkt_query
from .shift import _shift_quad
from .softmax import _pv_beside, softmax_thor
from .softmax_masks import sm_fold_affine


def mha(rt, x, w, kv, sm_cfg: SoftmaxCfg, rope: Rope | None = None, pos: int | None = None,
        pre_linear=None, pre_out=None, score_map=None, k0=None):
    """src/model/mha.cu: qkv -> cache push -> attention core -> out projection.
    ``w`` has .q .k .v .out (EncodedLinear), or .kv (the fused K + iV linear) and .q for
    the cachemir_complex packing, whose ``kv`` is a ComplexKVCache. ``rope``: rotary position
    embedding of q and K at position ``pos`` (folded into their selection masks). ``pre_linear``:
    called on the qkv projection's input after its refresh hint (e.g. a level drop that runs the
    projection at the bottom of the chain), ``pre_out`` on the out projection's. ``score_map(rt, scores, alpha,
    beta, mask=None)``: applied to the scores before the softmax, which come as alpha s under SM_FOLD (Gemma-2's logit
    soft-cap); it needs real scores, so not with pair_heads. A softmax centred on key 0 under a score map centres
    after it (_centre_mapped): the K cache stays raw, and `k0` = (name, key 0's K slot vector: public, the BOS) gives
    key 0's scores (_ref0_score)."""
    if rope is not None and pos is None:
        raise ValueError("mha: RoPE needs the token position")
    rp = dict(rope=rope, pos=pos)
    ops = rt.ops
    tap = getattr(rt, "tap", None) or (lambda name, ct: None)     # debug hook (the model's taps)
    cplx = isinstance(kv, ComplexKVCache)
    if not cplx:
        uncentred_only(sm_cfg, "mha on the real packing")
        if getattr(sm_cfg, "pair_heads", 0):
            raise ValueError("pair_heads needs the complex-packed decode (complex_qkt)")
    qkvl = cplx and getattr(ops, "kv_lanes", False) and getattr(ops, "qkv_lanes", False)
    with rt.step("qkv"):
        # QKV_LANES: the hint fires only past the session limit; at or under it the linear runs on the LayerNorm
        # output as is and its output, K, V and Q on three token lanes, is what the push refreshes (one unit deeper:
        # the lane masks), at the top of the envelope
        ops.bootstrap_hint(x, ops.headroom(0 if qkvl else 1), True)
        if pre_linear is not None:
            x = pre_linear(x)
        if cplx and w.q is None:          # one linear: Q on K's padding heads (weights.q_pad_heads) or on the real axis
            if not qkvl:                  # of i (K, V) (weights.fuse_qkv)
                raise ValueError("mha: Q in the K / V linear needs KV_LANES + QKV_LANES")
            P, q = linear(rt, x, w.kv), QAxis(w.q_axis) if w.q_axis else QPad(w.q_pad)
        elif cplx:
            P, q = linear_multi(rt, x, [w.kv, w.q])
        else:
            k, v, q = linear_multi(rt, x, [w.k, w.v, w.q])
    if not isinstance(q, (QPad, QAxis)):
        tap("attn.q", q)
    tap("attn.kv", P if cplx else k)
    with rt.step("kv_push"):
        if qkvl:
            q = kv_push(rt, kv, P, q, **rp)
        else:
            kv_push(rt, kv, P if cplx else (k, v), **rp)
    return attend(rt, q, kv, w, sm_cfg, rope, pos, pre_out, score_map, k0)


def attend(rt, q, kv, w, sm_cfg: SoftmaxCfg, rope: Rope | None = None, pos: int | None = None, pre_out=None,
           score_map=None, k0=None):
    """mha's attention core on the query `q` (its linear's output) and the cache `kv`: q.K^T -> (score map) ->
    softmax -> P.V -> out projection (w.out). mha runs it after the push; a cross-attention (impl.cross_attention) on
    a cache the encoder filled."""
    rp = dict(rope=rope, pos=pos)
    ops = rt.ops
    tap = getattr(rt, "tap", None) or (lambda name, ct: None)
    cplx = isinstance(kv, ComplexKVCache)
    # the q.K^T issues one product per cache group: its op count is the cache's shape
    shape = (f"{len(kv.k_buckets)}x{len(kv.k_pend)}" if cplx else f"{len(kv.k_groups)}") \
        if getattr(rt, "scoped_names", False) else None
    if shape and cplx and kdiag_at(rt, kv.k_count):     # by diagonal: the period read (_kdiag_qkt)
        shape = f"d{max(sm_periodic(rt, kv.k_count), 2 * _KDIAG_B)}"
    post = score_map is not None and bool(getattr(sm_cfg, "ref_keys", ()))      # centred after the map
    if post and not (cplx and _ref_sink_only(sm_cfg) and k0 is not None):
        raise ValueError("mha: centring after a score map needs the complex-packed decode, key 0 (sink) only and "
                         "key 0's K (k0)")
    sq = cplx and bool(getattr(sm_cfg, "shift_quad", ()))
    if sq and (post or not sm_periodic(rt, kv.k_count)):
        raise ValueError("shift_quad: periodic scores, no centring after a score map")
    if post or sq:
        with rt.step("qprep"):             # the query outside the shape-named q.K^T step (_ref0_score, _shift_quad read it)
            q = qkt_query(rt, q, sm_cfg, kv.k_count, rope, pos)
    with rt.step("qkt", shape=shape):
        a = _map_in_scale(score_map, sm_fold_affine(rt, sm_cfg)[0])
        if post:
            _ref_check(rt.dims, sm_cfg, kv.k_count)
            scores = complex_qkt(rt, kv, q, a, cfg=sm_cfg, ref0=True, prepared=True, **rp)
        else:
            scores = complex_qkt(rt, kv, q, a, cfg=sm_cfg, prepared=sq, **rp) if cplx else qkt(rt, kv, q, a, **rp)
        folded = bool(getattr(ops, "sm_fold", False))
    if sq:
        with rt.step("qshift"):
            scores = _shift_quad(rt, scores, q, sm_cfg, kv.k_count, a)
    if post:
        with rt.step("ref0"):              # key 0's scores, outside the shape-named q.K^T step
            r0 = _ref0_score(rt, q, k0[1], kv.k_count, a, ("sm.ref0.k0", k0[0]))
    tap("attn.q_pushed", q)
    tap("attn.scores", scores)
    if score_map is not None:
        if cplx and _pair(rt, sm_cfg, kv.k_count):
            raise ValueError("mha: a score map needs unpaired scores (pair_heads = 0)")
        with rt.step("score_map"):
            affine = sm_fold_affine(rt, sm_cfg)
            scores = score_map(rt, scores, *affine)
            if post:
                scores = _centre_mapped(rt, scores, r0, score_map, affine, kv.k_count)
        tap("attn.scores_mapped", scores)
    beside = cplx and folded and _pv_beside(rt, sm_cfg, kv.k_count)
    with rt.step("softmax"):
        probs = softmax_thor(rt, scores, sm_cfg, kv.k_count, folded, beside)
        probs, recip = probs if beside else (probs, None)
        if getattr(sm_cfg, "probs_refresh", 0) and not beside:
            # SoftmaxCfg.probs_refresh: the probabilities (real, at most 1) refreshed, the out projection and the next
            # RMSNorm then fit the window after it
            ops.bootstrap_real(probs)
    tap("attn.probs", probs)
    with rt.step("softmax_v"):
        x = complex_softmax_v(rt, kv, probs, _key_lanes(rt.dims, sm_cfg, kv.k_count),
                              pair=_pair(rt, sm_cfg, kv.k_count), recip=recip) if cplx else softmax_v(rt, kv, probs)
    tap("attn.pv", x)
    with rt.step("out_proj"):
        ops.bootstrap_hint(x, ops.headroom(1), True)
        if pre_out is not None:
            x = pre_out(x)
        return linear(rt, x, w.out)
