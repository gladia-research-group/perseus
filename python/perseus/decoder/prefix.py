"""The BOS prefix: position 0 of every sequence is the same token, so its keys and values are
public constants. Llama-3 parks massive activations on it (residual entries ~300, mean square
~60, against ~1e-3 everywhere else from layer 2 on): run encrypted, it would set the range of
every approximation and bootstrap. The port computes its K/V exactly in plaintext (float64,
one token: attention over itself is its own V, RoPE at 0 is the identity) and writes them into
the caches as encryptions of public vectors; the encrypted decode starts at position 1."""
from __future__ import annotations

import numpy as np

from perseus.impl.attention import ComplexKVCache, KVCache, cache_k_push, cache_kv_push_pair, cache_kv_push_packed_complex, cache_v_push, v_fold
from perseus.impl.layout import encode_linear_input, rearrange_qkv_biases
from perseus.impl.ops import NumpyOps
from perseus.impl.rt import Rt


def _rms(x, g, eps):
    return x / np.sqrt(np.mean(x * x) + eps) * g


def _act(arch, g):
    if arch.act == "silu":
        return g / (1.0 + np.exp(-g))
    if arch.act == "gelu_tanh":
        return 0.5 * g * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (g + 0.044715 * g ** 3)))
    raise ValueError(f"activation {arch.act!r}")


def bos_kv(store, token: int | None = None, n_layers: int | None = None):
    """[(k, v)] per layer (the first `n_layers`) for the BOS token at position 0: (H_kv * d_head,)
    each, float64. The checkpoint's Arch decides the norms' gamma offset, the post norms, the activation and the
    embedding scale (one token: the soft-cap of a single score does not change its softmax weight of 1)."""
    from perseus.models import first_token

    from .arch import arch_of
    c = store.config
    arch = arch_of(c)
    tok = first_token(c) if token is None else int(token)
    eps = float(c["rms_norm_eps"])
    H, H_kv = int(c["num_attention_heads"]), int(c["num_key_value_heads"])
    dh = arch.head_dim
    o = arch.norm_offset
    t = lambda n: store.tensor(n).astype(np.float64)
    x = t("model.embed_tokens.weight")[tok]
    if arch.embed_scale != 1.0:
        x = x * arch.embed_scale
    out = []
    for b in range(int(c["num_hidden_layers"]) if n_layers is None else int(n_layers)):
        p = f"model.layers.{b}."
        n = _rms(x, o + t(p + "input_layernorm.weight"), eps)
        k = t(p + "self_attn.k_proj.weight") @ n
        v = t(p + "self_attn.v_proj.weight") @ n
        if arch.qkv_bias:
            k, v = k + t(p + "self_attn.k_proj.bias"), v + t(p + "self_attn.v_proj.bias")
        out.append((k, v))
        attn = np.repeat(v.reshape(H_kv, dh), H // H_kv, axis=0).ravel()     # softmax over itself = 1
        a = t(p + "self_attn.o_proj.weight") @ attn
        if arch.post_norms:
            a = _rms(a, o + t(p + arch.post_norms[0] + ".weight"), eps)
        x = x + arch.residual_scale * a
        n = _rms(x, o + t(p + arch.pre_mlp_norm + ".weight"), eps)
        g = t(p + "mlp.gate_proj.weight") @ n
        m = t(p + "mlp.down_proj.weight") @ (_act(arch, g) * (t(p + "mlp.up_proj.weight") @ n))
        if arch.post_norms:
            m = _rms(m, o + t(p + arch.post_norms[1] + ".weight"), eps)
        x = x + arch.residual_scale * m
    return out


class PlainOps(NumpyOps):
    """NumpyOps plus the batched / bookkeeping members the attention kernels call."""
    complex_payload = True

    def mult_pt_many(self, a, vecs, keys, kind="weight"):
        return [a * np.asarray(v) for v in vecs]

    def rotate_many(self, a, steps):
        return [self.rotate(a, k) for k in steps]

    def mult_add_many(self, acc, vs, ss):
        for v, s in zip(vs, ss):
            acc += v * s
        return False

    def tag_reduce(self, a, stride):
        return a


def plain_cache(dims, k_feat, v_feat, packing: str, rope=None, centre=False, shift=None):
    """The cache structure one push of (k, v) at position 0 leaves, on plain slot vectors.
    k_feat / v_feat: (hid,) in the head-interleaved order (GQA-expanded). `centre`: a cache centred on key 0."""
    rt = Rt(PlainOps(), dims)
    N, hid = dims.N, dims.hid
    lin = lambda f: encode_linear_input(f, N, hid, hid)      # a linear's output layout: f[r] at r t
    if packing == "cachemir_complex":
        kv = ComplexKVCache(dims.d_head, centre=centre, shift=shift, fold=v_fold(dims))
        cache_kv_push_packed_complex(rt, kv, lin(k_feat) + 1j * lin(v_feat), rope=rope, pos=0)
    else:
        kv = KVCache(dims.d_head)
        if packing == "cachemir":
            cache_kv_push_pair(rt, kv, lin(k_feat).astype(complex), lin(v_feat).astype(complex), rope=rope, pos=0)
        else:
            cache_k_push(rt, kv, lin(k_feat), rope=rope, pos=0)
            cache_v_push(rt, kv, lin(v_feat))
    return kv


def plain_cache_n(dims, k_feats, v_feats, packing: str, rope=None, centre=False, shift=None):
    """plain_cache over positions 0 .. n-1: the cache structure n pushes leave, on plain slot vectors (the plain
    prefix). k_feats[p] / v_feats[p]: position p's pre-RoPE K / V, (hid,) head-interleaved; RoPE at p is folded
    into the push masks as in the encrypted decode."""
    rt = Rt(PlainOps(), dims)
    N, hid = dims.N, dims.hid
    lin = lambda f: encode_linear_input(f, N, hid, hid)
    if packing != "cachemir_complex":
        raise ValueError("plain_cache_n: cachemir_complex only")
    kv = ComplexKVCache(dims.d_head, centre=centre, shift=shift, fold=v_fold(dims))
    for p, (kf, vf) in enumerate(zip(k_feats, v_feats)):
        cache_kv_push_packed_complex(rt, kv, lin(kf) + 1j * lin(vf), rope=rope, pos=p)
    return kv


def expanded_heads(vec, H, H_kv, d_head, slots: int | None = None):
    """(H_kv d_head,) -> head-interleaved (H d_head,) like the K/V linears' outputs; `slots` > H: in that many head
    slots, the ones past H zero (arch.model_dims)."""
    full = np.repeat(np.asarray(vec).reshape(H_kv, d_head), H // H_kv, axis=0).ravel()
    if slots and slots > H:
        full = np.concatenate([full, np.zeros((slots - H) * d_head)])
    return rearrange_qkv_biases(full, slots or H)
