"""The exact float64 model the encrypted runs are gated against: the LayerNorm + GELU block in either order, causal or
bidirectional, on a store's GPT-2 tensor names."""
from __future__ import annotations

import numpy as np

from . import weights as W


def gelu_erf(x):
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def gelu_tanh(u):
    """GPT-2's."""
    return 0.5 * u * (1 + np.tanh(np.sqrt(2 / np.pi) * (u + 0.044715 * u ** 3)))


def layer_norm(h, g, b, eps=1e-5):
    mu = h.mean(axis=-1, keepdims=True)
    return (h - mu) / np.sqrt(((h - mu) ** 2).mean(axis=-1, keepdims=True) + eps) * g + b


def attention(q, k, v, heads, causal=False, see=None):
    """softmax(q k^T / sqrt(d_head)) v, heads side by side (HF's order)."""
    dh = q.shape[1] // heads
    o = np.zeros_like(q)
    for h in range(heads):
        sl = slice(h * dh, (h + 1) * dh)
        s = q[:, sl] @ k[:, sl].T / np.sqrt(dh)
        if causal:
            s = s + np.triu(np.full(s.shape, -np.inf), 1)
        if see:
            see("scores", s)
        p = np.exp(s - s.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        o[:, sl] = p @ v[:, sl]
    return o


def block(store, b, x, *, heads=12, eps=1e-5, gelu=gelu_erf, causal=False, keys=None, post_norm=False, cross=None,
          see=None):
    """Block b on the rows x (T, d). `keys`: only the first that many positions are attended. `cross(x)`: x past a
    sub-block between the attention and the MLP (an encoder-decoder's). `see(name, value)` gets the inner values:
    q, k, v, scores, attn, attn_out, the LayerNorms' inputs (ln1_in, ln2_in), the GELU's (gelu_in), mlp_out."""
    tap, see = see, see or (lambda name, value: None)
    t, n = store.tensor, W.block_names(b)

    def lin(h, w):
        return h @ t(n[w + "_w"]).T + t(n[w + "_b"])

    def add(x, h, w, name):
        if tap:
            see(name, lin(h, w))
        return x + h @ t(n[w + "_w"]).T + t(n[w + "_b"])

    def ln(h, i):
        see(f"ln{i}_in", h)
        return layer_norm(h, t(n[f"ln{i}_w"]), t(n[f"ln{i}_b"]), eps)

    q, k, v = np.split(lin(x if post_norm else ln(x, 1), "qkv"), 3, axis=1)
    see("q", q); see("k", k); see("v", v)
    o = attention(q, k[:keys], v[:keys], heads, causal, see)
    see("attn", o)
    x = add(x, o, "out", "attn_out")
    if post_norm:
        x = ln(x, 1)
    if cross is not None:
        x = cross(x)
    u = lin(x if post_norm else ln(x, 2), "up")
    see("gelu_in", u)
    x = add(x, gelu(u), "down", "mlp_out")
    return ln(x, 2) if post_norm else x


def exact_blocks(store, x, n_layers=12, see=None, **kw):
    """The hidden states after each block on the embedded rows x; `see(b, name, value)`, `kw`: block's."""
    x = np.asarray(x, dtype=np.float64)
    out = []
    for b in range(n_layers):
        x = block(store, b, x, see=see and (lambda name, value, b=b: see(b, name, value)), **kw)
        out.append(x)
    return out


def block_values(store, b, x, **kw):
    """Block b's inner values {name: array} (see `block`; the scores' last head)."""
    out = {}
    block(store, b, np.asarray(x, dtype=np.float64), see=out.__setitem__, **kw)
    return out
