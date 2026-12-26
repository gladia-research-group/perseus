"""One LayerNorm + GELU block over a whole input, in the channel-blocked layout (impl/blocked.py) with PCMM linears
(linears.py). The residual stream is Xs[g][k]: chunk pair g, channel block k.

    pre-norm (GPT-2, ViT, Whisper):   x1 = x + Out(Attn(QKV(LN1 x)));   x2 = x1 + Down(GELU(Up(LN2 x1)))
    post-norm (BERT):                 x1 = LN1(x + Out(Attn(QKV x)));   x2 = LN2(x1 + Down(GELU(Up(x1))))

`last`: the only position the block's output must hold (every position's K / V is still computed): its attention alone
(blocked.attention_last), then it fills every lane of the residual stream, chunk pair 0's. `attention(rt, Q, K, V, sm,
ch)`: a model's own attention (the CCMM ones) instead of blocked.attention_blocked."""
from __future__ import annotations

import numpy as np

from perseus.impl import blocked as BL
from perseus.impl.activation import gelu
from perseus.impl.pcmm import run as pcmm_run
from perseus.impl.poly import im_cleanse
from perseus.impl.prefill import Chunks, diag_bias, gelu_joint, join, split
from perseus.settings import switch_on

from .linears import qkv_split

# PF_GELU_JOINT=1: one refresh point for both halves between the GELU's P1 and P2 (a THOR block; a Chebyshev block's
# single series has none)
_GELU_JOINT = switch_on("PF_GELU_JOINT", at_import=True)


def bias_blocks(rt, ys, lin, ch: Chunks, g: int, B):
    sub = BL.sub_rt(rt, B, 0)
    return [diag_bias(sub, y, lin, m, ch, g) for m, y in enumerate(ys)]


def linear(rt, xs, lin, ch: Chunks, g: int, B):
    """One linear with its bias on chunk pair g's blocks xs."""
    return bias_blocks(rt, pcmm_run(rt, xs, lin), lin, ch, g, B)


def gelu_blocks(rt, H, ge):
    """The GELU on the up-projection's output blocks H[m], block m with its own approximation (ge.block(m): a range
    split's, else ge)."""
    ops, d = rt.ops, rt.dims
    mask = ("pf.gelu.dense", lambda s: np.full(d.N, s))
    out = []
    for m, h in enumerate(H):
        cfg = ge.block(m)
        a, b = split(ops, h)
        if _GELU_JOINT and cfg.method == "thor_composite":
            ga, gb = (im_cleanse(ops, g) for g in gelu_joint(rt, a, b, cfg, mask))
        else:
            ga = im_cleanse(ops, gelu(rt, a, cfg, mask=mask))
            gb = im_cleanse(ops, gelu(rt, b, cfg, mask=mask))
        out.append(join(ops, ga, gb))
    return out


def add_rows(rt, Xg, rows, ch: Chunks, B, site):
    """Xg[g][k] + the plaintext (T, dim) rows in encode_blocked's layout."""
    N, t = B.d.N, B.t
    if rows.shape[0] < ch.T:                   # the padded rows repeat the last ones (encoder.pad_to_page)
        n = rows.shape[0]
        rows = np.vstack([rows, rows[n - (ch.T - n):]])
    full = np.zeros((rows.shape[0], B.d.hid))
    full[:, :rows.shape[1]] = rows
    idx = np.arange(B.nch) * t
    out = []
    for g, blk in enumerate(Xg):
        row = []
        for k, x in enumerate(blk):
            def build(g=g, k=k):
                v = np.zeros(N, dtype=np.complex128)
                for half in (0, 1):
                    if ch.has(2 * g + half):
                        for lane, p in enumerate(ch.idx(2 * g + half)):
                            v[idx + lane] += (1j if half else 1.0) * full[p, k * B.nch:(k + 1) * B.nch]
                return v
            row.append(rt.add_mask(x, (site, g, k), build))
        out.append(row)
    return out


def rescale(rt, Xg, B, gain, site):
    """Xg times gain (dim,) per channel."""
    full = np.zeros(B.d.hid)
    full[:B.d.dim] = gain
    return [[rt.mult_mask(x, (site, k), lambda k=k: np.repeat(full[k * B.nch:(k + 1) * B.nch], B.t))
             for k, x in enumerate(row)] for row in Xg]


def norm_shift(rt, Xs, cfg, shift, ch: Chunks, B, tap=None):
    """2 (LN(Xs) + shift): the normalised rows with the bias a folded gain leaves, as the next linear's input."""
    n = BL.norm_blocked(rt, Xs, cfg, ch, B)
    if tap:
        tap(n)
    return [[BL.shift_blocked(rt, x, shift, ch, g, k, B, 2.0) for k, x in enumerate(row)] for g, row in enumerate(n)]


def norm_affine(rt, Xs, cfg, gamma, beta, ch: Chunks, B, site):
    """gamma LN(Xs) + beta on the filled lanes: gamma / 2 on a mask (the norm hands 2 n / descale, gamma descaled)."""
    t = B.t
    g = np.zeros(B.d.hid)
    g[:len(gamma)] = gamma
    out = []
    for gi, row in enumerate(BL.norm_blocked(rt, Xs, cfg, ch, B)):
        r = []
        for k, x in enumerate(row):
            if B.real(k) == 0:
                r.append(x)
                continue
            gk = g[k * B.nch:(k + 1) * B.nch]
            y = rt.mult_mask(x, (site + ".g", k), lambda gk=gk: np.repeat(0.5 * gk, t))
            r.append(BL.shift_blocked(rt, y, beta, ch, gi, k, B, 1.0))
        out.append(r)
    return out


def _add(ops, X, Y):
    return [[ops.add(a, s) for a, s in zip(ra, rs)] for ra, rs in zip(X, Y)]


def _attention(rt, Y, skip, w, sm, ch: Chunks, B, attention, last):
    """(Out(Attn(QKV Y)), the residual it adds to)."""
    with rt.step("qkv"):
        Q, K, V = [], [], []
        for g, y in enumerate(Y):
            k, v, q = qkv_split(rt, linear(rt, y, w["qkv"], ch, g, B), B)
            K.append(k); V.append(v); Q.append(q)
    with rt.step("attn"):
        if attention is not None:
            if last is not None:
                raise ValueError("PF_LAST_QUERY: blocked attention only")
            O = attention(rt, Q, K, V, sm, ch)
        elif last is not None:
            O = BL.attention_last(rt, Q, K, V, sm, ch, B, last)
            skip = [BL.token_bcast(rt, skip[0], ch, B, last)]
        else:
            O = BL.attention_blocked(rt, Q, K, V, sm, ch, B)
    with rt.step("out_proj"):
        return [linear(rt, o, w["out"], ch, g, B) for g, o in enumerate(O)], skip


def _mlp(rt, Y, w, ge, ch: Chunks, B):
    out = []
    for g, y in enumerate(Y):
        with rt.step("up"):
            H = linear(rt, y, w["up"], ch, g, B)
        with rt.step("gelu"):
            G = gelu_blocks(rt, H, ge)
        with rt.step("down"):
            out.append(linear(rt, G, w["down"], ch, g, B))
    return out


def pre_norm_block(rt, Xs, w, cfgs, ch: Chunks, B, *, attention=None, last=None, norm_input=None, tap=None):
    """`w`: linears.pre_norm_linears. `norm_input(Xs)`: what the LayerNorms read when the residual stream is carried
    rescaled; `tap(name, rows)` sees the ciphertext rows at the hidden-width points (diagnostic)."""
    ops = rt.ops
    ln1, ln2, sm, ge = cfgs
    norm_input = norm_input or (lambda X: X)
    at = (lambda name: lambda rows: tap(name, rows)) if tap else (lambda name: None)
    with rt.step("ln_1"):
        Y = norm_shift(rt, norm_input(Xs), ln1, w["shift1"], ch, B, at("ln1"))
    A, skip = _attention(rt, Y, Xs, w, sm, ch, B, attention, last)
    if tap:
        tap("attn_out", A)
    Xs = _add(ops, A, skip)
    with rt.step("ln_2"):
        Y = norm_shift(rt, norm_input(Xs), ln2, w["shift2"], ch, B, at("ln2"))
    D = _mlp(rt, Y, w, ge, ch, B)
    if tap:
        tap("mlp_out", D)
    return _add(ops, D, Xs)


def post_norm_block(rt, Xs, w, cfgs, ch: Chunks, B, *, site, attention=None, last=None):
    """`w`: linears.post_norm_linears; `site`: the LayerNorm affines' plaintext names ({site[0]}.g, ...)."""
    ln1, ln2, sm, ge = cfgs
    A, skip = _attention(rt, Xs, Xs, w, sm, ch, B, attention, last)
    Y = _add(rt.ops, A, skip)
    with rt.step("ln_1"):
        Xs = norm_affine(rt, Y, ln1, w["g1"], w["b1"], ch, B, site[0])
    Y = _add(rt.ops, _mlp(rt, Xs, w, ge, ch, B), Xs)
    with rt.step("ln_2"):
        return norm_affine(rt, Y, ln2, w["g2"], w["b2"], ch, B, site[1])
