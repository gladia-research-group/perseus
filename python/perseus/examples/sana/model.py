"""SANA-Sprint's linears from its checkpoint: the public factors (adaLN modulation, gates, norm weights) folded into
the weights, the channels placed for the blocked layouts.

The residual stream is carried as x / r (r: (D,) per-channel scale, the massive channels' range folded away): the
LayerNorms read r x (one plaintext product), the linears that read the stream carry r on their rows, the linears that
write it carry 1 / r on their columns."""
from __future__ import annotations

import dataclasses

import numpy as np

from perseus.settings import switch_on
from perseus.dit import cross_attention as XA
from perseus.dit.layout import pad, padv
from perseus.dit.linear import Lin

from . import layout as L
from .layout import NCH

MLP, MLP_PAD = 2880, 3072        # GLUMBConv hidden half and its padded width (6 blocks)


@dataclasses.dataclass
class BlockWeights:
    qkv: Lin
    out1: Lin
    qx: Lin
    out2: Lin
    ff_in: Lin
    ff_out: Lin
    wk1: np.ndarray            # attn1.norm_k.weight
    wq2: np.ndarray            # attn2.norm_q.weight
    dw_w: np.ndarray           # (12 NCH, 3, 3) depthwise filters in the ff layout
    dw_b: np.ndarray
    r: np.ndarray              # (D,) residual scale
    qxm: Lin | None = None     # SANA_ATTN_MERGE: qx on [x, attn1 out] (out1 merged in)
    outm: Lin | None = None    # SANA_ATTN_MERGE: out1 + out2 on [attn1 out, attn2 out]


# SANA_ATTN_MERGE=1: the cross-attention reads the residual with no norm, so out1 need not be finished on its own:
# q_x = (x + o1 W1 + b1) Wq + bq = x Wq + o1 (W1 Wq) + (b1 Wq + bq) and x + o1 W1 + o2 W2 + b1 + b2 is ONE linear on
# [o1, o2]: out1's finishes per block (15; 12 folded) go, exact. With SANA_PREDIV_FOLD's "outm" both attention outputs
# take the merged linear's pre-division (attn1 on its reciprocals, attn2 on its unpack mask). Names: {pre}b<k>.qx (W1
# carries the step's gate) and {pre}b<k>.outm; their bands: qx's, and out1's + out2's
ATTN_MERGE = switch_on("SANA_ATTN_MERGE", at_import=True)


def ff_perm():
    """Destination channel (12 blocks) of conv_inverted's 5760 outputs: the value half on blocks 0-5, the gate half
    on blocks 6-11."""
    c = np.arange(2 * MLP)
    return np.where(c < MLP, c, c - MLP + MLP_PAD)


def fold_block(W, b, r, nl, pre="") -> BlockWeights:
    """Block b's linears for the blocked dataflow, from ref.SanaWeights (float64 numpy) at its step's time (`pre`
    names the linears the time enters: hf.step_tag); the producers of the ReLU / SiLU inputs carry the unit forms'
    input scales from `nl` (PolyNL; times 1/2: the split doubles)."""
    t = lambda name: W[f"transformer_blocks.{b}.{name}"].numpy()            # noqa: E731
    D = L.D
    r = np.asarray(r, dtype=np.float64)
    sh1, sc1, g1, sh2, sc2, g2 = (m.numpy() for m in W.modulation(b))
    H3 = 3 * NCH
    uq = 0.5 * nl.relu_unit_scale(f"b{b}.la.q")
    uk = 0.5 * nl.relu_unit_scale(f"b{b}.la.k")
    u1 = 0.5 * nl.silu_unit_scale(f"b{b}.ff.act1")
    u2 = 0.5 * nl.silu_unit_scale(f"b{b}.ff.act2")
    # attn1 q / k / v from 2 LN(x): the modulation on the rows, norm_q.weight on q's columns
    # k carries norm_k.weight (and the unit scale): its ReLU reads the projection directly, the RMS scale after
    M = np.concatenate([t("attn1.to_q.weight").T * t("attn1.norm_q.weight") * uq,
                        t("attn1.to_k.weight").T * t("attn1.norm_k.weight") * uk, t("attn1.to_v.weight").T], 1)
    cols = np.concatenate([np.arange(D), H3 + np.arange(D), 2 * H3 + np.arange(D)])
    qkv = Lin(f"{pre}b{b}.qkv", pad((1 + sc1)[:, None] * M, H3, 3 * H3, None, cols), padv(sh1 @ M, 3 * H3, cols), 0.5)
    out1 = Lin(f"{pre}b{b}.out1", pad(t("attn1.to_out.0.weight").T * (g1 / r), H3, H3),
               padv(t("attn1.to_out.0.bias") * g1 / r, H3))
    xp = XA.xhead_perm()
    wq2 = t("attn2.norm_q.weight")
    qx = Lin(f"b{b}.qx", pad(r[:, None] * t("attn2.to_q.weight").T * wq2, H3, 4 * NCH, None, xp),
             padv(t("attn2.to_q.bias") * wq2, 4 * NCH, xp))
    out2 = Lin(f"b{b}.out2", pad(t("attn2.to_out.0.weight").T / r, 4 * NCH, H3, xp, None),
               padv(t("attn2.to_out.0.bias") / r, H3))
    fp = ff_perm()
    Wi = t("ff.conv_inverted.weight")[:, :, 0, 0].T                          # (D, 5760)
    ff_in = Lin(f"{pre}b{b}.ff_in", pad((1 + sc2)[:, None] * Wi * u1, H3, 12 * NCH, None, fp),
                padv((sh2 @ Wi + t("ff.conv_inverted.bias")) * u1, 12 * NCH, fp), 0.5)
    ff_out = Lin(f"{pre}b{b}.ff_out", pad(t("ff.conv_point.weight")[:, :, 0, 0].T * (g2 / r), 6 * NCH, H3),
                 np.zeros(H3), 0.5)                                     # its input: 2 h silu(g)
    dw = np.zeros((12 * NCH, 3, 3))
    dw[fp] = t("ff.conv_depth.weight")[:, 0]
    dwb = padv(t("ff.conv_depth.bias"), 12 * NCH, fp)
    dw[6 * NCH:] *= u2                                                    # the gate half feeds act2
    dwb[6 * NCH:] *= u2
    qxm = outm = None
    if ATTN_MERGE:
        qxm = Lin(f"{pre}b{b}.qx", np.vstack([qx.W, out1.W @ qx.W]), qx.b + out1.b @ qx.W)
        outm = Lin(f"{pre}b{b}.outm", np.vstack([out1.W, out2.W]), out1.b + out2.b)
        qxm.row_div = [(slice(H3, 2 * H3), outm)]       # attn1's output arrives divided by outm's pre-division
    return BlockWeights(qkv, out1, qx, out2, ff_in, ff_out, t("attn1.norm_k.weight") * uk, wq2, dw, dwb, r, qxm, outm)


def text_lins(W, b):
    """Block b's cross-attention k / v linears on the caption rows (3 blocks in, x-head layout out): k carries
    norm_k.weight on its columns (the RMS statistic reads 1 / w)."""
    t = lambda name: W[f"transformer_blocks.{b}.{name}"].numpy()            # noqa: E731
    xp = XA.xhead_perm()
    wk = t("attn2.norm_k.weight")
    H3 = 3 * NCH
    k = Lin(f"b{b}.tk", pad(t("attn2.to_k.weight").T * wk, H3, 4 * NCH, None, xp),
              padv(t("attn2.to_k.bias") * wk, 4 * NCH, xp))
    v = Lin(f"b{b}.tv", pad(t("attn2.to_v.weight").T, H3, 4 * NCH, None, xp),
              padv(t("attn2.to_v.bias"), 4 * NCH, xp))
    return k, v, wk


def bos_rows(W, b, txt_bos):
    """The cross-attention key / value rows of block b for BOS (D,): public, a Pt per channel block (x-head layout,
    lane-broadcast)."""
    t = lambda name: W[f"transformer_blocks.{b}.{name}"].numpy()            # noqa: E731
    txt = txt_bos[None]
    k = txt @ t("attn2.to_k.weight").T + t("attn2.to_k.bias")
    v = txt @ t("attn2.to_v.weight").T + t("attn2.to_v.bias")
    k = k / np.sqrt((k * k).mean(-1, keepdims=True) + 1e-5) * t("attn2.norm_k.weight") / np.sqrt(XA.DX)
    xp = XA.xhead_perm()
    return tuple([XA.Pt(x, (f"b{b}.{tag}", 0, i)) for i, x in enumerate(XA.bcast_rows(padv(r[0], 4 * NCH, xp), 4))]
                 for tag, r in (("k", k), ("v", v)))


def embed_lin(W, r):
    """The patch embedding, onto the stream's 1 / r."""
    Wp = W["patch_embed.proj.weight"][:, :, 0, 0].numpy().T / r        # (32, D)
    return Lin("embed", pad(Wp, NCH, 3 * NCH), padv(W["patch_embed.proj.bias"].numpy() / r, 3 * NCH))


def out_lin(W, c=1.0, name="out"):
    """norm_out's modulation and proj_out on 2 LN(x), times c: 3 blocks in, 1 block out (32 channels)."""
    shift, scale = (v.numpy() for v in W.out_modulation())
    Wp = W["proj_out.weight"].numpy().T * c                            # (D, 32)
    return Lin(name, pad((1 + scale)[:, None] * Wp, 3 * NCH, NCH),
               padv(shift @ Wp + W["proj_out.bias"].numpy() * c, NCH), 0.5)


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)
