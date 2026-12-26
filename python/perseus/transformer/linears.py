"""A block's linears in the channel-blocked layout, as PCMMs (impl/pcmm.py): the fused QKV, the out projection, the
MLP's up and down, with the LayerNorm affines folded in (pre-norm) or beside them (post-norm)."""
from __future__ import annotations

import numpy as np

from perseus.impl.pcmm import PcmmLinear, band_shift
from perseus.settings import switch, switch_on

from . import weights as W

# PF_QKV_PACK=1: the last head group's K and V share one PCMM output when its real heads fill at most half of it
# (GPT-2: heads 8-11 in a group of 8): V's heads ride K's padding heads, a rotation by half a group brings them home
_QKV_PACK = switch_on("PF_QKV_PACK", at_import=True)


def _kv_packed(B):
    return _QKV_PACK and switch("PF_ATTN", "") != "ccmm" and 2 * B.group_dims(B.K - 1).H_real <= B.hg


def _pack_kv(B, k_cols, v_cols, k_vec, v_vec):
    """K's and V's last channel blocks as one: V's heads half a group up, on K's (zero) padding heads."""
    n, h2 = B.nch, B.hg // 2
    lo = (B.K - 1) * n
    r = np.arange(n)
    src = lo + r[r % B.hg < h2]
    k_cols, k_vec = k_cols.copy(), k_vec.copy()
    k_cols[:, src + h2] += v_cols[:, src]
    k_vec[src + h2] += v_vec[src]
    return k_cols, v_cols[:, :lo], k_vec, v_vec[:lo]


def qkv_encode(B, m):
    """The fused QKV linear's columns and bias in head-grouped order, K | V | Q (PF_QKV_PACK: V's last block on K's)."""
    k_cols, v_cols = B.group_cols(m.K), B.group_cols(m.V)
    k_vec, v_vec = B.group_vec(m.bk), B.group_vec(m.bv)
    if _kv_packed(B):
        k_cols, v_cols, k_vec, v_vec = _pack_kv(B, k_cols, v_cols, k_vec, v_vec)
    return np.hstack([k_cols, v_cols, B.group_cols(m.Q)]), np.concatenate([k_vec, v_vec, B.group_vec(m.bq)])


def qkv_split(rt, o, B):
    """(K, V, Q) blocks of the fused QKV linear's output (PF_QKV_PACK: V's last block rides K's, half a group up)."""
    K = B.K
    if _kv_packed(B):
        o = o[:2 * K - 1] + [rt.ops.rotate(o[K - 1], B.hg // 2 * B.t)] + o[2 * K - 1:]
    return o[:K], o[K:2 * K], o[2 * K:]


def pcmm(name, Wm, B, scale, bias=None):
    return PcmmLinear.encode(Wm, B.t, scale, bias, shift=band_shift(name), name=name)


def pre_norm_linears(store, cfgs, b, d, B, folded, fold=(True, True), residual=None):
    """Block b's linears with each LayerNorm's gain folded into the linear after it, plus its bias as the normalised
    input's shift. Scales (blocks.pre_norm_block): the norm hands 2 (LN + shift), so QKV and up read at 1/4; `folded`:
    whether an activation's 1 / xmax rides the up-projection (GELU_FOLD). `residual`: gains (hid,) of a residual stream
    carried rescaled (ViT's massive channels), put on the linears that write it."""
    m = W.block_matrices(store, cfgs, b, d, *fold)
    qkv, bqkv = qkv_encode(B, m)
    up, bup, down = W.mlp_order(m, cfgs.block(b)[3], d.E_real, B.nch, folded)
    out, bo, bdown = B.group_rows(m.O), m.bo, 2.0 * m.bdown
    if residual is not None:
        out, bo, down, bdown = out * residual, bo * residual, down * residual, bdown * residual
    return {"qkv": pcmm(f"b{b}.qkv", qkv, B, 0.25, 2.0 * bqkv),
            "out": pcmm(f"b{b}.out", out, B, 1.0, bo),
            "up": pcmm(f"b{b}.up", up, B, 0.25, 2.0 * bup),
            "down": pcmm(f"b{b}.down", down, B, 0.5, bdown),
            "shift1": W.ln_input_shift(m.g1, m.b1, d.dim) if fold[0] else None,
            "shift2": W.ln_input_shift(m.g2, m.b2, d.dim) if fold[1] else None}


def post_norm_linears(store, cfgs, b, d, B, folded):
    """Block b's linears with the LayerNorms' affines (descaled) beside them: a post-norm LayerNorm's output is the next
    residual, so its gain has no linear to fold into."""
    m = W.block_matrices(store, cfgs, b, d, fold_ln1=False, fold_ln2=False)
    qkv, bqkv = qkv_encode(B, m)
    up, bup, down = W.mlp_order(m, cfgs.block(b)[3], d.E_real, B.nch, folded)
    return {"qkv": pcmm(f"b{b}.qkv", qkv, B, 0.5, bqkv),
            "out": pcmm(f"b{b}.out", B.group_rows(m.O), B, 1.0, m.bo),
            "up": pcmm(f"b{b}.up", up, B, 0.5, bup),
            "down": pcmm(f"b{b}.down", down, B, 0.5, 2.0 * m.bdown),
            "g1": m.g1, "b1": m.b1, "g2": m.g2, "b2": m.b2}
