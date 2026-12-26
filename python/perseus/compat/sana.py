"""SANA's earlier names: examples.sana's kernels, layout, nl, model, impl and text (the folded width: sana_fold.py).

The kernels were written for the one image grid (examples.sana.layout); they are perseus.dit's now, which take it as an
argument. `softmax_masked`, `softmax_pair` (any lane count), `text_keys`, `dense_lin`, `KN_unscale` and `decode` have no
newer form: the earlier code."""
from __future__ import annotations

import inspect
import zlib

import numpy as np

from perseus.dit import cross_attention as XA
from perseus.dit import depthwise, in_head, linear, linear_attention as LA, nonlinear, packed, text_rows
from perseus.dit.hidden import DIM as D_REAL, Rows
from perseus.dit.layout import LANES, N, NCH, padv
from perseus.dit.refresh import GUARD, Room, joint_force
from perseus.dit.text_rows import GL, GNCH, decode_image_lanes as decode_sana  # noqa: F401
from perseus.examples.sana import layout as L
from perseus.examples.sana import model as M
from perseus.examples.sana import text as TX
from perseus.examples.sana.block import block as _block
from perseus.impl.prefill import join, split

TIGHT, VALID, col_of_lane = L.IMAGE.tight, L.IMAGE.valid, L.IMAGE.col_of_lane
PCMM_ROOM, REFRESH_ROOM = 11, 6     # products a PCMM output / a refresh leaves below the guard (level 48)


# ── nl ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

class PolyNL(nonlinear.PolyNL):
    """dit.nonlinear.PolyNL with the earlier arguments: `room` (never read), exp's `folded`."""

    def relu_u(self, rt, u, site, room=None):
        return super().relu_u(rt, u, site)

    def relu_u2(self, rt, ua, ub, site, room=None, mul=None, tail=0):
        return super().relu_u2(rt, ua, ub, site, mul=mul, tail=tail)

    def silu_u2(self, rt, x, site, room=None, mul=None, out_scale=1.0):
        return super().silu_u2(rt, x, site, mul=mul, out_scale=out_scale)

    def exp(self, rt, x, site, folded=False, prescaled=False):
        """`folded`: x is already the series' [-1, 1] variable (the producer folded the domain map)."""
        if not folded:
            return super().exp(rt, x, site, prescaled=prescaled)
        p = self.cfg["exp"][site]
        if prescaled:
            sh = (p["a"] + p["b"]) / (p["b"] - p["a"])
            x = rt.ops.add(x, -sh) if sh != 0.0 else x
        return nonlinear.eval_chebyshev(rt.ops, Room(rt).need(x, p["cheb"], 2), p["cheb"], -1.0, 1.0)


class Hooks:
    """A caller's nl for the new kernels: its relu_u, relu_u2 and silu_u2 still get their `room` if they take one."""

    def __init__(self, nl, room=10):
        self._nl, self._room = nl, room

    def __getattr__(self, name):
        f = getattr(self._nl, name)
        if name not in ("relu_u", "relu_u2", "silu_u2") or "room" not in inspect.signature(f).parameters:
            return f

        def hook(*a, **kw):
            silu = PCMM_ROOM if kw.get("mul") is None else REFRESH_ROOM - 1
            return f(*a, room=silu if name == "silu_u2" else self._room, **kw)
        return hook


# ── kernels ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def depthwise3x3(rt, U, w, bias, site):
    return depthwise.depthwise3x3(rt, L.IMAGE, U, w, bias, site)


def dw_rotations():
    return depthwise.rotations(L.IMAGE)


def s_sums(rt, pairs, site, sigma):
    return in_head.s_sums(rt, pairs, site, sigma)


def head_total(rt, x, site, scale=1.0):
    return packed.head_total(rt, x, in_head.DH, site, scale)


def token_stat(rt, Xh, inv_w, site, row0=None):
    return packed.token_stat(rt, Xh, inv_w, D_REAL, site, row0)


def linear_attention(rt, Q, K, V, wk, nl, site, delta=1e-15, out_scale=1.0):
    return LA.linear_attention(rt, L.IMAGE, Q, K, V, wk, Hooks(nl), site, delta, out_scale)


def relu_packed(rt, xs, nl, site, room, mul=None):
    return LA._relu_packed(rt, xs, Hooks(nl, room), site, mul)


def _group_heads(J, lanes):
    """1 on the first channel of each aligned J-channel group."""
    return np.repeat((np.arange(N // lanes) % J == 0).astype(float), lanes)


def softmax_masked(rt, S, vmask, J, nl, site, lanes=LANES, exp_folded=False):
    """Softmax over each aligned J-channel group of the real scores S where `vmask` (lane x channel: a causal row) is
    set: exp((s - c) 2^-r) by nl.exp, then r rounds p <- p^2 / sum p^2 (nl.recip), the division first by the group
    sum. `lanes`: the layout's token lanes (N / lanes channels per block); `exp_folded`: S is the exp's variable."""
    ops = rt.ops
    first = _group_heads(J, lanes)
    tag = zlib.crc32(vmask.tobytes())                      # stable across processes (hash(bytes) is salted)

    def group_sum(x, i):
        s = ops.rotate_and_sum(x, lanes, J * lanes)
        s = rt.mult_mask(s, (site, "gsum", J, i), lambda: first)
        return ops.rotate_and_sum(s, -lanes, J * lanes)
    z = nl.exp(rt, S, site + ".exp", **({"folded": True} if exp_folded else {}))
    z = rt.mult_mask(z, (site, "valid", tag), lambda: vmask)
    p = ops.mult(z, nl.recip(rt, group_sum(z, 0), site + ".sum0"))
    for i in range(nl.sm_rounds(site)):
        q = ops.square(p)
        p = ops.mult(q, nl.recip(rt, group_sum(q, i + 1), f"{site}.sum{i + 1}"))
    return p


def softmax_pair(rt, a, b, valid, J, nl, site, lanes=LANES, exp_prescaled=False):
    """dit.softmax.softmax_pair on a layout of `lanes` token lanes."""
    ops = rt.ops
    first = _group_heads(J, lanes)
    vtag = zlib.crc32(valid.tobytes())

    def norm(xa, xb, c, i):
        """(xa, xb) / their group sums: xa, xb carry c times the true values; returns half the normalized pair."""
        s = ops.rotate_and_sum(join(ops, xa, xb), lanes, J * lanes)
        s = rt.mult_mask(s, (site, "gsum", J, i), lambda: first)
        s = ops.rotate_and_sum(s, -lanes, J * lanes)
        need = nl.recip_cost(f"{site}.sum{i}")
        if need is not None:
            s = Room(rt).need(s, *need)
        da, db = split(ops, s)                                      # 2 c sum
        return (ops.mult(xa, nl.recip(rt, da, f"{site}.sum{i}", 2.0 * c)),
                ops.mult(xb, nl.recip(rt, db, f"{site}.sum{i}", 2.0 * c)))
    za, zb = (rt.mult_mask(nl.exp(rt, x, site + ".exp", prescaled=exp_prescaled), (site, "valid", vtag),
                           lambda: valid) for x in (a, b))
    pa, pb = norm(za, zb, 1.0, 0)
    c = 0.5
    for i in range(nl.sm_rounds(site)):
        # p's refresh on the join where the round (the square, the reciprocal's product) does not fit
        if ops.level(pa) + 4 + (2 if ops.noise_deg(pa) > 1 else 0) > GUARD:
            pa, pb = split(ops, ops.bootstrap(join(ops, pa, pb)) if joint_force()
                           else ops.bootstrap_hint(join(ops, pa, pb), GUARD - 4, True))
            c *= 2.0
        pa, pb = norm(ops.square(pa), ops.square(pb), c * c, i + 1)
        c = 0.5
    return ops.add(pa, pa), ops.add(pb, pb)


# ── model, impl ─────────────────────────────────────────────────────────────────────────────────────────────────────

def dense_lin(rt, X, lin):
    """The mirror's linear: decode, product, encode (NumpyOps only)."""
    if lin.nch != NCH:                      # tokens on the real lanes of N / nch (the text layout), X[g][k]
        t = N // lin.nch
        out = []
        for row in X:
            rows = np.concatenate([np.asarray(c).reshape(lin.nch, t).T for c in row], 1)
            y = (lin.in_scale * rows) @ lin.W + lin.b
            out.append([np.ascontiguousarray(y[:, k * lin.nch:(k + 1) * lin.nch].T.reshape(N))
                        for k in range(lin.n_out)])
        return out
    return L.encode((lin.in_scale * L.decode(X)) @ lin.W + lin.b, lin.n_out)


def text_keys(W, b, txt, enc, r=None, msc=1.0):
    """Block b's cross-attention key / value rows from the text rows txt (n, D) (float64, the plaintext side of the
    mirror): (Kb, Vb) per key in x-head layout, lane-broadcast; rows not in `enc` (BOS) as public Pt. `msc`: the keys
    divided by it (cross_attention.xa_scale's M)."""
    t = lambda name: W[f"transformer_blocks.{b}.{name}"].numpy()            # noqa: E731
    k = txt @ t("attn2.to_k.weight").T + t("attn2.to_k.bias")
    v = txt @ t("attn2.to_v.weight").T + t("attn2.to_v.bias")
    k = k / np.sqrt((k * k).mean(-1, keepdims=True) + 1e-5) * t("attn2.norm_k.weight") / (np.sqrt(XA.DX) * msc)
    xp = XA.xhead_perm()

    def rows(m, tag):
        out = []
        for j in range(len(txt)):
            row = XA.bcast_rows(padv(m[j], 4 * NCH, xp), 4)
            out.append([x.astype(complex) if enc[j] else XA.Pt(x, (f"b{b}.{tag}", j, i)) for i, x in enumerate(row)])
        return out
    return rows(k, "k"), rows(v, "v")


class RowLin:
    """A caller's `lin(rt, X, Lin)` for the new block: hidden outputs split into tensors, in_div 1 if it has none."""

    def __init__(self, lin):
        self.lin = lin

    def in_div(self, w):
        return self.lin.in_div(w) if hasattr(self.lin, "in_div") else 1.0

    def __call__(self, rt, X, w, hidden=False):
        out = self.lin(rt, X, w)
        if not hidden:
            return out
        ts = [Rows(row[m:m + 3] for row in out) for m in range(0, w.n_out, 3)]
        return ts[0] if len(ts) == 1 else ts


def block(rt, X, bw, Kb, Vb, nl, lin, b):
    """One SANA block on the residual X[g][k] (3 blocks, carried as x / r)."""
    return _block(rt, Rows(X), bw, Kb, Vb, Hooks(nl), RowLin(lin), b)


class Pcmms(linear.Pcmms):
    """dit.linear.Pcmms with the earlier arguments: `t` (never read), `fold_out` for `hidden`."""

    def __init__(self, t=LANES):
        super().__init__()
        self.t = t

    def __call__(self, rt, X, lin, lanes=None, fold_out=False, hidden=False):
        from .sana_fold import as_fh
        out = super().__call__(rt, X, lin, lanes, hidden, fold_out)
        return [as_fh(y) for y in out] if isinstance(out, list) and not isinstance(out, Rows) else as_fh(out)


def text_kv(rt, T, W, b, nl, lin, n_tok, bos_kb, bos_vb):
    """(Kb, Vb) for block b: the BOS row's (public) then one lane-broadcast row per prompt token (lane j of T)."""
    lk, lv, wk = M.text_lins(W, b)
    K = lin(rt, [T], lk, (n_tok, 0))[0]
    V = lin(rt, [T], lv, (n_tok, 0))[0]
    return XA.prompt_rows(rt, K, V, wk, nl, f"b{b}.xa", n_tok, bos_kb, bos_vb)


# ── text ────────────────────────────────────────────────────────────────────────────────────────────────────────────

def decode(cts, n, C=None):
    x = np.concatenate([np.asarray(c).real.reshape(GNCH, GL).T for c in cts], 1)[:n]
    return x if C is None else x[:, :C]


def KN_unscale(rt, X, r, site):
    """X (one row of blocks) times r per channel: the norm's true input."""
    if r is None or np.all(r == 1.0):
        return X
    rv = padv(r, TX.HB * GNCH)
    return [rt.mult_mask(x, (site, "unscale", i), lambda i=i: TX.gvec(np.ones(GL), rv[i * GNCH:(i + 1) * GNCH]))
            for i, x in enumerate(X)]


def caption(rt, X, *args, **kw):
    """text.caption_stage(rt, X, Wg, Ws, n_tok, nl, lin), or with X carried as x / r: (rt, X, r, Wg, ...)."""
    if len(args) + len(kw) == 6:
        r, args = (kw.pop("r"), args) if "r" in kw else (args[0], args[1:])
        with rt.step("g.norm"):
            X = KN_unscale(rt, X, r, "g.norm")
    return TX.caption_stage(rt, X, *args, **kw)


def to_sana(rt, T, n_tok, C=1152):
    return text_rows.to_image_lanes(rt, T, n_tok, C)
