"""One SANA block on the encrypted residual: linear attention, cross-attention to the prompt, GLUMBConv."""
from __future__ import annotations

from perseus.dit.cross_attention import cross_attention
from perseus.dit.depthwise import depthwise3x3
from perseus.dit.linear_attention import linear_attention
from perseus.impl.prefill import join, split

from . import layout as L
from .layout import N, NCH
from .model import BlockWeights


def block(rt, X, bw: BlockWeights, Kb, Vb, nl, lin, b):
    """Block b on the residual X (dit.hidden's Rows or Folded, carried as x / r). `lin(rt, X, Lin, hidden=)` applies a
    linear (dit.linear.Pcmms), `nl` the nonlinear maps (dit.nonlinear.PolyNL)."""
    ops = rt.ops
    _d, B, ch = L.geometry()
    site = f"b{b}"
    with rt.step("ln1"):
        N1 = X.unscale(rt, bw.r, site + ".ln1").norm(rt, nl.ln(site + ".ln1"), ch, B)              # 2 LN
    with rt.step("qkv"):
        Q, K, V = lin(rt, N1, bw.qkv, hidden=True)
    attend = _attend_merged if bw.outm is not None else _attend
    X = attend(rt, X, Q, K, V, bw, Kb, Vb, nl, lin, site)
    with rt.step("ln2"):
        N2 = X.unscale(rt, bw.r, site + ".ln2").norm(rt, nl.ln(site + ".ln2"), ch, B)
    with rt.step("ff_in"):
        U = lin(rt, N2, bw.ff_in)
    with rt.step("act1"):
        # from the PCMM's landing, no hint after it: the single series leaves the conv under the refresh envelope,
        # the plan refreshes after it
        U = [[join(ops, *nl.silu_u2(rt, x, site + ".ff.act1")) for x in row] for row in U]
    with rt.step("dw"):
        U = depthwise3x3(rt, L.IMAGE, U, bw.dw_w, bw.dw_b, site + ".dw")
    ff_div = 1.0 / lin.in_div(bw.ff_out)
    with rt.step("glu"):
        # the gate after the conv, h u taken before its series ends
        P = [[join(ops, *nl.silu_u2(rt, row[6 + k], site + ".ff.act2", mul=split(ops, row[k]), out_scale=ff_div))
              for k in range(6)] for row in U]
    with rt.step("ff_out"):
        F = lin(rt, P, bw.ff_out, hidden=True)
    return X.add(ops, F)


def _attend(rt, X, Q, K, V, bw, Kb, Vb, nl, lin, site):
    """X + attn1 + attn2, each attention's output projected on its own."""
    ops = rt.ops
    with rt.step("attn1"):
        O = linear_attention(rt, L.IMAGE, Q, K, V, bw.wk1, nl, site + ".la", nl.la_delta(site),
                             out_scale=1.0 / lin.in_div(bw.out1))
    with rt.step("out1"):
        A = lin(rt, O, bw.out1, hidden=True)
    X = X.add(ops, A)
    with rt.step("qx"):
        Qx = lin(rt, X, bw.qx)
    with rt.step("attn2"):
        O = cross_attention(rt, Qx, Kb, Vb, bw.wq2, nl, site + ".xa")
    with rt.step("out2"):
        A = lin(rt, O, bw.out2, hidden=True)
    return X.add(ops, A)


def _attend_merged(rt, X, Q, K, V, bw, Kb, Vb, nl, lin, site):
    """The same with attn1's projection merged into attn2's query and output (SANA_ATTN_MERGE, model.py)."""
    from perseus.impl.pcmm import hint_entry
    t = N // NCH
    div = 1.0 / lin.in_div(bw.outm)
    with rt.step("attn1"):
        O = linear_attention(rt, L.IMAGE, Q, K, V, bw.wk1, nl, site + ".la", nl.la_delta(site), out_scale=div)
    O = O.map(lambda o: hint_entry(rt, o, t)).pcmm_rows(rt, t)           # read by both merged linears: hinted once
    with rt.step("qx"):
        Qx = lin(rt, [rx + ro for rx, ro in zip(X.pcmm_rows(rt, t), O)], bw.qxm)
    with rt.step("attn2"):
        O2 = cross_attention(rt, Qx, Kb, Vb, bw.wq2, nl, site + ".xa", out_scale=div)
    with rt.step("out2"):
        A = lin(rt, [ro + ro2 for ro, ro2 in zip(O, O2)], bw.outm, hidden=True)
    return X.add(rt.ops, A)
