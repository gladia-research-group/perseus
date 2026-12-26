"""The caption stage: Gemma-2's final norm, caption_projection and caption_norm on the prompt rows (dit.text_rows'
layout, which the general encoder decoder/encoder.py runs the 26 Gemma-2 layers on), then their relayout to the image
tokens' lanes."""
from __future__ import annotations

import numpy as np

from perseus.dit.layout import N, NCH, pad, padv
from perseus.dit.linear import Lin
from perseus.dit.text_rows import GL, GNCH, gvec, to_image_lanes
from perseus.impl.prefill import split

D, FF = 2304, 9216                   # Gemma-2-2B's residual and MLP widths
DC = 1152                            # the caption's (SANA's)
FB = -(-FF // GNCH)
HB = -(-D // GNCH)                   # the residual stream's blocks
C1 = -(-DC // GNCH)                  # the caption's blocks


def geometry(n_tok):
    from perseus.impl.blocked import Blocks
    from perseus.impl.layout import Dims
    from perseus.impl.prefill import Chunks
    d = Dims(N, HB * GNCH, D, HB * GNCH // 64, D // 64, 2 * FB * GNCH, 2 * FF)
    B = Blocks(d, GNCH)
    return d, B, Chunks(n_tok, B.t)


def caption_lins(Wg, Ws):
    """Gemma's final norm (1 + w) folded into caption_projection.linear_1 (input 2 rms(x): in_scale 0.5), then
    linear_2; both onto the C1-block caption rows (the text layout)."""
    w_n = 1.0 + np.asarray(Wg["norm.weight"], dtype=np.float64)
    H1 = C1 * GNCH
    l1 = Lin("cap.l1", pad(Ws["caption_projection.linear_1.weight"].numpy().T * w_n[:, None], HB * GNCH, H1),
             padv(Ws["caption_projection.linear_1.bias"].numpy(), H1), 0.5, GNCH)
    l2 = Lin("cap.l2", pad(Ws["caption_projection.linear_2.weight"].numpy().T, H1, H1),
             padv(Ws["caption_projection.linear_2.bias"].numpy(), H1), 1.0, GNCH)
    return l1, l2


def caption_stage(rt, X, Wg, Ws, n_tok, nl, lin):
    """Gemma's final norm, caption_projection and caption_norm on the prompt rows X (HB blocks): SANA's text
    rows T (3 blocks of the image's layout, the prompt tokens on the real lanes)."""
    from perseus.impl.blocked import Blocks, norm_blocked
    from perseus.impl.layout import Dims
    from perseus.impl.prefill import Chunks
    ops = rt.ops
    _d, B, ch = geometry(n_tok)
    l1, l2 = caption_lins(Wg, Ws)
    with rt.step("g.norm"):
        Hn = norm_blocked(rt, [X], nl.ln("g.norm"), ch, B, rms=True)[0]
    with rt.step("cap.l1"):
        U = lin(rt, [Hn], l1)[0]
    with rt.step("cap.act"):
        U = [nl.gelu_tanh(rt, split(ops, u)[0], "caption.act", 0.5) for u in U]
    with rt.step("cap.l2"):
        U = lin(rt, [U], l2)[0]
    B1 = Blocks(Dims(N, C1 * GNCH, DC, C1 * GNCH // 64, 18, 12 * NCH, 5760), GNCH)
    with rt.step("cap.norm"):
        T = norm_blocked(rt, [U], nl.ln("caption.norm"), Chunks(n_tok, B1.t), B1, rms=True)[0]
    w = padv(Ws["caption_norm.weight"].numpy() / 2.0, C1 * GNCH)
    T = [rt.mult_mask(t, ("cap.norm.w", i), lambda i=i: gvec(np.ones(GL), w[i * GNCH:(i + 1) * GNCH]))
         for i, t in enumerate(T)]
    with rt.step("cap.relayout"):
        return to_image_lanes(rt, T, n_tok, DC)


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)
