"""q.K^T and P.V one offset pair at a time: `direct`, or with the pairs' reductions `packed` (PF_ATTN_PACK).

A group is one or two offsets (u, key chunk, lane offset) of `scores._offsets`; QL / PL hold a value per query set, SL
their score ciphertexts, filled in place."""
from __future__ import annotations

import numpy as np

from ..poly import rotsum
from .operands import Operands
from .scores import _score_valid


def place(at: Operands, c, pre, dst, ct, parts, tag):
    """ct times the block masks of `parts` [(m, blk, coef)], accumulated into dst[m]."""
    d = at.d

    def smask(m, blk, coef):
        def build():
            valid = _score_valid(d, at.ch, c, m, pre)
            return np.where(valid & (np.arange(d.N) // d.tH == blk), coef, 0.0)
        return build
    by_m = {}
    for m, blk, coef in parts:
        by_m.setdefault(m, []).append((blk, coef))
    for m, lst in by_m.items():
        builds = [smask(m, blk, coef) for blk, coef in lst]
        key = (tag, c, m, tuple((blk, complex(coef)) for blk, coef in lst)) + at.ch.key_tag + (pre,)
        v = at.rt.mult_mask(ct, key, lambda builds=builds: sum(b() for b in builds))
        if dst[m] is None:
            dst[m] = v
        else:
            at.ops.inplace_add(dst[m], v)


def qkt_direct(at: Operands, c, QL, SL, groups, pre, half):
    """Each group's product summed over the head dimension and placed on its score blocks; `half`: the scores' scale
    before their cleanse."""
    ops, d = at.ops, at.d
    for grp in groups:
        kc = at.pair("K", c, grp)
        for Q, S in zip(QL, SL):
            s = rotsum(ops, ops.mult(Q[c], kc), d.tH, d.N)
            coefs = (half * at.gscale, -0.5j * at.gscale)
            place(at, c, pre, S, s, [(*divmod(u, d.d_head), coefs[i]) for i, (u, _, _) in enumerate(grp)], "pf.qkt")


def pv_direct(at: Operands, c, PL, groups, accs):
    """Each group's probabilities selected, broadcast over the head dimension and multiplied by V, added to accs."""
    rt, ops, d = at.rt, at.ops, at.d
    for grp in groups:
        pbs = []
        for P in PL:
            sel = [None] * len(P)
            coefs = (0.5, -0.5j)
            for i, (u, _, _) in enumerate(grp):
                m, blk = divmod(u, d.d_head)
                mk = lambda blk=blk, cf=coefs[i]: np.where(np.arange(d.N) // d.tH == blk, cf, 0.0)
                v = rt.mult_mask(P[m], ("pf.bsel", blk, complex(coefs[i])), mk)
                if sel[m] is None:
                    sel[m] = v
                else:
                    ops.inplace_add(sel[m], v)
            pb = None
            for v in sel:
                if v is not None:
                    pb = v if pb is None else ops.add(pb, v)
            pbs.append(rotsum(ops, pb, d.tH, d.N))
        vc = at.pair("V", c, grp)
        for i, pb in enumerate(pbs):
            prod = ops.mult(pb, vc)
            if accs[i] is None:
                accs[i] = prod
            else:
                ops.inplace_add(accs[i], prod)


def unpack_window(at: Operands, y, a):
    """Window a of y broadcast over the nw windows."""
    d, W = at.d, at.W
    return rotsum(at.ops, at.rt.mult_mask(y, ("pf.vup", a, W), lambda: at.win_mask(a, W - 1)), W * d.tH, d.N)


def qkt_packed(at: Operands, c, QL, SL, groups, pre):
    """Pair products summed over the nw windows (leaf ladder), packed one per window, summed inside the windows,
    shifted to their score blocks with the real / imaginary parts split to u, u + 1 (per query set of QL)."""
    rt, ops, d, W = at.rt, at.ops, at.d, at.W
    by = {}
    for grp in groups:
        u = grp[0][0]
        m, r = divmod(u, d.d_head)
        a, o = divmod(r, W)
        kc = at.pair("K", c, grp)
        for i, Q in enumerate(QL):
            p = rotsum(ops, ops.mult(Q[c], kc), W * d.tH, d.N)
            v = rt.mult_mask(p, ("pf.qpk", a, W), lambda a=a: at.win_mask(a))
            if (i, m, o) in by:
                ops.inplace_add(by[(i, m, o)], v)
            else:
                by[(i, m, o)] = v
    for (i, m, o), w in sorted(by.items()):
        S = SL[i]
        w = rotsum(ops, w, d.tH, W * d.tH)

        def build(sh, coef, m=m):
            valid = np.roll(_score_valid(d, at.ch, c, m, pre), -sh * d.tH)
            return np.where(at.start & valid, coef, 0.0)
        for sh, coef in ((o, 0.5 * at.gscale), (o + 1, -0.5j * at.gscale)):
            x = rt.mult_mask(w, ("pf.qpl", c, m, sh, W, complex(coef)) + at.ch.key_tag + (pre,),
                             lambda sh=sh, coef=coef: build(sh, coef))
            if sh:
                x = ops.rotate(x, d.N - sh * d.tH)
            if S[m] is None:
                S[m] = x
            else:
                ops.inplace_add(S[m], x)


def pv_packed(at: Operands, c, PL, groups):
    """Inverse of qkt_packed: each pair's 0.5 p_u - 0.5i p_(u+1) moved to its window's first block, broadcast over
    the window, unpacked per window and broadcast over the nw windows (leaf ladder); per query set of PL
    sum_pairs pb * vc."""
    rt, ops, d, W = at.rt, at.ops, at.d, at.W
    accs = [None] * len(PL)
    by = {}
    for grp in groups:
        u = grp[0][0]
        m, r = divmod(u, d.d_head)
        a, o = divmod(r, W)
        by.setdefault((m, o), []).append((a, grp))
    for (m, o), items in sorted(by.items()):
        ys = []
        for P in PL:
            y = None
            for sh, coef in ((o, 0.5), (o + 1, -0.5j)):
                x = P[m] if sh == 0 else ops.rotate(P[m], sh * d.tH)
                x = rt.mult_mask(x, ("pf.vpk", W, complex(coef)), lambda coef=coef: np.where(at.start, coef, 0.0))
                y = x if y is None else ops.add(y, x)
            ys.append(rotsum(ops, y, d.tH, W * d.tH))
        for a, grp in items:
            pbs = [unpack_window(at, y, a) for y in ys]
            vc = at.pair("V", c, grp)
            for i, pb in enumerate(pbs):
                prod = ops.mult(pb, vc)
                if accs[i] is None:
                    accs[i] = prod
                else:
                    ops.inplace_add(accs[i], prod)
    return accs
