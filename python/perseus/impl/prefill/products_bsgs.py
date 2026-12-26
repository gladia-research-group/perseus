"""q.K^T and P.V with the lane offsets split into baby and giant steps (PF_ATTN_BSGS), the windows' ladders traded for
rotations per window where PF_ATTN_WROT asks for it. Arguments as in `products`."""
from __future__ import annotations

import numpy as np

from ..poly import rotsum
from .operands import Operands
from .products import unpack_window
from .scores import _score_valid
from .switches import _WROT


def _full_steps(at: Operands, groups, bits):
    """PF_ATTN_WROT: {(m, g): (cp, {a: grp})} when every giant step of every score ciphertext holds all nw pairs
    of one key chunk (else None: the per-product ladders)."""
    if not _WROT & bits:
        return None
    out = {}
    for grp in groups:
        u, cp, _ = grp[0]
        m, r = divmod(u, at.d.d_head)
        g, b = divmod(r, at.Bb)
        if b % 2 or len(grp) != 2 or any(cp_ != cp for _, cp_, _ in grp):
            return None
        cp0, items = out.setdefault((m, g), (cp, {}))
        if cp0 != cp or b // 2 in items:
            return None
        items[b // 2] = grp
    if not out or any(sorted(items) != list(range(at.nw)) for _, items in out.values()):
        return None
    return out


def _window_sum(at: Operands, name, c, cp, items, w, mkey, mbuild):
    """K~_w / V~_w of key chunk cp for query chunk c: sum_a mask_(a, w) (baby(b) + i baby(b + 1))."""
    key = (name, c, cp, w)
    if key not in at.wsums:
        cts, keys, builds = [], [], []
        for a in range(at.nw):
            cts.append(at.baby_pair(name, c, items[a]))
            v = mkey(a, w)
            keys.append(v)
            builds.append(mbuild(v))
        at.wsums[key] = at.rt.mult_mask_sum(cts, keys, builds)
    return at.wsums[key]


def _giant_query(at: Operands, Q, c, gl, cy):
    """Q's chunk c moved by giant lane step gl (cy: cyclic)."""
    tag, d = ("Q", at.qset[id(Q)], c), at.d
    if not cy:
        return at.rot_of(tag, Q[c], at.Bb * gl)
    return at.cyc(tag, Q[c], d.t - at.Bb * gl, "pf.qrot")


def _qkt_windows(at: Operands, c, QL, steps):
    """({(query set, m, g): packed products}, {(m, g): (lane step, cyclic)}) of the giant steps `steps`: window v of
    K~_w holds kc_(v - w), so q K~_w rotated by w windows puts each pair's window sum on its window."""
    ops, d, nw, W, Bb = at.ops, at.d, at.nw, at.W, at.Bb
    by, lanes = {}, {}
    for (m, g), (cp, items) in sorted(steps.items()):
        gl = (Bb * g % d.t) // Bb
        cy = cp != c or at.ch.bidir
        lanes[(m, g)] = (gl, cy)
        kts = [_window_sum(at, "K", c, cp, items, w, lambda a, w: ("pf.qpk", (a + w) % nw, W),
                           lambda v: (lambda v=v: at.win_mask(v[1]))) for w in range(nw)]
        if _WROT & 16:
            # rot_w(q K~_w) = rot_w(q) rot_w(K~_w): K~_w rotated once per key chunk, q once per giant step
            # (shared by the score ciphertexts), the giant step's nw products one sum (exec.mult_sum)
            kts = [kts[0]] + [at.rot_of(("Kw", c, cp, w), kts[w], w * W * d.tH) for w in range(1, nw)]
        for i, Q in enumerate(QL):
            qg = _giant_query(at, Q, c, gl, cy)
            if _WROT & 16:
                tag = ("Qg", at.qset[id(Q)], c, cy, gl)
                at.prime(tag, qg, [w * W * d.tH for w in range(1, nw)])
                acc = ops.mult(qg, kts[0])
                for w in range(1, nw):
                    acc = ops.add(acc, ops.mult(at.rot_of(tag, qg, w * W * d.tH), kts[w]))
            else:
                acc = ops.mult(qg, kts[0])
                for w in range(1, nw):
                    acc = ops.add(acc, ops.rotate(ops.mult(qg, kts[w]), w * W * d.tH))
            by[(i, m, g)] = acc
    return by, lanes


def _qkt_pairs(at: Operands, c, QL, groups):
    """_qkt_windows with one ladder over the windows per product, whatever pairs a giant step holds."""
    ops, d, W, Bb = at.ops, at.d, at.W, at.Bb
    by, lanes = {}, {}
    for grp in groups:
        u, cp, _ = grp[0]
        m, r = divmod(u, d.d_head)
        g, b = divmod(r, Bb)
        gl = (r % d.t) // Bb
        cy = cp != c or at.ch.bidir
        lanes[(m, g)] = (gl, cy)
        kc = at.baby_pair("K", c, grp)
        for i, Q in enumerate(QL):
            qg = _giant_query(at, Q, c, gl, cy)
            p = rotsum(ops, ops.mult(qg, kc), W * d.tH, d.N)
            v = at.rt.mult_mask(p, ("pf.qpk", b // 2, W), lambda a=b // 2: at.win_mask(a))
            if (i, m, g) in by:
                ops.inplace_add(by[(i, m, g)], v)
            else:
                by[(i, m, g)] = v
    return by, lanes


def qkt_bsgs(at: Operands, c, QL, SL, groups, pre):
    """products.qkt_packed with offset e = b + Bb g as K rotated by b and Q by Bb g (cyclic across chunks): the nw pairs
    of a giant step share a packed ciphertext, whose lane shift back by Bb g rides each window's placing rotation. With
    d_head > t a score ciphertext's giant steps span several key chunks: block step g, lane step g mod t / Bb."""
    rt, ops, d, ch, W, Bb = at.rt, at.ops, at.d, at.ch, at.W, at.Bb
    nq = len(ch.lanes(c))
    gs = range(1, d.t // Bb) if ch.bidir else range(1, -(-nq // Bb))
    for Q in QL:
        at.prime(("Q", at.qset[id(Q)], c), Q[c],
                 [Bb * g for g in gs] + ([Bb * g - d.t for g in gs] if ch.bidir else []))
    steps = _full_steps(at, groups, 1)
    by, lanes = _qkt_pairs(at, c, QL, groups) if steps is None else _qkt_windows(at, c, QL, steps)
    for (i, m, g), w in sorted(by.items()):
        S = SL[i]
        gl, cy = lanes[(m, g)]
        w = rotsum(ops, w, d.tH, W * d.tH)
        valid = _score_valid(d, ch, c, m, pre)
        for par, coef in ((0, 0.5 * at.gscale), (1, -0.5j * at.gscale)):
            for part, (sh, sel) in enumerate(at.lane_parts((2 * g + par) * d.tH, Bb * gl, cy)):
                x = rt.mult_mask(w, ("pf.qpl.b", c, m, sh, part, Bb * gl, W, complex(coef)) + ch.key_tag
                                 + (("pre",) if pre else ()),
                                 lambda sh=sh, sel=sel, coef=coef, valid=valid:
                                 np.where(at.start & sel & np.roll(valid, -sh), coef, 0.0))
                if sh % d.N:
                    x = ops.rotate(x, -sh % d.N)
                if S[m] is None:
                    S[m] = x
                else:
                    ops.inplace_add(S[m], x)


def _shifted_probs(at: Operands, p, g, gl, cy):
    """Giant step g's probabilities 0.5 p_u - 0.5i p_(u+1) at their windows' first blocks, shifted by its lanes, then
    broadcast inside the windows."""
    rt, ops, d, W, Bb = at.rt, at.ops, at.d, at.W, at.Bb
    y = None
    for par, coef in ((0, 0.5), (1, -0.5j)):
        for part, (sh, sel) in enumerate(at.lane_parts((2 * g + par) * d.tH, Bb * gl, cy)):
            x = p if sh % d.N == 0 else ops.rotate(p, sh % d.N)
            x = rt.mult_mask(x, ("pf.vpk.b", W, Bb * gl, part, complex(coef)),
                             lambda sel=sel, coef=coef: np.where(at.start & sel, coef, 0.0))
            y = x if y is None else ops.add(y, x)
    return rotsum(ops, y, d.tH, W * d.tH)


def _add_product(ops, sums, key, prod):
    if key in sums:
        ops.inplace_add(sums[key], prod)
    else:
        sums[key] = prod


def _pv_windows(at: Operands, c, PL, steps):
    """{(query set, lane step): sum of products} of the giant steps `steps`: pb_a = sum_w M'_(a - w) rot_w(y). On V's
    side (PF_ATTN_WROT & 4): window v of V~_w holds vc_(v + w) (its broadcast mask), y rotated by w windows times V~_w
    summed over w."""
    rt, ops, d, nw, W, Bb = at.rt, at.ops, at.d, at.nw, at.W, at.Bb
    sums = {}
    vside = bool(_WROT & 4)
    for (m, g), (cp, items) in sorted(steps.items()):
        gl = (Bb * g % d.t) // Bb
        cy = cp != c or at.ch.bidir
        if vside:
            vts = [_window_sum(at, "V", c, cp, items, w, lambda a, w: ("pf.vup", (a - w) % nw, W),
                               lambda v: (lambda v=v: at.win_mask(v[1], W - 1))) for w in range(nw)]
        for i, P in enumerate(PL):
            y = _shifted_probs(at, P[m], g, gl, cy)
            rs = [y] + ops.rotate_many(y, [w * W * d.tH for w in range(1, nw)])
            for a in range(nw):
                if vside:
                    prod = ops.mult(rs[a], vts[a])
                else:
                    pb = rt.mult_mask_sum(rs, [("pf.vup", (a - x) % nw, W) for x in range(nw)],
                                          [lambda v=(a - x) % nw: at.win_mask(v, W - 1) for x in range(nw)])
                    if _WROT & 8:
                        # one complex V pair per (query chunk, key chunk, window), shared by the giant steps
                        if ("vc", c, cp, a) not in at.wsums:
                            at.wsums[("vc", c, cp, a)] = at.baby_pair("V", c, items[a])
                        vc = at.wsums[("vc", c, cp, a)]
                    else:
                        vc = at.baby_pair("V", c, items[a])
                    prod = ops.mult(pb, vc)
                _add_product(ops, sums, (i, gl), prod)
    return sums


def _pv_pairs(at: Operands, c, PL, groups):
    """_pv_windows with one ladder over the windows per product, whatever pairs a giant step holds."""
    d, Bb = at.d, at.Bb
    by, lanes, sums = {}, {}, {}
    for grp in groups:
        u, cp = grp[0][0], grp[0][1]
        m, r = divmod(u, d.d_head)
        by.setdefault((m, r // Bb), []).append((r % Bb // 2, grp))
        lanes[(m, r // Bb)] = ((r % d.t) // Bb, cp != c or at.ch.bidir)
    for (m, g), items in sorted(by.items()):
        gl, cy = lanes[(m, g)]
        ys = [_shifted_probs(at, P[m], g, gl, cy) for P in PL]
        for a, grp in items:
            pbs = [unpack_window(at, y, a) for y in ys]
            vc = at.baby_pair("V", c, grp)
            for i, pb in enumerate(pbs):
                _add_product(at.ops, sums, (i, gl), at.ops.mult(pb, vc))
    return sums


def pv_bsgs(at: Operands, c, PL, groups):
    """products.pv_packed with offset e = b + Bb g: each giant step's probabilities unpacked shifted by Bb g lanes,
    times V rotated by b, summed per giant step and shifted back by Bb g (cyclic once chunk c attends an earlier
    chunk)."""
    rt, ops, d, Bb = at.rt, at.ops, at.d, at.Bb
    steps = _full_steps(at, groups, 6)
    sums = _pv_pairs(at, c, PL, groups) if steps is None else _pv_windows(at, c, PL, steps)
    cyclic = c > 0 or at.ch.bidir
    accs = [None] * len(PL)
    for (i, g), x in sorted(sums.items()):
        for part, (sh, sel) in enumerate(at.lane_parts(0, Bb * g, cyclic) if g else [(0, None)]):
            y = x if sel is None or not cyclic else rt.mult_mask(
                x, ("pf.vgb", Bb * g, part), lambda sel=sel: sel.astype(float))
            if sh % d.N:
                y = ops.rotate(y, -sh % d.N)
            accs[i] = y if accs[i] is None else ops.add(accs[i], y)
    return accs
