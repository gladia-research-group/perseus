"""ReLU linear attention on hidden-width q, k, v (hidden.py; heads of DH channels, in_head.py).

With f = ReLU and the key's per-token RMS scale rk folded into f(k), out_i = sum_a f(q_i)_a S[a, :] /
sum_a f(q_i)_a z_a per head, where S[a, b] = sum_j f(k_j)_a v_j,b and z_a = sum_j f(k_j)_a."""
from __future__ import annotations

import dataclasses

import numpy as np
from numpy.polynomial import chebyshev as C

from perseus.settings import switch_on
from perseus.impl.poly import eval_chebyshev
from perseus.impl.prefill import join, split

from . import in_head as IH
from .hidden import BLOCKS, DIM, FOLD_PAIRS, RB, Folded, Rows, group, n_folded, sub_mask, sub_total
from .in_head import DH
from .layout import LANES, N, NCH, TokenGrid, lane_vec
from .packed import head_total, lane_total, packed_group_map, packed_lane_map, token_stat
from .refresh import Room, room_hint

# SANA_LA_QNORM=1 (needs the configs' la_qnorm: fit.py from stats' la.hq / la.zbar): attn1's den times s~, a series
# of the head's own sum of relu(q), and the reciprocal times s~ after. num / den is unchanged and s~'s error cancels
# (it multiplies both); den s~ is a weighted mean of z over the head, so its spread is z's, about a decade under
# den's (2.4 -> 1.4 decades max / q.001): a floor rho then damps what a raw floor of ~rho / 30 damps, at the
# reciprocal depth of rho. Only the packed den ciphertexts change (one series, two products); the numerators do not.
LA_QNORM = switch_on("SANA_LA_QNORM", at_import=True)
# SANA_RELU_NOMASK=1: block 2's packed ReLU chains come back four to one; each output was masked to its 128 live
# channels (a level on both q and k, so block 2's attention output arrived one level past the others and out1 refreshed
# it). The key side's RMS scale rk is masked once instead: f(k) rk is then clean, so S and z are zero past the live
# channels, and what f(q) holds there never survives its products with them
RELU_NOMASK = switch_on("SANA_RELU_NOMASK", at_import=True)
# SANA_NUM_HINT=1 (with SANA_PREDIV_FOLD on out1): the folded out1 input's refresh site on _quotient's numerator at
# its normal size instead of the PCMM's input hint on values ~2^-s (block 2: 5 per block, same count). Its own switch
# so that plans captured before it keep their op stream
NUM_HINT = switch_on("SANA_NUM_HINT", at_import=True)
SPARSE_BLOCK, SPARSE_CH = 2, RB                       # block 2 holds 128 real channels (heads 32-35)
EPS = 1e-5                                            # the key's RMS statistic's


def linear_attention(rt, grid: TokenGrid, Q, K, V, wk, nl, site, delta=1e-15, out_scale=1.0):
    """The attention before its output projection. Q: q * norm_q.weight, K: k * wk (wk: norm_k.weight times the unit
    forms' input scale), V, all [g][k] or all Folded; Q and K carry the ReLUs' input scales. ReLU(k_hat) = rk ReLU(k * w)
    (rk > 0): the ReLU reads the projection, the key's per-token RMS scale rk (its statistic on k = K / wk) is taken
    into the ReLU's last product (relu_u2 mul=: a one-refresh key composite ends with no product left for it; the
    packed block-2 chains keep it as their tail). nl: relu_u / relu_u2, inv_sqrt(rt, z, site), recip(rt, d, site) on
    real-valued ciphertexts, stat_scale(site) (c: the statistic read as c^2 z), la_sigma(site) (S and z carried
    divided by it). Returns num / (den + delta) per head, delta in den / sigma units."""
    inv_w = np.zeros(BLOCKS * NCH)
    inv_w[:DIM] = 1.0 / np.asarray(wk)
    f = _folded if isinstance(Q, Folded) else _rows
    return f(rt, grid, Q, K, V, inv_w, nl, site, delta, out_scale)


def _key_scale(rt, grid, halves, inv_w, nl, site, row0=None):
    """Per (g, half) the key's RMS scale 1 / sqrt(mean k^2 + eps) on every slot of each lane. halves[g][k]: (2 Re, 2 Im)
    of the key block k; row0(g): token_stat's; inv_w: 1 / wk."""
    c = nl.stat_scale(site + ".knorm")                                  # the statistic's pre-scale
    stats = []
    for g, row in enumerate(halves):
        for half in (0, 1):
            z = token_stat(rt, [h[half] for h in row], c * inv_w, DIM, site + ".knorm", row0=row0(g) if row0 else None)
            stats.append(rt.add_mask(z, (site, "knorm.eps", c), lambda: np.full(N, c * c * EPS)))
    # zero on the empty token slots: every key feature carries rk, so they drop out of the attention's sums
    return packed_lane_map(rt, stats, lambda z: nl.inv_sqrt(rt, z, site + ".knorm"), site + ".knorm",
                           lanes=grid.valid_lanes())


# ── on plain tensors ────────────────────────────────────────────────────────────────────────────────────────────────

def _rows(rt, grid, Q, K, V, inv_w, nl, site, delta, out_scale):
    ops = rt.ops
    G, nblk = len(Q), len(Q[0])
    kh = [[split(ops, x) for x in K[g]] for g in range(G)]
    qh = [[split(ops, x) for x in Q[g]] for g in range(G)]
    with rt.step("la.knorm"):
        rks = _key_scale(rt, grid, kh, inv_w, nl, site)
    kin = {(g, half, k): kh[g][k][half] for g in range(G) for half in (0, 1) for k in range(nblk)}
    qin = {(g, half, k): qh[g][k][half] for g in range(G) for half in (0, 1) for k in range(nblk)}
    with rt.step("la.relu_k"):                                                    # a PCMM output
        fk = _relu_packed(rt, kin, nl, site + ".k", mul=lambda key: rks[2 * key[0] + key[1]])
    with rt.step("la.relu_q"):
        fq = _relu_packed(rt, qin, nl, site + ".q")

    if RELU_NOMASK:      # block 2's rk on its live channels only: the product with it then cleans the packed chains'
        live = lambda: lane_vec(np.ones(LANES), (np.arange(NCH) < SPARSE_CH).astype(float))    # noqa: E731
        rkl = [rt.mult_mask(r, (site, "rk.live"), live) for r in rks]      # outputs (their unpack masks are gone)
    else:
        rkl = rks

    def fkr(g, half, k):                   # the packed chains' RMS scale (the dense ones carry it already)
        y = fk[(g, half, k)]
        return y if k != SPARSE_BLOCK else ops.mult(y, rkl[2 * g + half])
    # then one complex refresh per pair of halves with the room the S / num chains take (the query's: 4 products,
    # the shallower polished ReLU leaves less)
    fK = [[room_hint(rt, join(ops, fkr(g, 0, k), fkr(g, 1, k)), 6) for k in range(nblk)] for g in range(G)]
    fQ = [[room_hint(rt, join(ops, fq[(g, 0, k)], fq[(g, 1, k)]), 4) for k in range(nblk)] for g in range(G)]
    real = [(np.arange(NCH) + k * NCH) < DIM for k in range(nblk)]
    outs = _quotient(rt, nl, site, delta, out_scale,
                     [([(fK[g][k], V[g][k]) for g in range(G)], None) for k in range(nblk)],
                     [_Query(fQ[g][k], k, real[k], ("den.delta", delta, k), k) for g in range(G) for k in range(nblk)])
    return Rows(outs[g * nblk:(g + 1) * nblk] for g in range(G))


def _relu_packed(rt, xs, nl, site, mul=None):
    """{(g, half, k): real ct of unit-scaled inputs} -> ReLU each (nl.relu_u), the halves (g, 0, k) and (g, 1, k)
    refreshed jointly (relu_u2); block 2's ciphertexts (128 live channels, zero elsewhere) go four to one (channel
    rotations: no level), unpacked with one mask. `mul`: key -> a ciphertext the dense outputs come back multiplied
    by (relu_u2 mul=); the packed chains then size their tail for the unpack mask and that product (the caller's)."""
    ops = rt.ops
    per = NCH // SPARSE_CH
    sparse = sorted(key for key in xs if key[2] == SPARSE_BLOCK)
    live = lane_vec(np.ones(LANES), (np.arange(NCH) < SPARSE_CH).astype(float))
    groups = [sparse[i0:i0 + per] for i0 in range(0, len(sparse), per)]

    def pack(grp):
        acc = None
        for i, key in enumerate(grp):
            y = ops.rotate(xs[key], -i * SPARSE_CH * LANES) if i else xs[key]
            acc = y if acc is None else ops.add(acc, y)
        return acc

    def unpack(grp, r):
        for i, key in enumerate(grp):
            y = ops.rotate(r, i * SPARSE_CH * LANES) if i else r
            out[key] = y if RELU_NOMASK else rt.mult_mask(y, (site, "unpack"), lambda: live)
    out = {}                               # (g, 0, k) with (g, 1, k): the chain's refreshes joint
    for key in sorted(k_ for k_ in xs if k_[2] != SPARSE_BLOCK and k_[1] == 0):
        twin = (key[0], 1, key[2])
        kw = {} if mul is None else {"mul": (mul(key), mul(twin))}
        out[key], out[twin] = nl.relu_u2(rt, xs[key], xs[twin], site, **kw)
    accs = [pack(grp) for grp in groups]
    rs = []                                # the packed ciphertexts two by two
    for j in range(0, len(accs) - 1, 2):
        rs.extend(nl.relu_u2(rt, accs[j], accs[j + 1], site, **({} if mul is None else {"tail": 1 if RELU_NOMASK else 2})))
    if len(accs) % 2:
        rs.append(nl.relu_u(rt, accs[-1], site))
    for grp, r in zip(groups, rs):
        unpack(grp, r)
    return out


# ── on folded tensors: the same maps and refresh rooms, block 2 = the folded ciphertexts ────────────────────────────

def _folded(rt, grid, Q: Folded, K: Folded, V: Folded, inv_w, nl, site, delta, out_scale):
    ops = rt.ops
    G = len(Q.rows)
    NF = n_folded(G)
    kh = [[split(ops, x) for x in K.rows[g]] for g in range(G)]
    qh = [[split(ops, x) for x in Q.rows[g]] for g in range(G)]
    khf = [split(ops, x) for x in K.rem]
    qhf = [split(ops, x) for x in Q.rem]
    with rt.step("la.knorm"):
        rks = _key_scale(rt, grid, [kh[g] + [khf[g // FOLD_PAIRS]] for g in range(G)], inv_w, nl, site,
                         row0=lambda g: [0, 0, RB * (g % FOLD_PAIRS)])
        # the folded block's scale: each pair's rk on its sub-block (one mask product)
        rkf = []
        for f in range(NF):
            pair = []
            for half in (0, 1):
                acc = None
                for g in group(f, G):
                    j = g % FOLD_PAIRS
                    m = rt.mult_mask(rks[2 * g + half], (site, "rk.fold", j), lambda j=j: sub_mask(j))
                    acc = m if acc is None else ops.add(acc, m)
                pair.append(acc)
            rkf.append(pair)
    with rt.step("la.relu_k"):                                                    # a PCMM output
        fk = {}
        for g in range(G):
            for k in range(2):
                fk[g, k] = nl.relu_u2(rt, kh[g][k][0], kh[g][k][1], site + ".k",
                                      mul=(rks[2 * g], rks[2 * g + 1]))
        fkf = [nl.relu_u2(rt, khf[f][0], khf[f][1], site + ".k", mul=tuple(rkf[f])) for f in range(NF)]
    with rt.step("la.relu_q"):
        fq = {(g, k): nl.relu_u2(rt, qh[g][k][0], qh[g][k][1], site + ".q") for g in range(G) for k in range(2)}
        fqf = [nl.relu_u2(rt, qhf[f][0], qhf[f][1], site + ".q") for f in range(NF)]
    fK = [[room_hint(rt, join(ops, *fk[g, k]), 6) for k in range(2)] for g in range(G)]
    fQ = [[room_hint(rt, join(ops, *fq[g, k]), 4) for k in range(2)] for g in range(G)]
    fKf = [room_hint(rt, join(ops, *x), 6) for x in fkf]
    fQf = [room_hint(rt, join(ops, *x), 4) for x in fqf]
    every = np.ones(NCH, dtype=bool)
    live = [len(group(f, G)) for f in range(NF)]                 # the folded ciphertexts' live sub-blocks
    outs = _quotient(rt, nl, site, delta, out_scale,
                     [([(fK[g][k], V.rows[g][k]) for g in range(G)], None) for k in range(2)]
                     + [(list(zip(fKf, V.rem)), lambda s: sub_total(rt, s))],      # its pairs' sums on every sub-block
                     [_Query(fQ[g][k], k, every, ("den.delta", delta, k), k) for g in range(G) for k in range(2)]
                     + [_Query(fQf[f], 2, np.arange(NCH) < n * RB, ("den.delta.fold", delta, n), ("fold", n))
                        for f, n in enumerate(live)])
    return Folded([outs[2 * g:2 * g + 2] for g in range(G)], outs[2 * G:])


# ── the quotient ────────────────────────────────────────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class _Query:
    """One ciphertext of f(Q): the channel block k whose S and z it meets, its real channels (NCH,), the floor mask's
    key, the block's name in the packed den maps (_qnorm_recips)."""
    fq: object
    k: int
    real: np.ndarray
    key: tuple
    name: object


def _quotient(rt, nl, site, delta, out_scale, sources, queries):
    """num / (den + delta) per query. sources: per channel block ([(f(K), V)], a map of its token sums or None)."""
    ops = rt.ops
    # S_d and z per block, replicated on every lane, both divided by sigma (num / den unchanged, den in its band)
    sigma = nl.la_sigma(site)
    S, Z = [], []
    with rt.step("la.S"):
        for pairs, post in sources:
            S.append(IH.s_sums(rt, pairs, site, sigma, post))
            acc = None
            for a, _v in pairs:
                p = ops.mult_const(a, 1.0, -1.0)
                acc = p if acc is None else ops.add(acc, p)
            z = lane_total(rt, ops.add(acc, ops.conjugate(acc)), site + ".z", 0.5 / sigma)
            Z.append(post(z) if post else z)
    nums, dens = [], []
    with rt.step("la.num"):
        rhs = [IH.num_rhs(rt, s, site) for s in S] if IH.LA_NUM_SUM else None
        for q in queries:
            num = IH.num_lhs(rt, q.fq, S[q.k][0], rhs[q.k]) if rhs else IH.num_products(rt, q.fq, S[q.k], site)
            den = head_total(rt, ops.mult(q.fq, Z[q.k]), DH, site + ".den")
            if out_scale != 1.0 and NUM_HINT:
                # the reciprocals carry the output linear's pre-division (2^-s): a refresh after their product would be
                # one of values ~1e-3 (the PCMM's own input hint, on block 2's deeper chain). Its site sits here
                # instead, on the numerator at its normal size, with the room of that last product
                num = room_hint(rt, num, 2)
            nums.append(split(ops, num))
            if LA_QNORM:
                hq = head_total(rt, q.fq, DH, site + ".hq")
                dens += [(dh, hh, q.name) for dh, hh in zip(split(ops, den), split(ops, hq))]
                continue
            for dh in split(ops, den):
                # 2 den + 2 delta, and a large value on the padding channels (zero num there): the map's input stays
                # in its band
                dens.append(rt.add_mask(dh, (site,) + q.key, lambda q=q: lane_vec(
                    np.ones(LANES), np.where(q.real, 2.0 * delta, 1.0))))
    with rt.step("la.recip"):
        recips = _qnorm_recips(rt, dens, nl, site, delta, out_scale, DH) if LA_QNORM else packed_group_map(
            rt, dens, lambda x: nl.recip(rt, x, site + ".den"), site + ".den", DH, out_scale=out_scale)
    return [join(ops, ops.mult(na, recips[2 * i]), ops.mult(nb, recips[2 * i + 1]))      # (2 num) / (2 den)
            for i, (na, nb) in enumerate(nums)]


def _qnorm_recips(rt, qn, nl, site, delta, out_scale, P):
    """SANA_LA_QNORM. qn: [(2 den / sigma, 2 hq, k)], real ciphertexts constant over each head (hq the head's sum of
    relu(q), k the channel block). Returns out_scale / (2 den / sigma + its floor) per entry, as packed_group_map
    does: with u = 2 hq / H in [0, 1] and s~ = eps / (u + eps) (bounded, positive, analytic: one Chebyshev series on
    the packed ciphertext), D = (a / eps) (2 den / sigma) s~ + 2 delta lies in the reciprocal's band and
    1 / (2 den / sigma) = (a / eps) s~ / D. The gain a / eps rides the pack and unpack masks (no level); the floor
    is delta in D's units."""
    ops = rt.ops
    q, c = nl.cfg["la_qnorm"][site], nl.cfg["la_qnorm"]
    H, eps = q["H"], c["eps"]
    gain = q["a"] / eps
    coef = [float(v) for v in C.chebinterpolate(lambda x: eps / (0.5 * (x + 1.0) + eps), c["deg"])]
    out = []
    for i0 in range(0, len(qn), P):
        grp = qn[i0:i0 + P]
        ks = [k for _d, _h, k in grp]
        accd = acch = None
        for i, (d, h, _k) in enumerate(grp):
            m = rt.mult_mask(d, (site, "qn.d", P, i, gain),
                             lambda i=i: lane_vec(np.ones(LANES), gain * (np.arange(NCH) % P == i)))
            accd = m if accd is None else ops.add(accd, m)
            m = rt.mult_mask(h, (site, "qn.h", P, i, H),
                             lambda i=i: lane_vec(np.ones(LANES), (np.arange(NCH) % P == i) / H))
            acch = m if acch is None else ops.add(acch, m)

        def floor(ks=ks):
            # 2 delta on the real channels of each class's block, 1 on the padding and on the unused classes (den =
            # hq = 0 there: s~ = 1, D in its band, num = 0). A key ("fold", n) (hidden.Folded): the folded block, its
            # first n sub-blocks of 128 channels live
            ch = np.arange(NCH)
            i = ch % P
            live = np.zeros(NCH, dtype=bool)
            for j, kk in enumerate(ks):
                rows = (ch < kk[1] * RB) if isinstance(kk, tuple) else (ch + kk * NCH < DIM)
                live |= (i == j) & rows
            return lane_vec(np.ones(LANES), np.where(live, 2.0 * delta, 1.0))
        # the series' entry with the room of its two products and the reciprocal's own hint after them
        sv = eval_chebyshev(ops, Room(rt).need(acch, coef, 4), coef, 0.0, 1.0)
        D = rt.add_mask(ops.mult(accd, sv), (site, "qn.delta", delta, P, tuple(ks)), floor)
        y = ops.mult(nl.recip(rt, D, site + ".den"), sv)
        for i in range(len(grp)):
            m = rt.mult_mask(y, (site, "qn.out", P, i, out_scale * gain),
                             lambda i=i: lane_vec(np.ones(LANES), out_scale * gain * (np.arange(NCH) % P == i)))
            m = ops.rotate(m, i * LANES) if i else m                  # to the group's first channel
            out.append(ops.rotate_and_sum(m, -LANES, P * LANES))
    return out
