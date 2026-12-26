"""Cross-attention of the image tokens to a short encrypted prompt.

16 heads of 72 channels, head h on block h // 4 at channels [128 (h % 4), 128 (h % 4) + 72) ("x-head layout"; the
q / k / v projections and to_out carry the permutation). The n_key text keys are few, so each key's row is a
lane-broadcast vector Kb[j][k] (plaintext for the public BOS, a ciphertext for the prompt's): key j's scores are
the 128-channel window sums of Q Kb[j], on each head's first channel. They are packed for the softmax at channel
offset J gg + j of the head's window (J >= n_key a power of two, gg = g mod 128 / J), one packed ciphertext per
block and group of 128 / J chunk pairs; the softmax runs there; each probability is moved back and spread over its
head's window before the product with the key's value row Vb[j][k]."""
from __future__ import annotations

import numpy as np

from perseus.settings import switch_on
from perseus.impl.prefill import join, split

from .layout import LANES, N, NCH, lane_vec
from .packed import packed_lane_map, token_stat
from .refresh import room_hint
from .softmax import sm_fold, softmax_pair

HEADS, DX = 16, 72  # heads and their width
XW = 128            # head window (channels)
XBLOCKS = HEADS * XW // NCH
DIM = HEADS * DX
EPS = 1e-5          # the query's and the keys' RMS statistics'

# PF_XA_KEY_FOLD=1: the cross-attention key rows keep their RMS scale (max ~1) and the scores' 1 / (sqrt(DX) M) rides
# the score window's mask instead of the keys. The keys' refresh site then sees values of order 1, not 1e-3 (which
# the refresh's fixed absolute error turned into ~2.5% relative), and their scale mask is gone (one level)
XA_KEY_FOLD = switch_on("PF_XA_KEY_FOLD", at_import=True)
# SANA_KV_HINT_EARLY=1: the text keys' / values' refresh sites sit on the 4 + 4 ciphertexts that hold every prompt
# token (one more product of room: the token mask), not on each token's broadcast row (n_tok x 8 sites)
KV_HINT_EARLY = switch_on("SANA_KV_HINT_EARLY", at_import=True)


class Pt:
    """A public slot vector among ciphertext operands (the BOS key / value rows); `tag` keys its encoding."""

    def __init__(self, v, tag):
        self.v, self.tag = np.asarray(v), tag


def bcast_rows(vec, nblk):
    """(nblk NCH,) channel values -> per block the lane-broadcast slot vector."""
    vec = np.asarray(vec, dtype=np.float64)
    return [lane_vec(np.ones(LANES), vec[k * NCH:(k + 1) * NCH]) for k in range(nblk)]


def xhead_perm():
    """(DIM,) destination channel (in XBLOCKS blocks of NCH) of each source channel h DX + c."""
    h, c = np.divmod(np.arange(DIM), DX)
    return (h // 4) * NCH + XW * (h % 4) + c


def xa_scale(nl, site):
    """M of a cross-attention site: what the keys are divided by, the query's RMS scale multiplied by."""
    return 1.0 / nl.stat_scale(site + ".qnorm")


def window_total(rt, x, site, scale=1.0):
    """Each head window's sum on its first channel (other channels zero), lane-wise, times `scale`."""
    s = rt.ops.rotate_and_sum(x, LANES, XW * LANES)
    return rt.mult_mask(s, (site, "win0", scale), lambda: lane_vec(np.ones(LANES), scale * (np.arange(NCH) % XW == 0)))


def window_spread(rt, x):
    """A value on each window's first channel copied over the window."""
    return rt.ops.rotate_and_sum(x, -LANES, XW * LANES)


def _key_group(n_key):
    J = 1 << max(0, (n_key - 1).bit_length())
    if J > XW:
        raise ValueError(f"cross-attention: {n_key} keys exceed one {XW}-channel window")
    return J, XW // J            # keys per group, chunk pairs per packed ciphertext


def center_keys(rt, Kb, site):
    """Kb[j][k] less the keys' mean per block k (ciphertexts or Pt; the result is ciphertexts): one masked product.
    The cross-attention's scores are then centered per query (exact: the softmax is shift-invariant), so exp's domain
    is the centered one (~10x narrower: fewer squaring rounds)."""
    ops = rt.ops
    n, nblk = len(Kb), len(Kb[0])
    out = [[None] * nblk for _ in range(n)]
    for k in range(nblk):
        cts = [Kb[j][k] for j in range(n) if not isinstance(Kb[j][k], Pt)]
        acc = cts[0]
        for c in cts[1:]:
            acc = ops.add(acc, c)
        for j in range(n):
            x = Kb[j][k]
            if isinstance(x, Pt):
                acc = rt.add_mask(acc, (site, "kc.pt") + tuple(x.tag), lambda x=x: x.v)
        mean = rt.mult_mask(acc, (site, "kc.mean", n), lambda: np.full(N, 1.0 / n))
        for j in range(n):
            x = Kb[j][k]
            out[j][k] = (rt.add_mask(ops.negate(mean), (site, "kc.pt0") + tuple(x.tag), lambda x=x: x.v)
                         if isinstance(x, Pt) else ops.sub(x, mean))
    return out


def cross_attention(rt, Q, Kb, Vb, wq, nl, site, out_scale=1.0):
    """attn2 before to_out. Q[g][k] (4 blocks, x-head layout): q * norm_q.weight, its RMS scale taken here (inv_w =
    1 / norm_q.weight); Kb[j][k]: key j's normalized row / sqrt(DX), lane-broadcast; Vb[j][k]: its value row. Kb / Vb
    entries are ciphertexts or Pt (public rows). Returns O[g][k] (x-head layout)."""
    ops = rt.ops
    G, nblk = len(Q), len(Q[0])
    n_key = len(Kb)
    J, gpc = _key_group(n_key)
    Kb = center_keys(rt, Kb, site)
    inv_w = np.zeros(nblk * NCH)
    inv_w[xhead_perm()] = 1.0 / np.asarray(wq)

    def mul(x, y, key):
        if isinstance(y, Pt):
            return rt.mult_mask(x, key + (y.tag,), lambda: y.v)
        return ops.mult(x, y)
    # the query's RMS scale per token
    qh = [[split(ops, x) for x in Q[g]] for g in range(G)]
    c = nl.stat_scale(site + ".qnorm")
    stats = []
    for g in range(G):
        for half in (0, 1):
            z = token_stat(rt, [h[half] for h in qh[g]], c * inv_w, DIM, site + ".qnorm")
            stats.append(rt.add_mask(z, (site, "qnorm.eps", c), lambda: np.full(N, c * c * EPS)))
    rqs = packed_lane_map(rt, stats, lambda z: nl.inv_sqrt(rt, z, site + ".qnorm"), site + ".qnorm")
    n_pack = -(-G // gpc)
    # the scores on the raw q, its RMS scale taken once per packed score ciphertext (the scores are linear in it);
    # the keys carry 1 / M and the scale masks M (M = 1 / the q statistic's scale c: the raw scores stay inside the
    # normalized ones' band)
    Msc = xa_scale(nl, site)
    kfold = 1.0 / (np.sqrt(DX) * Msc) if XA_KEY_FOLD else 1.0
    # PF_SM_FOLD=1: the exp's domain slope rides this mask too (softmax_pair's exp then only shifts: a free add)
    efold = sm_fold()
    if efold:
        e = nl.cfg["exp"][site + ".sm.exp"]
        Msc *= 2.0 / (e["b"] - e["a"])
    RQ = []                                  # [c][half]: rq of chunk pair c gpc + i on group i's channels, times M
    for c_ in range(n_pack):
        halves = []
        for half in (0, 1):
            acc = None
            for i in range(gpc):
                g = c_ * gpc + i
                if g >= G:
                    break
                t = rt.mult_mask(rqs[2 * g + half], (site, "rq.grp", i, J, Msc), lambda i=i: lane_vec(
                    np.ones(LANES), ((np.arange(NCH) % XW) // J == i) * Msc))
                acc = t if acc is None else ops.add(acc, t)
            halves.append(acc)
        RQ.append(halves)
    # scores, packed: key j of chunk pair g on channel J (g % gpc) + j of its head window, ciphertext g // gpc
    packed = [[None] * nblk for _ in range(n_pack)]
    for g in range(G):
        for k in range(nblk):
            for j in range(n_key):
                s = window_total(rt, mul(Q[g][k], Kb[j][k], (site, "kb", j, k)), site + ".s", 0.5 * kfold)
                off = J * (g % gpc) + j
                s = ops.rotate(s, -off * LANES) if off else s
                c = packed[g // gpc][k]
                packed[g // gpc][k] = s if c is None else ops.add(c, s)
    for c_ in range(n_pack):                 # 2 (Re P rq0 + i Im P rq1) M: what the q_hat scores packed to
        for k in range(nblk):
            a, b = split(ops, packed[c_][k])
            packed[c_][k] = join(ops, ops.mult(a, RQ[c_][0]), ops.mult(b, RQ[c_][1]))
    valid = lane_vec(np.ones(LANES), (np.arange(NCH) % J < n_key).astype(float))
    probs = []
    for c in range(n_pack):
        row = []
        for k in range(nblk):
            # one entry refresh, the two halves' sums and rounds refreshed jointly; then the unpack's room (the window
            # mask, the value product)
            a, b = split(ops, nl.exp_need(rt, packed[c][k], site + ".sm.exp"))
            pa, pb = softmax_pair(rt, a, b, valid, J, nl, site + ".sm", exp_prescaled=efold)
            row.append(room_hint(rt, join(ops, pa, pb), 3))
        probs.append(row)
    out = []
    for g in range(G):
        row = []
        for k in range(nblk):
            acc = None
            for j in range(n_key):
                off = J * (g % gpc) + j
                p = probs[g // gpc][k]
                p = ops.rotate(p, off * LANES) if off else p
                # out_scale: the next linear's pre-division (SANA_ATTN_MERGE's out), on the unpack mask: no level
                p = rt.mult_mask(p, (site, "win0", out_scale),
                                 lambda: lane_vec(np.ones(LANES), out_scale * (np.arange(NCH) % XW == 0).astype(float)))
                t = mul(window_spread(rt, p), Vb[j][k], (site, "vb", j, k))
                acc = t if acc is None else ops.add(acc, t)
            row.append(acc)
        out.append(row)
    return out


def prompt_rows(rt, K, V, wk, nl, xsite, n_tok, bos_kb, bos_vb):
    """(Kb, Vb) of cross_attention site `xsite`: the BOS row's (public) then one lane-broadcast row per prompt token
    (lane j of the projections K and V, x-head layout; K carries norm_k.weight, wk)."""
    ops = rt.ops
    site = xsite + ".knorm"
    c = nl.stat_scale(site)
    inv_w = np.zeros(XBLOCKS * NCH)
    inv_w[xhead_perm()] = 1.0 / wk
    z = token_stat(rt, [split(ops, x)[0] for x in K], c * inv_w, DIM, site)
    z = rt.add_mask(z, (site, "eps", c), lambda: np.full(N, c * c * EPS))
    rk = packed_lane_map(rt, [z], lambda v: nl.inv_sqrt(rt, v, site), site)[0]
    msc = xa_scale(nl, xsite)            # the scores' 1 / M rides the keys
    if XA_KEY_FOLD:                      # ... or the scores' window mask (cross_attention): the rows stay at RMS scale
        bos_kb = [Pt(x.v * np.sqrt(DX), x.tag + ("unit",)) for x in bos_kb]
    else:
        rk = rt.mult_mask(rk, (site, "dx") if msc == 1.0 else (site, "dx", msc),
                          lambda: np.full(N, 1.0 / (np.sqrt(DX) * msc)))
        if msc != 1.0:
            bos_kb = [Pt(x.v / msc, x.tag + ("M", msc)) for x in bos_kb]
    Kn = [ops.mult(x, rk) for x in K]
    Kb, Vb = [bos_kb], [bos_vb]
    if KV_HINT_EARLY:           # one refresh site per key / value ciphertext, before the rows are broadcast
        Kn = [room_hint(rt, x, 4) for x in Kn]
        V = [room_hint(rt, x, 3) for x in V]
    for j in range(n_tok):
        sel = (np.arange(N) % LANES == j).astype(float)

        def bcast(x):
            y = rt.mult_mask(x, ("sana.tok", j), lambda: sel)
            y = ops.rotate(y, j) if j else y
            return ops.rotate_and_sum(y, -1, LANES)
        # each row's refresh site: the score / value products' room
        if KV_HINT_EARLY:
            Kb.append([bcast(x) for x in Kn])
            Vb.append([bcast(x) for x in V])
        else:
            Kb.append([room_hint(rt, bcast(x), 3) for x in Kn])
            Vb.append([room_hint(rt, bcast(x), 2) for x in V])
    return Kb, Vb
