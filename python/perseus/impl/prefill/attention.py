"""Attention of a prompt on chunk pairs: the scores of each query chunk, their softmax, P.V."""
from __future__ import annotations

import dataclasses

from ..poly import im_cleanse
from .chunks import Chunks, join, split
from .lanes import rope_lanes
from .operands import Operands
from .products import pv_direct, pv_packed, qkt_direct, qkt_packed
from .products_bsgs import pv_bsgs, qkt_bsgs
from .public_prefix import PublicPrefix, pv_prefix, qkt_prefix
from .scores import _hp, _kp, _kp_fits, _kp_shift, _offsets, prefix_offset, public_offset
from .softmax import _sm_cheb, _sm_joint, _sm_tail, centre_keys, prefill_softmax, shift_keys
from .switches import _ATTN_PAIR, _KV_SHARE, _PACK, _PRE_PERIODIC, _SM_HPACK, _SM_JOINT, _SM_KPACK


@dataclasses.dataclass
class ChunkScores:
    """A query chunk's scores for one query set, and what its P.V needs."""
    S: list                 # the score ciphertexts
    nq: int                 # the chunk's filled lanes
    groups: list            # the offsets, by product
    u_pre: int              # the (first) prefix key's offset
    pre: object             # scores._score_valid's `prefix`
    per: int | None         # the score ciphertext a prefix key fills alone, tH-periodic
    qs: int                 # the query set


class _Attention:
    """One prefill_attention call: its operands, configuration and prefix."""

    def __init__(self, at: Operands, cfg, prefix, score_map):
        self.at, self.cfg, self.prefix, self.score_map = at, cfg, prefix, score_map
        self.rt, self.ops, self.d, self.ch = at.rt, at.ops, at.d, at.ch

    def scores(self, c, QL):
        """Chunk c's packed scores and what its P.V needs, per query set of QL (one K pass)."""
        at, d, ch, prefix = self.at, self.d, self.ch, self.prefix
        offs = _offsets(ch, c)
        nq = len(ch.lanes(c))
        if at.bsgs:
            at.prime_babies("K", c, nq)
        else:
            at.own("K", c, nq)
        pub = isinstance(prefix, PublicPrefix)
        u_pre = public_offset(ch, c) if pub else prefix_offset(ch, c)
        u_last = u_pre + (prefix.P - 1 if pub else 0)
        M = (max([u for u, _, _ in offs] + ([u_last] if prefix is not None else [])) // d.d_head) + 1
        SL = [[None] * M for _ in QL]
        pre = ("pub", prefix.P) if pub else prefix is not None
        per = (u_pre // d.d_head) if (not pub and pre and _PRE_PERIODIC and u_pre % d.d_head == 0
                                      and all(u < u_pre for u, _, _ in offs)) else None
        pair = _ATTN_PAIR
        half = 0.5 if pair else 1.0          # paired: scores at 1/2, one cleanse per score ct
        packed = pair and _PACK > 0
        if packed:
            by_u = {}
            for o in offs:
                by_u.setdefault(o[0] // 2, []).append(o)
            groups = [sorted(g) for _, g in sorted(by_u.items())]
        else:
            groups = [offs[i:i + 2] for i in range(0, len(offs), 2)] if pair else [[o] for o in offs]
        with self.rt.step("qkt"):
            if pre:
                qkt_prefix(at, c, QL, SL, prefix, u_pre, pre, per, half)
            if at.bsgs:
                qkt_bsgs(at, c, QL, SL, groups, pre)
            elif packed:
                qkt_packed(at, c, QL, SL, groups, pre)
            else:
                qkt_direct(at, c, QL, SL, groups, pre, half)
            if pair:
                SL = [[im_cleanse(self.ops, x) for x in S] for S in SL]
        if self.score_map is not None:       # the logit soft-cap on the real scores (scale 1), before every softmax path
            with self.rt.step("score_map"):
                SL = [[None if x is None else self.score_map(self.rt, x) for x in S] for S in SL]
        return [ChunkScores(S, nq, groups, u_pre, pre, per, at.qset[id(Q)]) for S, Q in zip(SL, QL)]

    def values(self, c, sts, PL, RL=None):
        """P.V of chunk c for each query set; RL (PF_SM_BESIDE): PL holds the last round's scores and RL the reciprocals
        of their sums, tH-periodic as the output's (head, lane), so the sum over the keys takes them."""
        at, ops, st = self.at, self.ops, sts[0]
        with self.rt.step("softmax_v"):
            if at.bsgs:
                at.prime_babies("V", c, st.nq)
            else:
                at.own("V", c, st.nq)
            accs = [None] * len(PL)
            if st.pre:
                accs = pv_prefix(at, c, PL, self.prefix, st.u_pre, st.per, [s.qs for s in sts])
            if _ATTN_PAIR and _PACK > 0:
                pas = pv_bsgs(at, c, PL, st.groups) if at.bsgs else pv_packed(at, c, PL, st.groups)
                accs = [pa if acc is None else ops.add(acc, pa) for acc, pa in zip(accs, pas)]
            else:
                pv_direct(at, c, PL, st.groups, accs)
            outs = [im_cleanse(ops, acc) for acc in accs]
            return outs if RL is None else [ops.mult(o, r) for o, r in zip(outs, RL)]

    # ── the softmax chains: one per chunk, or one per chunk pair ──
    def each_chunk(self, QL, beside):
        """One softmax per query chunk: {chunk: outputs per query set}."""
        outs = {}
        for c in range(self.ch.n_chunks):
            sts = self.scores(c, QL)
            PL = []
            for st in sts:
                with self.rt.step("softmax"):
                    PL.append(prefill_softmax(self.rt, st.S, self.cfg, self.ch, c, st.pre, periodic=st.per,
                                              beside=beside))
            RL = [r for _, r in PL] if beside else None
            outs[c] = self.values(c, sts, [z for z, _ in PL] if beside else PL, RL)
        return outs

    def joint_refresh(self, QL):
        """PF_SM_JOINT: one softmax per query chunk, a pair's exps refreshed together."""
        rt, cfg, ch = self.rt, self.cfg, self.ch
        outs = {c: [None] * len(QL) for c in range(ch.n_chunks)}
        for k in range(0, ch.n_chunks, 2):
            cs = [c for c in (k, k + 1) if c < ch.n_chunks]
            sts = {c: self.scores(c, QL) for c in cs}
            for i in range(len(QL)):
                st = {c: sts[c][i] for c in cs}
                with rt.step("softmax"):
                    zs = {c: _sm_cheb(rt, st[c].S, cfg, ch, c, st[c].pre) for c in cs}
                    fac = {c: None for c in cs}
                    if len(cs) == 2:
                        fac[cs[0]], fac[cs[1]] = _sm_joint(rt, zs[cs[0]], zs[cs[1]], cfg)
                    Ps = {c: prefill_softmax(rt, st[c].S, cfg, ch, c, st[c].pre,
                                             Z=_sm_tail(rt, zs[c], cfg, ch, c, st[c].pre, fac[c]))
                          for c in cs}
                for c in cs:
                    outs[c][i] = self.values(c, [st[c]], [Ps[c]])[0]
        return outs

    def head_packed(self, QL, beside):
        """PF_SM_HPACK: one softmax per chunk pair, the second chunk's scores on the empty half of the heads."""
        ops, d = self.ops, self.d
        outs = {}
        h2 = d.tH // 2
        for k in range(0, self.ch.n_chunks, 2):
            sts = [self.scores(c, QL) for c in (k, k + 1)]
            PL, RL = [[], []], [[], []]
            for s0, s1 in zip(*sts):
                with self.rt.step("softmax"):
                    n0 = len(s0.S)
                    S = [ops.add(a, ops.rotate(b, d.N - h2)) for a, b in zip(s0.S, s1.S)] + \
                        [ops.rotate(x, d.N - h2) for x in s1.S[n0:]]
                    P = prefill_softmax(self.rt, S, self.cfg, self.ch, _hp(k // 2), beside=beside)
                    if beside:
                        P, r = P
                        RL[0].append(r)
                        RL[1].append(ops.rotate(r, h2))
                PL[0].append(P[:n0])
                PL[1].append([ops.rotate(x, h2) for x in P])
            for j, c in enumerate((k, k + 1)):
                outs[c] = self.values(c, sts[j], PL[j], RL[j] if beside else None)
        return outs

    def key_packed(self, QL):
        """PF_SM_KPACK: one softmax for chunks 0 and 1, chunk 1's scores on the empty half of the key windows."""
        ops, d = self.ops, self.d
        sh = _kp_shift(d, self.ch)
        sts = [self.scores(c, QL) for c in (0, 1)]
        PL = [[], []]
        for s0, s1 in zip(*sts):
            if len(s0.S) != 1 or len(s1.S) != 1 or s0.per is not None or s1.per is not None:
                raise ValueError("PF_SM_KPACK: one score ciphertext per chunk, no periodic prefix one")
            with self.rt.step("softmax"):
                S = [ops.add(s0.S[0], ops.rotate(s1.S[0], d.N - sh))]
                P = prefill_softmax(self.rt, S, self.cfg, self.ch, _kp(0), s0.pre)
            PL[0].append(P)
            PL[1].append([ops.rotate(x, sh) for x in P])
        return {c: self.values(c, sts[c], PL[c]) for c in (0, 1)}

    def run(self, QL):
        """The dense outputs of each query set of QL, their K / V walked together."""
        ch, d, nc, prefix = self.ch, self.d, self.ch.n_chunks, self.prefix
        hpack = (_SM_HPACK and not _SM_JOINT and prefix is None and 2 * d.H_real <= d.H
                 and (nc % 2 == 0 if ch.bidir else nc == 2))
        kpack = (_SM_KPACK and not hpack and not _SM_JOINT and self.score_map is None
                 and not isinstance(prefix, PublicPrefix) and _kp_fits(d, ch, prefix is not None))
        beside = getattr(self.ops, "pf_sm_beside", False) and prefix is None and not _SM_JOINT and not kpack
        if _SM_JOINT:
            outs = self.joint_refresh(QL)
        elif hpack:
            outs = self.head_packed(QL, beside)
        elif kpack:
            outs = self.key_packed(QL)
        else:
            outs = self.each_chunk(QL, beside)
        return [[join(self.ops, outs[2 * c][i], outs[2 * c + 1][i] if ch.has(2 * c + 1) else None)
                 for c in range(ch.n_ct)] for i in range(len(QL))]


def _halves(ops, src, ch: Chunks):
    """The real chunks (twice them) of dense complex ciphertexts."""
    dst = [None] * ch.n_chunks
    for c, X in enumerate(src):
        ops.bootstrap_hint(X, ops.headroom(2), True)
        A, B = split(ops, X)
        dst[2 * c] = A
        if ch.has(2 * c + 1):
            dst[2 * c + 1] = B
    return dst


def prefill_attention(rt, Qd, Kd, Vd, cfg, ch: Chunks, kv=None, rope=None, prefix=None, shared=False, score_map=None):
    """Causal attention on dense complex Q/K/V (scale 1/2); returns dense outputs (scale 1) as the decode's P.V.
    `kv` receives the per-chunk real K/V; `prefix`: (k, v) slot vectors of one public key / value before the prompt, or
    a PublicPrefix. `shared`: Qd is a list of query sets on the same K / V (GQA), one output list each.
    `score_map(rt, s)`: the scores' map before the softmax (Gemma-2's logit soft-cap), on every score ciphertext."""
    Qs = [_halves(rt.ops, q, ch) for q in (Qd if shared else [Qd])]
    K, V = _halves(rt.ops, Kd, ch), _halves(rt.ops, Vd, ch)
    if rope is not None:
        for k in range(ch.n_chunks):
            for Q in Qs:
                Q[k] = rope_lanes(rt, Q[k], rope, ch.lanes(k), "pf.rope.q")
            K[k] = rope_lanes(rt, K[k], rope, ch.lanes(k), "pf.rope.k")
    if kv is not None:
        kv["K"], kv["V"] = K, V
    if getattr(cfg, "ref_keys", ()):
        if prefix is not None:
            raise ValueError("prefill_attention: a softmax centred on key 0 with a public prefix key runs on the CCMM")
        K = centre_keys(rt, K, ch)
    if cfg.shift_vec:
        K = shift_keys(rt, K, cfg, ch)
    call = _Attention(Operands(rt, Qs, K, V, ch), cfg, prefix, score_map)
    res = call.run(Qs) if (shared and _KV_SHARE) else [call.run([Q])[0] for Q in Qs]
    return res if shared else res[0]
