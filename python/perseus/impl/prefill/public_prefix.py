"""Public keys and values before the prompt: many read by PCMMs (PublicPrefix), or one as slot vectors."""
from __future__ import annotations

import dataclasses
import hashlib

import numpy as np

from ..poly import rotsum
from .chunks import Chunks
from .operands import Operands
from .products import place
from .scores import _bsgs_block_of, _bsgs_on, public_offset
from .switches import _PRE_PERIODIC


@dataclasses.dataclass
class PublicPrefix:
    """P public keys / values before the prompt (positions 0 .. P - 1: the prompt's Chunks base is P), whatever P (a
    model's instruction prefix: SANA's 207). Query set i of chunk c reads their scores as one PCMM on its Q (`s_lin(c,
    i)`: the scores on key offsets public_offset(ch, c) + p of its first score ciphertext) and their values as one PCMM
    on its probabilities (`pv_lin(c, i)`); public_prefix_mats builds both. `run(rt, xs, lin)`: the PCMM (pcmm.run)."""
    P: int
    s_lin: object
    pv_lin: object
    run: object


def public_prefix_mats(d, ch: Chunks, c: int, Kpub, Vpub, gscale: float, half: float = 0.5):
    """(W_s, W_pv) of a PublicPrefix's PCMMs for the head-group dims d (one block of N / t channels): Kpub / Vpub
    (heads, P, dims) per head of the group, post-RoPE keys. W_s takes Q's channel j H + h onto the score layout's
    channel blk H + h (blk: the score block of key offset public_offset(ch, c) + p), times half gscale (the scores'
    scale before their cleanse); W_pv takes it back, times 1/2 (P.V's cleanse)."""
    Kpub, Vpub = np.asarray(Kpub, dtype=np.float64), np.asarray(Vpub, dtype=np.float64)
    nh, P, dk = Kpub.shape
    u0 = public_offset(ch, c)
    if u0 + P > d.d_head:
        raise NotImplementedError(f"public prefix: {P} keys past offset {u0} overflow the first score ciphertext "
                                  f"({d.d_head} offsets)")
    nch, H = d.N // d.t, d.H
    blk = [(_bsgs_block_of(u0 + p, d.d_head) if _bsgs_on(ch) else u0 + p) for p in range(P)]
    Ws, Wv = np.zeros((nch, nch)), np.zeros((nch, nch))
    rows = np.arange(dk) * H
    for h in range(nh):
        for p in range(P):
            col = blk[p] * H + h
            Ws[rows + h, col] = half * gscale * Kpub[h, p]
            Wv[col, rows + h] = 0.5 * Vpub[h, p]
    return Ws, Wv


def _vkey(v):
    return hashlib.blake2b(np.ascontiguousarray(v).tobytes(), digest_size=8).hexdigest()


def qkt_prefix(at: Operands, c, QL, SL, prefix, u_pre, pre, periodic, half):
    """The prefix keys' scores into SL: a PublicPrefix's by one PCMM per query set, on their offsets; one key's
    (slot vectors) at offset u_pre, tH-periodic in score ciphertext `periodic` (not None). `half`: as qkt_direct's."""
    rt, ops, d = at.rt, at.ops, at.d
    if isinstance(prefix, PublicPrefix):
        for Q, S in zip(QL, SL):
            S[0] = prefix.run(rt, [Q[c]], prefix.s_lin(c, at.qset[id(Q)]))[0]
        return
    m, blk = divmod(u_pre, d.d_head)
    if at.bsgs:
        blk = _bsgs_block_of(blk, d.d_head)
    for Q, S in zip(QL, SL):
        if periodic is not None:
            k0 = np.asarray(prefix[0]) * (half * at.gscale)
            S[m] = ops.tag_reduce(rotsum(ops, rt.mult_mask(Q[c], ("pf.pre.k", _vkey(k0)), lambda: k0), d.tH, d.N), d.tH)
            continue
        q0 = rt.mult_mask(Q[c], ("pf.pre.k", _vkey(prefix[0])), lambda: np.asarray(prefix[0])) \
            if _PRE_PERIODIC else ops.mult_pt(Q[c], prefix[0])
        s = rotsum(ops, q0, d.tH, d.N)
        place(at, c, pre, S, s, [(m, blk, half * at.gscale)], "pf.qkt")


def pv_prefix(at: Operands, c, PL, prefix, u_pre, periodic, qsets):
    """The prefix values' part of P.V, per query set (`qsets`: their indices)."""
    rt, ops, d = at.rt, at.ops, at.d
    if isinstance(prefix, PublicPrefix):
        return [prefix.run(rt, [P[0]], prefix.pv_lin(c, q))[0] for P, q in zip(PL, qsets)]
    m, blk = divmod(u_pre, d.d_head)
    if at.bsgs:
        blk = _bsgs_block_of(blk, d.d_head)
    accs = []
    for P in PL:
        if periodic is not None:
            v0 = 0.5 * np.asarray(prefix[1])
            accs.append(rt.mult_mask(P[m], ("pf.pre.v", _vkey(v0)), lambda: v0))
            continue
        pb = rt.mult_mask(P[m], ("pf.bsel", blk), lambda: np.where(np.arange(d.N) // d.tH == blk, 0.5, 0.0))
        pb = rotsum(ops, pb, d.tH, d.N)
        accs.append(rt.mult_mask(pb, ("pf.pre.v", _vkey(prefix[1])), lambda: np.asarray(prefix[1]))
                    if _PRE_PERIODIC else ops.mult_pt(pb, prefix[1]))
    return accs
