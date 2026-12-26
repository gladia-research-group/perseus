"""Where a score sits: the key offsets a query chunk reads, their blocks in the score ciphertexts, the slots that hold a
real score, and the packing of a chunk pair into one softmax (over the heads: hp, over the keys: kp)."""
from __future__ import annotations

import numpy as np

from ..poly import rotsum
from .chunks import Chunks
from .switches import _ATTN_PAIR, _BSGS, _PACK


def _offsets(ch: Chunks, c: int):
    """(u, c', e) of query chunk c: every earlier chunk at all t offsets, its own chunk at e < its lane count.
    Bidirectional: every chunk c' at every cyclic lane offset e (key lane (lane - e) mod t), u = c' t + e."""
    if ch.bidir:
        return [(cp * ch.t + e, cp, e) for cp in range(ch.n_chunks) for e in range(ch.t)]
    out = []
    nq = len(ch.lanes(c))
    for cp in range(c, -1, -1):
        for e in range(nq if cp == c else ch.t):
            out.append(((c - cp) * ch.t + e, cp, e))
    return out


def _kcs(ch: Chunks, pos):
    """Keys each query lane attends: its position + 1 (causal), or every unpadded key (bidirectional)."""
    return [ch.n_keys] * len(pos) if ch.bidir else [p + 1 for p in pos]


def prefix_offset(ch: Chunks, c: int) -> int:
    """Score offset of the public prefix key for chunk c: first unused own-chunk offset if partial, else (c + 1) t."""
    nq = len(ch.lanes(c))
    return nq if nq < ch.t else c * ch.t + ch.t


def public_offset(ch: Chunks, c: int) -> int:
    """Key offset of chunk c's first public key: past its own offsets whatever its lane count (fixed weights)."""
    return c * ch.t + ch.t


def _bsgs_on(ch: Chunks) -> bool:
    return _BSGS and _ATTN_PAIR and _PACK > 0


def _bsgs_block_offset(blk, d_head: int):
    """PF_ATTN_BSGS: the key offset (in its score ciphertext) of score block blk. Window a (W = d_head / 2^l blocks)
    holds giant step g of the pair (2a, 2a + 1) at blocks a W + 2 g, a W + 2 g + 1: offsets 2a + 2^(l+1) g + (0, 1)."""
    W = d_head >> _PACK
    rem = blk % W
    return 2 * (blk // W) + rem % 2 + (2 << _PACK) * (rem // 2)


def _bsgs_block_of(off: int, d_head: int) -> int:
    """PF_ATTN_BSGS: the score block of key offset `off` (< d_head), the inverse of _bsgs_block_offset."""
    return int(np.flatnonzero(_bsgs_block_offset(np.arange(d_head), d_head) == off)[0])


def _layout_tag(ch: Chunks) -> tuple:
    """Mask-key part of the score block order."""
    return ("bsgs", _PACK) if _bsgs_on(ch) else ()


def _score_valid(d, ch: Chunks, c: int, m: int, prefix: bool = False):
    """(N,) bool: slots of score ciphertext m of query chunk c holding a real score (`prefix`: at prefix_offset)."""
    nq = len(ch.lanes(c))
    i = np.arange(d.N)
    blk, h, lane = i // d.tH, (i % d.tH) // d.t, i % d.t
    u = m * d.d_head + (_bsgs_block_offset(blk, d.d_head) if _bsgs_on(ch) else blk)
    if ch.bidir:
        key = (u // ch.t) * ch.t + (lane - u % ch.t) % ch.t
        return (h < d.H_real) & (lane < nq) & (u < ch.n_chunks * ch.t) & (key < ch.n_keys)
    same = u < ch.t
    reg = (u < c * ch.t + ch.t) & np.where(same, lane >= u, True)
    if isinstance(prefix, tuple) and prefix and prefix[0] == "pub":     # PublicPrefix: P offsets, every lane
        u0 = public_offset(ch, c)
        reg = reg | ((u >= u0) & (u < u0 + prefix[1]))
    elif prefix:
        bos = u == prefix_offset(ch, c)
        reg = (reg & ~bos) | bos
    return (h < d.H_real) & (lane < nq) & reg


def _hp(k: int):
    """PF_SM_HPACK's chunk name of query chunk pair (2k, 2k + 1) ("hp" for the first)."""
    return "hp" if k == 0 else ("hp", k)


def _hp_pair(c):
    """The first chunk of a head-packed chunk name, or None."""
    if c == "hp":
        return 0
    return 2 * c[1] if isinstance(c, tuple) and c[0] == "hp" else None


def _hp_valid(d, ch: Chunks, m: int, c0: int = 0):
    """PF_SM_HPACK: score ciphertext m of the head-packed softmax: chunk c0's on the first half of the heads, chunk
    c0 + 1's moved half a group up."""
    return _score_valid(d, ch, c0, m) | np.roll(_score_valid(d, ch, c0 + 1, m), d.tH // 2)


def _kp(k: int = 0):
    """PF_SM_KPACK's chunk name of query chunk pair (2k, 2k + 1)."""
    return ("kp", k)


def _kp_pair(c):
    """The first chunk of a key-packed chunk name, or None."""
    return 2 * c[1] if isinstance(c, tuple) and c[0] == "kp" else None


def _pair_of(c):
    """The first chunk of a packed (head or key) chunk name, or None."""
    c0 = _hp_pair(c)
    return c0 if c0 is not None else _kp_pair(c)


def _kp_win(d, ch: Chunks) -> int:
    """PF_SM_KPACK's window in score blocks: a BSGS window (W = d_head / 2^PACK), else the whole ciphertext."""
    return d.d_head >> _PACK if _bsgs_on(ch) else d.d_head


def _kp_upper(d, ch: Chunks):
    """(N,) bool: the second half of every window's blocks (chunk 2k + 1's after the move)."""
    W = _kp_win(d, ch)
    return (np.arange(d.N) // d.tH) % W >= W // 2


def _kp_shift(d, ch: Chunks) -> int:
    """PF_SM_KPACK's move of chunk 2k + 1's scores, in slots: half a window up."""
    return _kp_win(d, ch) // 2 * d.tH


def _kp_valid(d, ch: Chunks, m: int, c0: int, prefix: bool):
    return _score_valid(d, ch, c0, m, prefix) | np.roll(_score_valid(d, ch, c0 + 1, m, prefix), _kp_shift(d, ch))


def _kp_fits(d, ch: Chunks, prefix: bool) -> bool:
    """Chunks 0 and 1 key-pack: one score ciphertext each (every offset, the prefix's too, below d_head) and every
    valid score of both in the first half of its window."""
    W = _kp_win(d, ch)
    if ch.bidir or ch.n_chunks != 2 or d.N // d.tH != d.d_head or W < 2 or W % 2:
        return False
    us = [u for c in (0, 1) for u, _, _ in _offsets(ch, c)] + ([prefix_offset(ch, c) for c in (0, 1)] if prefix else [])
    if max(us) >= d.d_head:
        return False
    up = _kp_upper(d, ch)
    return not any((_score_valid(d, ch, c, 0, prefix) & up).any() for c in (0, 1))


def _kp_sum(rt, D, ch: Chunks):
    """PF_SM_KPACK's denominator: on every block the sum over its own half window across the windows (chunk 2k's on
    the first halves, 2k + 1's on the second): the windows summed, each half window summed onto its start, the starts
    selected (a level) and broadcast back over their half."""
    ops, d = rt.ops, rt.dims
    W = _kp_win(d, ch)
    h = W // 2
    if W * d.tH < d.N:
        D = rotsum(ops, D, W * d.tH, d.N)
    D = rotsum(ops, D, d.tH, h * d.tH)
    D = rt.mult_mask(D, ("pf.kp.sel", W), lambda: ((np.arange(d.N) // d.tH) % h == 0).astype(float))
    return ops.rotate_and_sum(D, -d.tH, h * d.tH)


def _upper_of(d, ch: Chunks, c):
    """The second-t-lanes selector of a packed chunk name's per-lane vectors (None: the upper heads)."""
    return _kp_upper(d, ch) if _kp_pair(c) is not None else None


def _valid_of(d, ch: Chunks, c, m: int, prefix: bool = False):
    c0 = _hp_pair(c)
    if c0 is not None:
        return _hp_valid(d, ch, m, c0)
    c0 = _kp_pair(c)
    return _kp_valid(d, ch, m, c0, prefix) if c0 is not None else _score_valid(d, ch, c, m, prefix)


def _kcs_of(ch: Chunks, c):
    """Keys per query lane of chunk c; a packed pair: chunk c0's lanes, then chunk c0 + 1's (t each)."""
    c0 = _pair_of(c)
    if c0 is not None:
        k0 = _kcs(ch, ch.lanes(c0))
        return k0 + [1] * (ch.t - len(k0)) + _kcs(ch, ch.lanes(c0 + 1))
    return _kcs(ch, ch.lanes(c))


def _periodic_valid(d, ch: Chunks, c: int):
    """(N,) bool: the slots of a tH-periodic prefix score ciphertext holding a real score."""
    i = np.arange(d.N)
    return ((i % d.tH) // d.t < d.H_real) & (i % d.t < len(ch.lanes(c)))
