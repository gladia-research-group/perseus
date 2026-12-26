"""The zero-padded 3 x 3 depthwise convolution on a grid of tokens (layout.TokenGrid), one level.

Every term is one rotation of X_g, or of the ciphertext W holding the halves next to it, times one plaintext (the
channel's filter weight, the column mask and the half-lane mask folded)."""
from __future__ import annotations

import numpy as np

from perseus.settings import switch_on
from perseus.impl.prefill import join, split

from .layout import LANES, NCH, TokenGrid, lane_vec, slot_of

# SANA_DW_HOIST=1: the depthwise convolution's rotations of each source issued back to back per output (a rotation grid);
# the masked terms then accumulate in the same order. Exact. Its own switch (op order changes)
DW_HOIST = switch_on("SANA_DW_HOIST", at_import=True)


def depthwise3x3(rt, grid: TokenGrid, U, w, bias, site):
    """U[g][k] (channels k NCH + r, real-valued features in both halves) -> the zero-padded 3 x 3 depthwise
    convolution with per-channel filters w (C, 3, 3) plus bias (C,)."""
    conv = _tight if grid.tight else _loose
    halves = [[split(rt.ops, x) for x in row] for row in U]
    return conv(rt, grid, U, halves, _next_halves(rt.ops, halves), w, bias, site)


def rotations(grid: TokenGrid):
    """The lane rotations of the convolution on `grid`."""
    return {t[1] for t in (_tight_terms(grid) if grid.tight else _loose_terms())}


def _next_halves(ops, halves):
    """Wv[j] = B_{j-1} + i A_j for j = 0 .. G (W_g = Wv[g + 1]; B_{-1} = A_G = 0). split gives (2A, 2B): the masks
    carry the 1/2."""
    G, Wv = len(halves), []
    for j in range(G + 1):
        row = []
        for k in range(len(halves[0])):
            b2 = halves[j - 1][k][1] if j > 0 else None
            a2 = halves[j][k][0] if j < G else None
            row.append(ops.mult_i(a2) if b2 is None else join(ops, b2, a2))
        Wv.append(row)
    return Wv


def _weight(w, k, ky, dx):
    """The weight w[c, ky, dx + 1] of block k's channels."""
    wc = np.zeros(NCH)
    c0 = k * NCH
    n = max(0, min(NCH, w.shape[0] - c0))
    wc[:n] = w[c0:c0 + n, ky, dx + 1]
    return wc


def _add_bias(rt, acc, bias, k, site):
    bc = np.zeros(NCH)
    c0 = k * NCH
    n = max(0, min(NCH, len(bias) - c0))
    bc[:n] = bias[c0:c0 + n]
    if np.any(bc):
        acc = rt.add_mask(acc, (site, "dw.bias", k), lambda: lane_vec(np.ones(LANES), bc) * (1.0 + 1.0j))
    return acc


# ── loose rows ──────────────────────────────────────────────────────────────────────────────────────────────────────
#
# Token slot p = 128 g + 64 half + lane sits on image row p // 32, column lane % 32 (a token where the column is under
# the image's side). A horizontal neighbour is one lane away (masked at the image's edges). A vertical neighbour is 32
# lanes away in the same half, or crosses to the other half: row 4g + 1 (real, lanes 32-63) continues in row 4g + 2
# (imaginary, lanes 0-31), row 4g + 3 (imaginary) in row 4g + 4 (ciphertext g + 1, real). So the row below of
# X_g = A_g + i B_g is X_g rotated by 32 lanes on lanes 0-31 and W_g = B_g + i A_{g+1} rotated by -32 lanes on lanes
# 32-63; the row above is X_g rotated by -32 on lanes 32-63 and W_{g-1} rotated by 32 on lanes 0-31 (A_G = B_{-1} = 0:
# the zero padding).

def _loose_terms():
    """[(source, lane rotation, dx, lane mask)]: source 'x' (X_g), 'w_below' (W_g), 'w_above' (W_{g-1})."""
    lo = (np.arange(LANES) < 32).astype(float)
    hi = 1.0 - lo
    out = []
    for dx in (-1, 0, 1):
        out.append(("x", dx, 1, dx, np.ones(LANES)))                 # same row: dy = 0 -> kernel row 1
        out.append(("x", 32 + dx, 2, dx, lo))                          # row below, same half
        out.append(("w_below", dx - 32, 2, dx, hi))                    # row below, next half
        out.append(("x", dx - 32, 0, dx, hi))                          # row above, same half
        out.append(("w_above", 32 + dx, 0, dx, lo))                    # row above, previous half
    return out


def _loose_mask(grid, w, k, ky, dx, lanes_m):
    """The plaintext of one term on channel block k: the weight times the column-validity and lane masks, evaluated at
    the source lane's destination (the mask is on the output lane): a token reads its neighbours inside the image only
    (an empty slot, outside it, reads its own row's as if the image went on)."""
    col = grid.col_of_lane()
    valid = ((col + dx >= 0) & ((col + dx < grid.img) | (col >= grid.img)) & (col + dx < 32)).astype(float) * lanes_m
    return lane_vec(valid, _weight(w, k, ky, dx))


def _loose(rt, grid, U, halves, Wv, w, bias, site):
    ops = rt.ops
    out = []
    terms = _loose_terms()
    for g in range(len(U)):
        row = []
        for k in range(len(U[0])):
            acc = None
            for src, rot, ky, dx, lanes_m in terms:
                if src == "x":
                    x, sc = U[g][k], 1.0
                elif src == "w_below":
                    x, sc = Wv[g + 1][k], 0.5
                else:
                    x, sc = Wv[g][k], 0.5
                xr = ops.rotate(x, rot) if rot else x
                m = rt.mult_mask(xr, (site, "dw", k, src, rot, ky, dx),
                                 lambda k=k, ky=ky, dx=dx, lm=lanes_m, sc=sc: sc * _loose_mask(grid, w, k, ky, dx, lm))
                acc = m if acc is None else ops.add(acc, m)
            row.append(_add_bias(rt, acc, bias, k, site))
        out.append(row)
    return out


# ── tight rows ──────────────────────────────────────────────────────────────────────────────────────────────────────
#
# Token slot p = 128 g + 64 half + lane sits on image row p // img, column p % img (a token where p < img^2). The
# neighbour (dy, dx) is d = img dy + dx slots away: lane + d of the same half where that is a lane, else of the next
# half (lane + d - 64) or the previous one (lane + d + 64). The half after the real part of X_g = A_g + i B_g is its
# imaginary part and the half after that the real part of X_{g+1}, so the next halves of both are W_g = B_g + i A_{g+1}
# and the previous ones W_{g-1} (A_G = B_{-1} = 0: the zero padding above the image; below it the masks). A token reads
# a neighbour inside the image only (its column + dx on the row, the slot + d a token), and the two halves sit at
# different image columns unless 64 is a multiple of img, so the mask m_re of the real part differs from the imaginary
# part's m_im: m_re Re(t) + i m_im Im(t) = t (m_re + m_im) / 2 + conj(t) (m_re - m_im) / 2, the second product on the
# rotation of the source's conjugate (skipped where the masks agree).

def _tight_terms(grid):
    """[(source, lane rotation, kernel row, dx)]: source 'x' (X_g), 'w_below' (W_g), 'w_above' (W_{g-1})."""
    img, out = grid.img, []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            d = img * dy + dx
            out.append(("x", d, dy + 1, dx))
            if d > 0:
                out.append(("w_below", d - LANES, dy + 1, dx))
            if d < 0:
                out.append(("w_above", d + LANES, dy + 1, dx))
    return out


def _tight_lanes(grid, g, src, rot, dx):
    """(m_re, m_im): per lane of chunk pair g's halves, 1 where the term's source lane is this neighbour and a token
    may read it (a slot past the image reads the slots around it as if they were its rows)."""
    img = grid.img
    d = rot + (LANES if src == "w_below" else -LANES if src == "w_above" else 0)
    lane = np.arange(LANES)
    here = {"x": (lane + d >= 0) & (lane + d < LANES), "w_below": lane + d >= LANES, "w_above": lane + d < 0}[src]
    out = []
    for half in (0, 1):
        p = slot_of(g, half)
        col = p % img
        end = np.where(p < img * img, img * img, grid.slots)
        out.append((here & (col + dx >= 0) & (col + dx < img) & (p + d >= 0) & (p + d < end)).astype(float))
    return out


def _tight(rt, grid, U, halves, Wv, w, bias, site):
    ops = rt.ops
    G = len(U)
    conj = {}

    def conj_of(kind, j, k):
        """2 conj(X_j) or 2 conj(Wv[j]) of block k from the halves (no key switch)."""
        if (kind, j, k) not in conj:
            if kind == "x":
                a2, b2 = halves[j][k]
            else:
                a2 = halves[j - 1][k][1] if j > 0 else None            # Wv[j] = a2 / 2 + i b2 / 2
                b2 = halves[j][k][0] if j < G else None
            conj[(kind, j, k)] = (ops.negate(ops.mult_i(b2)) if a2 is None else a2 if b2 is None
                                  else ops.sub(a2, ops.mult_i(b2)))
        return conj[(kind, j, k)]
    terms = _tight_terms(grid)

    def products(g, k):
        """Output (g, k)'s products, in order: (source, rotation, the mask's key, the mask's builder)."""
        for src, rot, ky, dx in terms:
            m_re, m_im = _tight_lanes(grid, g, src, rot, dx)
            if src == "x":
                x, sc, kind, j = U[g][k], 1.0, "x", g
            elif src == "w_below":
                x, sc, kind, j = Wv[g + 1][k], 0.5, "w", g + 1
            else:
                x, sc, kind, j = Wv[g][k], 0.5, "w", g
            for part, lm in (("s", 0.5 * (m_re + m_im)), ("a", 0.5 * (m_re - m_im))):
                if np.any(lm):
                    y, s2 = (x, sc) if part == "s" else (conj_of(kind, j, k), 0.5)
                    yield (y, rot, (site, "dw", k, src, rot, ky, dx, part, lm.tobytes()),
                           lambda ky=ky, dx=dx, lm=lm, s2=s2: s2 * lane_vec(lm, _weight(w, k, ky, dx)))
    out = []
    for g in range(G):
        row = []
        for k in range(len(U[0])):
            acc, done, todo = None, {}, products(g, k)
            if DW_HOIST:                     # each source's rotations back to back (a grid: one ModUp per source)
                todo = list(todo)
                done = _rotate_all(ops, todo)
            for y, rot, key, build in todo:
                yr = y if not rot else done[(id(y), rot)] if DW_HOIST else ops.rotate(y, rot)
                m = rt.mult_mask(yr, key, build)
                acc = m if acc is None else ops.add(acc, m)
            row.append(_add_bias(rt, acc, bias, k, site))
        out.append(row)
    return out


def _rotate_all(ops, todo):
    """{(id(source), rotation): ciphertext} of the products' rotations, issued source by source."""
    rots = {}
    for y, rot, *_ in todo:
        _y, steps = rots.setdefault(id(y), (y, []))
        if rot and rot not in steps:
            steps.append(rot)
    done = {}
    for i, (y, steps) in rots.items():
        for r, yr in zip(steps, ops.rotate_many(y, steps) if steps else []):
            done[(i, r)] = yr
    return done
