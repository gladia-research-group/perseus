"""The hidden-width tensors (1152 channels: blocks 0 and 1 full, block 2 holding 128 real channels and 384 padding
rows): the residual stream, a linear attention's q, k, v and output. `Rows` carries every block of every chunk pair;
`Folded` one ciphertext of block 2 per group of FOLD_PAIRS = 4 chunk pairs, whose sub-block j (channel rows
[128 j, 128 j + 128)) holds block 2's real channels of chunk pair 4 f + j, on the same lanes: 15 -> 12 ciphertexts at
5 chunk pairs, 12 -> 9 at 4. FOLD (SANA_HIDDEN_FOLD, read at import: a plan is cut for one of the two) picks one."""
from __future__ import annotations

import numpy as np

from perseus.settings import switch_on

from .layout import LANES, N, NCH, lane_vec, padv

# Nothing is unfolded on the way:
#   - a PCMM reading a folded input takes pair g's block 2 as the folded ciphertext rotated by 128 j rows (no level: its
#     other rows meet the padding's zero weight rows);
#   - a PCMM writing a hidden output computes blocks 0 and 1 per pair as before and the folded block as ONE linear over
#     the group's inputs with a block-diagonal weight (pair j's inputs -> sub-block j): one finish per folded ciphertext
#     instead of one per pair; both share the unfolded linear's weight scale, shift and stamp;
#   - the norms read the folded block through the masks they multiply by anyway (blocked.norm_blocked row0);
#   - the linear attention's heads (32 channels) stay inside a sub-block: the per-head token sums over pairs become a
#     2-step row ladder over the sub-blocks (no level), the key's RMS scale reaches the folded ReLU as the sum of the
#     pairs' scales on their sub-blocks (one mask product, where the packed block-2 chains masked it already).
FOLD = switch_on("SANA_HIDDEN_FOLD", at_import=True)
BLOCKS = 3                               # channel blocks of the hidden width
FOLD_PAIRS = 4
RB = NCH // FOLD_PAIRS                   # 128 rows per sub-block = block 2's real channels
DIM = 2 * NCH + RB                       # the hidden width


def group(f, G):
    """The chunk pairs of folded ciphertext f, of G."""
    return list(range(FOLD_PAIRS * f, min(G, FOLD_PAIRS * (f + 1))))


def n_folded(G):
    """Folded ciphertexts per hidden tensor of G chunk pairs."""
    return -(-G // FOLD_PAIRS)


def rotations():
    """The row rotations the fold uses (pair j's sub-block to rows 0-127 and back; the sub-block ladder)."""
    s = {j * RB * LANES for j in range(1, FOLD_PAIRS)}
    return s | {-x for x in s} | {(N - x) % N for x in s}


def sub_mask(j):
    """Slot vector: 1 on sub-block j's rows, 0 elsewhere."""
    ch = np.zeros(NCH)
    ch[j * RB:(j + 1) * RB] = 1.0
    return lane_vec(np.ones(LANES), ch)


def sub_total(rt, x):
    """Each sub-block's rows hold the sum over the sub-blocks (the pairs of a folded ciphertext): 2 rotations."""
    return rt.ops.rotate_and_sum(x, RB * LANES, NCH * LANES)


class Rows(list):
    """A plain hidden-width tensor: X[g][k], every block of every chunk pair."""

    def flat(self):
        return [x for row in self for x in row]

    @classmethod
    def from_flat(cls, xs, G):
        return cls(xs[g * BLOCKS:(g + 1) * BLOCKS] for g in range(G))

    def map(self, fn):
        return Rows([fn(x) for x in row] for row in self)

    def add(self, ops, other):
        return Rows([ops.add(a, b) for a, b in zip(ra, rb)] for ra, rb in zip(self, other))

    def pcmm_rows(self, rt, t):
        return self

    def norm(self, rt, cfg, ch, B):
        from perseus.impl.blocked import norm_blocked
        return Rows(norm_blocked(rt, self, cfg, ch, B))

    def unscale(self, rt, r, site):
        """The tensor times r per channel."""
        if np.all(r == 1.0):
            return self
        rv = padv(r, BLOCKS * NCH)
        return Rows(_unscale_rows(rt, self, rv, site))


def _unscale_rows(rt, rows, rv, site):
    return [[rt.mult_mask(x, (site, "unscale", k), lambda k=k: lane_vec(np.ones(LANES), rv[k * NCH:(k + 1) * NCH]))
             for k, x in enumerate(row)] for row in rows]


class Folded:
    """A folded hidden-width tensor: rows[g] = [block 0, block 1], rem[f] (see the module docstring)."""

    def __init__(self, rows, rem):
        self.rows, self.rem = [list(r) for r in rows], list(rem)
        assert len(self.rem) == n_folded(len(self.rows))

    @staticmethod
    def n_cts(G):
        return 2 * G + n_folded(G)

    def flat(self):
        return [x for r in self.rows for x in r] + list(self.rem)

    @classmethod
    def from_flat(cls, xs, G):
        xs = list(xs)
        assert len(xs) == cls.n_cts(G), (len(xs), cls.n_cts(G))
        return cls([xs[2 * g:2 * g + 2] for g in range(G)], xs[2 * G:])

    def map(self, fn):
        return Folded([[fn(x) for x in r] for r in self.rows], [fn(x) for x in self.rem])

    def add(self, ops, other):
        return Folded([[ops.add(a, b) for a, b in zip(ra, rb)] for ra, rb in zip(self.rows, other.rows)],
                      [ops.add(a, b) for a, b in zip(self.rem, other.rem)])

    def pcmm_rows(self, rt, t):
        """Per pair g the PCMM's three input blocks: blocks 0, 1 and the folded ciphertext with pair g's sub-block
        rotated to rows 0-127 (its other rows meet zero weight rows). The folded ciphertext is hinted to the PCMM entry
        before its rotations, so its pairs' copies share one refresh."""
        from perseus.impl.pcmm import hint_entry
        ops = rt.ops
        cache = {}

        def down(f, j):
            if (f, j) not in cache:
                if (f, 0) not in cache:
                    cache[f, 0] = hint_entry(rt, self.rem[f], t)
                cache[f, j] = ops.rotate(cache[f, 0], j * RB * LANES) if j else cache[f, 0]
            return cache[f, j]
        return [row + [down(g // FOLD_PAIRS, g % FOLD_PAIRS)] for g, row in enumerate(self.rows)]

    def norm(self, rt, cfg, ch, B):
        """norm_blocked on each pair's blocks (its block 2 = its folded ciphertext, row0 its sub-block), then the
        pairs' block-2 outputs (zero off their own rows) summed."""
        from perseus.impl.blocked import norm_blocked
        G = len(self.rows)
        out = norm_blocked(rt, [row + [self.rem[g // FOLD_PAIRS]] for g, row in enumerate(self.rows)], cfg, ch, B,
                           row0=lambda g, k: RB * (g % FOLD_PAIRS) if k == 2 else 0)
        rem = []
        for f in range(n_folded(G)):
            acc = None
            for g in group(f, G):
                acc = out[g][2] if acc is None else rt.ops.add(acc, out[g][2])
            rem.append(acc)
        return Folded([r[:2] for r in out], rem)

    def unscale(self, rt, r, site):
        """The tensor times r per channel (the folded block's scales tiled over its sub-blocks)."""
        if np.all(r == 1.0):
            return self
        rv = padv(r, BLOCKS * NCH)
        rows = _unscale_rows(rt, self.rows, rv, site)
        tile = np.tile(rv[2 * NCH:2 * NCH + RB], FOLD_PAIRS)
        return Folded(rows, [rt.mult_mask(x, (site, "unscale.fold"), lambda: lane_vec(np.ones(LANES), tile))
                             for x in self.rem])


Hidden = Folded if FOLD else Rows


def unfold_vals(vals, G):
    """Slot vectors of a folded tensor (Folded.flat order) -> [g][3] slot vectors of the unfolded layout."""
    vals = [np.asarray(v) for v in vals]
    out = []
    for g in range(G):
        f, j = divmod(g, FOLD_PAIRS)
        b2 = np.roll(vals[2 * G + f], -j * RB * LANES).reshape(NCH, LANES).copy()
        b2[RB:] = 0.0
        out.append([vals[2 * g], vals[2 * g + 1], b2.reshape(N)])
    return out


# ── PCMM weights ────────────────────────────────────────────────────────────────────────────────────────────────────

def fold_out_cols(n_out):
    """The output blocks that are a hidden tensor's block 2 (one tensor: n_out 3; q, k, v: n_out 9)."""
    assert n_out % 3 == 0, n_out
    return [3 * t + 2 for t in range(n_out // 3)]


def fold_weight(W, b, n_in, nch, n_pairs, cols):
    """The folded block's linear for a group of n_pairs pairs: inputs = the pairs' n_in blocks each (pair-major), outputs
    = one block per tensor in `cols`, sub-block j <- pair j's channels [cols[t] nch, cols[t] nch + RB) of W."""
    Wf = np.zeros((n_pairs * n_in * nch, len(cols) * nch))
    bf = np.zeros(len(cols) * nch)
    for j in range(n_pairs):
        for t, c in enumerate(cols):
            Wf[j * n_in * nch:(j + 1) * n_in * nch, t * nch + j * RB:t * nch + (j + 1) * RB] = W[:, c * nch:c * nch + RB]
            bf[t * nch + j * RB:t * nch + (j + 1) * RB] = b[c * nch:c * nch + RB]
    return Wf, bf
