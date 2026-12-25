"""Conv2d on the multiplexed channel layout (Lee et al., ICML 2022): every ciphertext is full at every resolution, a
strided conv needs no repack.

A map of C channels of H x H pixels at gap g lives in blocks of GRID x GRID slots (GRID a power of two, g H <= GRID);
a block holds g^2 channels, channel sub-index (u, v) in [0, g)^2 at block slot (g h + u) GRID + (g w + v), and a
ciphertext holds `nb` distinct blocks (replicated to fill the slots, so block offsets are cyclic). A stride-s conv from
gap g to gap g s maps output (h, w) to input (s h + di, s w + dj): the slot offset is
    d S + (g di + ui - uo) GRID + (g dj + vi - vo)
whatever the pixel, so the conv is a sum of plaintext diagonals times rotations (`LinearMap`), each diagonal carrying
the weights, the padding mask and the output-validity mask (every slot that is not a valid output pixel is an exact
0), one level per conv. The grid's spare rows / columns (GRID > g H) are those zeros: a rotation by one pixel reads
zero padding there.

`LinearMap` is the generic engine: the diagonals {offset: plaintext} of one (output ct, input ct) pair, applied as
baby-step / giant-step (the baby rotations of an input ciphertext hoisted once, the giants after the sum over inputs),
the split chosen per map to minimise the rotations.

A map that leaves most of the ciphertext to copies of its channels can let them share the work: copies shifted against
each other (`SkewGeom`, `spread`) each compute the products they have nearest, and rotate-and-adds sum them (`copy_map`,
`table_map`); `FoldedMap` makes the imaginary part one more reader. Same output, same one level, fewer products."""
from __future__ import annotations

import dataclasses
from functools import cached_property

import numpy as np


def _pow2(n):
    return 1 << max(int(n) - 1, 0).bit_length()


@dataclasses.dataclass(frozen=True)
class MGeom:
    """C channels of H x H pixels at gap g, blocks of grid x grid slots, `slots` slots per ciphertext."""
    C: int
    H: int
    g: int
    grid: int
    slots: int = 1 << 15

    def __post_init__(self):
        assert self.g * self.H <= self.grid and self.slots % (self.grid * self.grid) == 0, self

    @property
    def S(self):
        return self.grid * self.grid

    @property
    def Q(self):
        return self.slots // self.S

    @property
    def sub(self):
        return self.g * self.g

    @property
    def cpc(self):
        """Channels per ciphertext (a power of two, at most Q g^2)."""
        return min(_pow2(self.C), self.Q * self.sub)

    @property
    def nb(self):
        """Distinct blocks per ciphertext (replicated Q / nb times)."""
        return max(1, self.cpc // self.sub)

    @property
    def n_ct(self):
        return -(-self.C // self.cpc)

    def chan_pos(self, l):
        """Local channel l -> (block, u, v)."""
        l = np.asarray(l)
        b, s = l // self.sub, l % self.sub
        return b, s // self.g, s % self.g

    def blocks(self):
        """The channel block each of the Q blocks holds."""
        return np.arange(self.Q) % self.nb

    def pixel_index(self):
        """(H, H) block-slot offsets of the pixels at sub-position (0, 0)."""
        h = np.arange(self.H)
        return (self.g * h[:, None]) * self.grid + self.g * h[None, :]

    def pack(self, x):
        """(C, H, H) -> n_ct slot vectors (every replica filled, the rest 0)."""
        x = np.asarray(x, dtype=np.float64)
        assert x.shape == (self.C, self.H, self.H), (x.shape, self)
        pix = self.pixel_index()
        out = []
        for j in range(self.n_ct):
            v = np.zeros(self.slots)
            for l in range(self.cpc):
                c = j * self.cpc + l
                if c >= self.C:
                    continue
                b, u, w = self.chan_pos(l)
                for q in range(b, self.Q, self.nb):
                    v[q * self.S + u * self.grid + w + pix] = x[c]
            out.append(v)
        return out

    def unpack(self, vecs):
        """n_ct slot vectors -> (C, H, H), read from each channel's first replica."""
        pix = self.pixel_index()
        x = np.zeros((self.C, self.H, self.H))
        for c in range(self.C):
            b, u, w = self.chan_pos(c % self.cpc)
            x[c] = np.asarray(vecs[c // self.cpc]).real[b * self.S + u * self.grid + w + pix]
        return x


@dataclasses.dataclass(frozen=True)
class SkewGeom(MGeom):
    """MGeom whose copies differ: copy j holds the channel blocks cyclically shifted by j `shift`. A slot-wise function
    (the ReLU) does not care; in a conv from it to MGeom (`copy_map`) every copy reads other channels."""

    @property
    def shift(self):
        return max(1, self.nb * self.nb // self.Q)

    def blocks(self):
        q = np.arange(self.Q)
        return (q + self.shift * (q // self.nb)) % self.nb

    def pack(self, x):
        return [v.reshape(self.Q, self.S)[self.blocks()].reshape(-1) for v in MGeom.pack(self, x)]


def _centered(k, n):
    k = int(k) % n
    return k - n if k > n // 2 else k


class StreamBank:
    """The streamed maps' plaintexts as coefficient rows (planned runs: `Kind::CoeffSum`, the device expands each
    float32 row inside the sum; examples/llama's streamed linears): every streamed map is one linear `name` whose
    rows are its terms in `apply` order (numbered at the first apply, the same order every apply)."""

    def __init__(self):
        self.rows = {}          # name -> [vector callables] in row order
        self.rows_idx = {}      # (name, jo, giant) -> row indices
        self._tags = {}

    def add(self, name, vecs):
        rows = self.rows.setdefault(name, [])
        i0 = len(rows)
        rows.extend(vecs)
        return np.arange(i0, i0 + len(vecs))

    def vector(self, name, i):
        v = self.rows[name][int(i)]
        return v() if callable(v) else v

    def counts(self):
        return {k: len(v) for k, v in self.rows.items()}

    def load_tags(self, path):
        """Tags measured by an earlier run (save_tags): each row's checked against its vector when first used for 1
        row in 64 (a stale file raises)."""
        import os
        if path and os.path.exists(path):
            d = np.load(path)
            for k in d.files:
                self._tags[k] = {i: f for i, f in enumerate(d[k])}
            self._check = True

    def save_tags(self, path):
        np.savez(path, **{k: np.stack([t[i] for i in range(len(t))]) for k, t in self._tags.items()
                          if len(t) == len(self.rows.get(k, ())) and len(t)})

    def tags(self, name, idx):
        from perseus.impl.stream import pt_tag_fields
        t = self._tags.setdefault(name, {})
        for i in idx:
            if int(i) not in t:
                t[int(i)] = pt_tag_fields(self.vector(name, i))
            elif getattr(self, "_check", False) and int(i) % 64 == 0:
                f = pt_tag_fields(self.vector(name, i))
                if tuple(f) != tuple(t[int(i)]):
                    raise RuntimeError(f"stale stream tag cache: {name}#{int(i)} {tuple(t[int(i)])} != {tuple(f)}")
        return np.stack([t[int(i)] for i in idx]).astype(np.int32)

    def coeff_rows(self, name, out=None, block=32, threads=None):
        """(rows, 2 slots) float32: layout.coeff_rows of every row's slot vector (the same map as a scatter, an FFT and
        the twist's real part). Blocks of `block` rows on `threads` threads (default: the CPUs this process may use),
        each with a one-worker FFT: the numpy passes, not the FFT, bound a block, and they release the GIL."""
        import os
        from concurrent.futures import ThreadPoolExecutor
        import scipy.fft as sf
        from perseus.impl.layout import _coeff_tables
        rows = self.rows[name]
        slots = len(self.vector(name, 0))
        n = 2 * slots
        up, un, tw = _coeff_tables(slots)
        twr, twi = tw.real / n, tw.imag / n
        if out is None:
            out = np.empty((len(rows), n), dtype=np.float32)

        def one(r0):
            r1 = min(r0 + block, len(rows))
            v = np.stack([self.vector(name, i) for i in range(r0, r1)]).astype(np.complex128)
            w = np.empty((r1 - r0, n), dtype=np.complex128)
            w[:, up] = v
            w[:, un] = v.conj()
            W = sf.fft(w, axis=1, workers=1, overwrite_x=True)
            o = out[r0:r1]
            np.multiply(W.real, twr, out=o, casting="unsafe")
            o -= (W.imag * twi).astype(np.float32)
        with ThreadPoolExecutor(threads or len(os.sched_getaffinity(0))) as ex:
            list(ex.map(one, range(0, len(rows), block)))
        return out


class _LazyRowVecs:
    """`StreamRows.pts` for the twin: row i's slot vector on demand."""

    def __init__(self, bank, name):
        self.bank, self.name = bank, name

    def __getitem__(self, i):
        return self.bank.vector(self.name, i)


def _sum_terms(ops, terms, name, bank, rows_key):
    """sum_t ct_t * vec_t: `terms` [(ct, vector callable, plaintext key)]. A map with a `bank` (and ops with the
    fused streamed sum) records one mult_coeff_sum over its rows; else mult_pt + add_inplace (the named plaintexts)."""
    if bank is not None and hasattr(ops, "mult_coeff_sum"):
        from perseus.impl.stream import StreamRows
        idx = bank.rows_idx.get((name,) + rows_key)
        if idx is None:
            idx = bank.rows_idx[(name,) + rows_key] = bank.add(name, [v for _c, v, _k in terms])
        rows = StreamRows(name, idx, _LazyRowVecs(bank, name))
        tags = bank.tags(name, idx)
        return ops.mult_coeff_sum([c for c, _v, _k in terms], rows, tags, _LazyVecs(terms))
    acc = None
    for c, v, k in terms:
        t = ops.mult_pt(c, v(), key=k)
        if acc is None:
            acc = t
        else:
            ops.inplace_add(acc, t)
    return acc


class _LazyVecs:
    def __init__(self, terms):
        self.terms = terms

    def __array__(self, dtype=None, copy=None):
        return np.stack([v() for _c, v, _k in self.terms])


def _giant_sum(ops, groups, name, bank, jo):
    """sum_g rot(sum_t ct_t * vec_t, g): `groups` {giant: terms}, each giant's inner sum then its rotation added."""
    acc = None
    for g in sorted(groups):
        s = _sum_terms(ops, groups[g], name, bank, (jo, g))
        p = s if g == 0 else ops.rotate(s, g)
        if acc is None:
            acc = p
        else:
            ops.inplace_add(acc, p)
    return acc


class LinearMap:
    """A linear map between ciphertext lists as plaintext diagonals: `diags[(jo, ji)] = {offset: vector}` (offsets mod
    slots; y_jo[s] = sum_ji sum_k P_k[s] x_ji[s + k]). `apply` runs it as BSGS with the baby step `n1` (offsets split
    k = giant + baby, both centered), chosen to minimise n_in |babies| + n_out |giants| unless given."""

    def __init__(self, diags, n_in, n_out, slots, name=None, bias=None, n1=None, hoist_weight=0.6):
        self.slots, self.n_in, self.n_out, self.name = slots, n_in, n_out, name
        self.diags = {key: {k % slots: v for k, v in d.items()} for key, d in diags.items()}
        self.bias = bias or {}
        offs = {k for d in self.diags.values() for k in d}
        if n1 is None:
            best = None
            n = 1
            while n <= slots:
                bab, gia = self._split(n)
                cost = hoist_weight * sum(len(b) for b in bab.values()) + sum(len(g) for g in gia.values())
                if best is None or cost < best[0]:
                    best = (cost, n)
                n *= 2
            n1 = best[1]
        self.n1 = n1
        self.babies, self.giants = self._split(n1)
        self.n_offsets = len(offs)

    def _bg(self, k, n1):
        c = _centered(k, self.slots)
        b = ((c + n1 // 2) % n1) - n1 // 2
        return b, c - b

    def _split(self, n1):
        bab, gia = {}, {}
        for (jo, ji), d in self.diags.items():
            for k in d:
                b, g = self._bg(k, n1)
                bab.setdefault(ji, set()).add(b)
                gia.setdefault(jo, set()).add(g)
        return bab, gia

    @property
    def n_pts(self):
        return sum(len(d) for d in self.diags.values())

    def rotations(self):
        steps = {b for s in self.babies.values() for b in s} | {g for s in self.giants.values() for g in s}
        return sorted({s % self.slots for s in steps} - {0})

    def stats(self):
        return {"pts": self.n_pts, "n1": self.n1, "babies": sum(len(b - {0}) for b in self.babies.values()),
                "giants": sum(len(g - {0}) for g in self.giants.values()), "offsets": self.n_offsets}

    bank = None     # a StreamBank: the plaintexts streamed as coefficient rows (planned runs)

    def apply(self, ops, xs):
        assert len(xs) == self.n_in, (len(xs), self.n_in, self.name)
        babies = {}
        for ji, bs in self.babies.items():
            steps = sorted(bs)
            rots = ops.rotate_many(xs[ji], [s for s in steps if s])
            it = iter(rots)
            babies[ji] = {s: (xs[ji] if s == 0 else next(it)) for s in steps}
        ys = []
        for jo in range(self.n_out):
            groups = {}
            for ji in range(self.n_in):
                d = self.diags.get((jo, ji))
                if not d:
                    continue
                for k in sorted(d, key=lambda k: self._bg(k, self.n1)):
                    b, g = self._bg(k, self.n1)
                    key = None if self.name is None else f"{self.name}.{jo}.{ji}.{k}"
                    vec = (lambda v=d[k], g=g: np.roll(v() if callable(v) else v, g))
                    groups.setdefault(g, []).append((babies[ji][b], vec, key))
            acc = _giant_sum(ops, groups, self.name, self.bank, jo)
            if jo in self.bias:
                key = None if self.name is None else f"{self.name}.{jo}.bias"
                acc = ops.add_pt(acc, self.bias[jo], key=key)
            ys.append(acc)
        return ys


class _Diag:
    """One conv diagonal, built on demand: entries (output pixel-(0, 0) slot, weight, tap)."""
    __slots__ = ("n", "P", "W", "T", "vidx")

    def __init__(self, n, P, W, T, vidx):
        self.n, self.P, self.W, self.T, self.vidx = n, P, W, T, vidx

    def __call__(self):
        vec = np.zeros(self.n)
        for t in np.unique(self.T):
            sel = self.T == t
            v = self.vidx[t]
            vec[(self.P[sel][:, None] + v[None, :]).reshape(-1)] = np.repeat(self.W[sel], len(v))
        return vec


def conv_map(W, b, gi: MGeom, go: MGeom, stride=1, taps=None, name=None, n1=None):
    """The conv `W` (Co, Ci, T) over `taps` [(di, dj)] (default: the k x k kernel of W (Co, Ci, k, k), padding
    k // 2) from `gi` to `go` (go.g = gi.g stride) as a `LinearMap`; bias `b` (Co,) on the valid output pixels."""
    W = np.asarray(W, dtype=np.float64)
    if taps is None:
        k = W.shape[-1]
        p = k // 2
        taps = [(i - p, j - p) for i in range(k) for j in range(k)]
        W = W.reshape(W.shape[0], W.shape[1], -1)
    Co, Ci, T = W.shape
    assert T == len(taps) and Ci == gi.C and Co == go.C, (W.shape, len(taps), gi, go)
    assert go.g == gi.g * stride and go.grid == gi.grid and go.slots == gi.slots, (gi, go, stride)
    n, S, grid = gi.slots, gi.S, gi.grid
    # per tap: the (go.H, go.H) validity of the input pixel, in output-pixel coordinates
    ho = np.arange(go.H)
    valid = []
    for di, dj in taps:
        r, c = stride * ho + di, stride * ho + dj
        valid.append(((r >= 0) & (r < gi.H))[:, None] & ((c >= 0) & (c < gi.H))[None, :])
    pix_o = go.pixel_index()                         # (H, H) offsets at sub (0, 0)
    # output channel positions over every block of the ciphertext (replicas included)
    q = np.repeat(np.arange(go.Q), go.sub)
    so = np.tile(np.arange(go.sub), go.Q)
    lo = go.blocks()[q] * go.sub + so
    uo, vo = so // go.g, so % go.g
    ok_o = lo < go.cpc                               # sub-positions past cpc are empty
    li = np.arange(gi.cpc)
    bi, ui, vi = gi.chan_pos(li)
    vidx = [pix_o[vm] for vm in valid]              # per tap: the valid output pixels' offsets
    diags = {}
    bias = {}
    for jo in range(go.n_ct):
        co = jo * go.cpc + lo
        okc = ok_o & (co < Co)
        base = q * S + uo * grid + vo                # output slot of pixel (0, 0)
        for ji in range(gi.n_ct):
            ci = ji * gi.cpc + li
            oki = ci < Ci
            d = (bi[None, :] - q[:, None]) % gi.nb   # (n_pos_o, cpc_i)
            K, P, Wv, Tt = [], [], [], []
            for t, (di, dj) in enumerate(taps):
                if not valid[t].any():
                    continue
                w = np.where(okc[:, None] & oki[None, :],
                             W[np.minimum(co, Co - 1)[:, None], np.minimum(ci, Ci - 1)[None, :], t], 0.0)
                pos, inn = np.nonzero(w)
                if not len(pos):
                    continue
                A = gi.g * di + ui[inn] - uo[pos]
                B = gi.g * dj + vi[inn] - vo[pos]
                K.append((d[pos, inn] * S + A * grid + B) % n)
                P.append(base[pos])
                Wv.append(w[pos, inn])
                Tt.append(np.full(len(pos), t))
            if not K:
                continue
            K, P, Wv, Tt = (np.concatenate(a) for a in (K, P, Wv, Tt))
            order = np.lexsort((Tt, K))
            K, P, Wv, Tt = K[order], P[order], Wv[order], Tt[order]
            cut = np.flatnonzero(np.diff(K)) + 1
            starts = np.concatenate([[0], cut])
            ends = np.concatenate([cut, [len(K)]])
            diags[(jo, ji)] = {int(K[a]): _Diag(n, P[a:e], Wv[a:e], Tt[a:e], vidx) for a, e in zip(starts, ends)}
        if b is not None and np.any(b):
            bb = np.where(okc, np.asarray(b, dtype=np.float64)[np.minimum(co, Co - 1)], 0.0)
            vec = np.zeros(n)
            vec[(base[:, None] + pix_o.reshape(-1)[None, :]).reshape(-1)] = np.repeat(bb, go.H * go.H)
            bias[jo] = vec
    return LinearMap(diags, gi.n_ct, go.n_ct, n, name=name, bias=bias, n1=n1)


class CopyMap(LinearMap):
    """`LinearMap` followed by a sum over the ciphertext's copies: `sums` rotate-and-add steps (doubling)."""

    def __init__(self, diags, slots, sums, **kw):
        super().__init__(diags, 1, 1, slots, **kw)
        self.sums, self.out_bias, self.bias = list(sums), self.bias.get(0), {}

    def rotations(self):
        return sorted(set(super().rotations()) | {s % self.slots for s in self.sums})

    def stats(self):
        s = super().stats()
        s["giants"] += len(self.sums)
        return s

    def apply(self, ops, xs):
        y = super().apply(ops, xs)[0]
        for s in self.sums:
            y = ops.add(y, ops.rotate(y, s))
        return [y if self.out_bias is None else ops.add_pt(y, self.out_bias, key=f"{self.name}.0.bias")]


def _copy_conv(W, b, gi, go, stride, src, name):
    """The k x k conv `W` as a `CopyMap`: `src` [(output block q, input channel block, block offset)] says which copy
    reads which input block; the copies of `go` are added by whole periods, so the output is periodic again (no mask)."""
    Co, Ci, k, _ = W.shape
    n, S, grid, p = gi.slots, gi.S, gi.grid, k // 2
    ho, pix, taps, diags = np.arange(go.H), go.pixel_index(), [], {}
    for i in range(k):
        for l in range(k):
            r, c = stride * ho + i - p, stride * ho + l - p
            taps.append((i, l, pix[((r >= 0) & (r < gi.H))[:, None] & ((c >= 0) & (c < gi.H))[None, :]]))
    bo = go.blocks()
    for q, bi, d in src:
        for so in range(go.sub):
            for si in range(gi.sub):
                co, ci = bo[q] * go.sub + so, bi * gi.sub + si
                if co >= Co or ci >= Ci:
                    continue
                for i, l, px in taps:
                    A = gi.g * (i - p) + si // gi.g - so // go.g
                    B = gi.g * (l - p) + si % gi.g - so % go.g
                    key = (d * S + A * grid + B) % n
                    if key not in diags:
                        diags[key] = np.zeros(n)
                    diags[key][q * S + (so // go.g) * grid + so % go.g + px] += W[co, ci, i, l]
    vec = None
    if b is not None and np.any(b):
        vec = go.pack(np.broadcast_to(np.asarray(b, dtype=np.float64)[:, None, None], (go.C, go.H, go.H)))[0]
    sums = [go.nb * S * (1 << e) for e in range((go.Q // go.nb).bit_length() - 1)]
    return CopyMap({(0, 0): diags}, n, sums, name=name, bias=None if vec is None else {0: vec})


def copy_map(W, b, gi: SkewGeom, go: MGeom, name=None):
    """A stride-1 conv from `gi` (its copies shifted) to `go` (every copy the same): for each output channel block, every
    input channel block is read once, by the copy that has it nearest."""
    W = np.asarray(W, dtype=np.float64)
    assert isinstance(gi, SkewGeom) and (gi.C, gi.H, gi.g, gi.nb) == (go.C, go.H, go.g, go.nb) and W.shape[0] == go.C, (gi, go)
    nb, inb, src = go.nb, gi.blocks(), []
    for beta in range(nb):
        for bi in range(nb):
            d, j = min((d, j) for j in range(go.Q // nb) for d in range(nb) if inb[(j * nb + beta + d) % go.Q] == bi)
            src.append((j * nb + beta, bi, d))
    return _copy_conv(W, b, gi, go, 1, src, name)


def spread(nb, steps, Q):
    """The channel block each of the Q blocks holds (-1: empty) after one copy (blocks 0 .. nb - 1) went through
    x += rot(x, -t) for the block steps t in `steps`; the copies may not overlap."""
    t = np.full(Q, -1)
    t[:nb] = np.arange(nb)
    for s in steps:
        r = np.roll(t, s)
        assert not np.any((t >= 0) & (r >= 0)), (nb, steps, Q)
        t = np.maximum(t, r)
    return t


def table_map(W, b, gi: MGeom, xi, go: MGeom, stride=1, name=None):
    """A conv from the block table `xi` (`spread`) to `go`: an output block needs each input block once, from any of its
    copies' source blocks; the block offsets are chosen greedily, the one that serves most first."""
    W = np.asarray(W, dtype=np.float64)
    assert go.g == gi.g * stride and gi.Q == go.Q, (gi, go, stride)
    Q, step, src = gi.Q, go.nb, []
    need = [set(range(gi.nb)) for _ in range(step)]
    seen = lambda q0, d: {int(xi[(q0 + m * step + d) % Q]): m for m in range(Q // step)}
    while any(need):
        gain = [sum(len(seen(q0, d).keys() & need[q0]) for q0 in range(step)) for d in range(Q)]
        d = max(range(Q), key=lambda d: (gain[d], -min(d, Q - d)))
        assert gain[d], (name, "an input block no copy holds")
        for q0 in range(step):
            for bi, m in seen(q0, d).items():
                if bi in need[q0]:
                    need[q0].discard(bi)
                    src.append((q0 + m * step, bi, d))
    return _copy_conv(W, b, gi, go, stride, src, name)


class FoldedMap:
    """A one-ciphertext real map with the imaginary part as a second reader: x' = x + i rot(x, h), then
        y = Re sum_k (P_k - i P_{k+h}) rot_k(x'),
    the diagonals k and k + h in one product (`h` chosen to pair most of them); one rotation and one conjugation more
    (u + conj u = 2 Re u, the 1/2 in the plaintexts), no level. The copies of a CopyMap are added before the real part."""
    STEPS = [a * 1024 for a in (1, 2, 4, 8)] + [a * 32 for a in range(1, 9)] + list(range(1, 9))

    def __init__(self, m: LinearMap):
        assert m.n_in == m.n_out == 1, m.name
        d, n = m.diags[(0, 0)], m.slots
        self.slots, self.name, self.n_in, self.n_out = n, m.name, 1, 1
        self.sums = getattr(m, "sums", [])
        self.bias = m.out_bias if isinstance(m, CopyMap) else m.bias.get(0)
        best = None
        for h in self.STEPS:
            left, pairs = set(d), []
            for k in sorted(d, key=lambda k: _centered(k, n)):
                if k in left:
                    left.discard(k)
                    o = (k + h) % n
                    pairs.append((k, o if o in left else None))
                    left.discard(o)
            t = LinearMap({(0, 0): {k: None for k, _o in pairs}}, 1, 1, n)
            s = t.stats()
            cost = len(pairs) * 3.0 + 33.0 * (s["babies"] * 0.6 + s["giants"])      # a product 3, a key switch 33
            if best is None or cost < best[0]:
                best = (cost, h, pairs, t.n1)
        _c, self.h, pairs, n1 = best
        get = lambda k: 0.0 if k is None else np.asarray(d[k]() if callable(d[k]) else d[k])
        self.inner = LinearMap({(0, 0): {k: (lambda k=k, o=o: 0.5 * (get(k) - 1j * get(o))) for k, o in pairs}}, 1, 1, n,
                               name=m.name, n1=n1)

    @property
    def n_pts(self):
        return self.inner.n_pts

    def rotations(self):
        return sorted(set(self.inner.rotations()) | {self.h % self.slots} | {s % self.slots for s in self.sums})

    def stats(self):
        s = self.inner.stats()
        s["babies"] += 1
        s["giants"] += 1 + len(self.sums)       # the conjugation is a key switch too
        return s

    def core(self, ops, x):
        """The products, before the sum over the copies and the real part."""
        return self.inner.apply(ops, [ops.add(x, ops.mult_i(ops.rotate(x, self.h)))])[0]

    def finish(self, ops, u, others=()):
        """`core`'s u -> the result. `others`: maps with the same copy sums whose core is already added to u."""
        for s in self.sums:
            u = ops.add(u, ops.rotate(u, s))
        y = ops.add(u, ops.conjugate(u))
        for m in (self, *others):
            assert m.sums == self.sums, (self.name, m.name)
            if m.bias is not None:
                y = ops.add_pt(y, m.bias, key=f"{m.name}.0.bias")
        return y

    def apply(self, ops, xs):
        return [self.finish(ops, self.core(ops, xs[0]))]


def triples_map(rows, cols, vals, n, name=None, bias=None, n1=None):
    """A one-ciphertext map from (output slot, input slot, weight) triples."""
    rows, cols, vals = map(np.asarray, (rows, cols, vals))
    k = (cols - rows) % n
    dd = {}
    for key in np.unique(k):
        sel = k == key
        vec = np.zeros(n)
        np.add.at(vec, rows[sel], vals[sel])
        dd[int(key)] = vec
    return LinearMap({(0, 0): dd}, 1, 1, n, name=name, bias={0: bias} if bias is not None else None, n1=n1)


class ComplexMap:
    """A real `LinearMap` (n_in -> n_out real ciphertexts) on complex-packed ciphertexts: input z_j = x_2j + i x_2j+1,
    output w_j = y_2j + i y_2j+1 (a lone last ciphertext rides alone, imaginary part 0), every diagonal pair as
        w = sum_k A_k rot_k(z) + B_k rot_k(conj z),  A = (P_rr + P_ii + i (P_ir - P_ri)) / 2,
                                                       B = (P_rr - P_ii + i (P_ir + P_ri)) / 2
    (half the plaintexts and products of the real map, half its giant rotations; one conjugation per input). An input
    z that is real (a lone ciphertext) needs no conjugate: its term is (P_rr + i P_ir) rot_k(z). `scale` multiplies
    every output (model.py folds the 1/2 of the real / imaginary split into it)."""

    def __init__(self, m: LinearMap, scale=1.0, n1=None):
        self.m, self.slots, self.name = m, m.slots, m.name
        self.n_in, self.n_out = -(-m.n_in // 2), -(-m.n_out // 2)
        self.lone_in = m.n_in % 2 == 1          # the last complex input is real
        self.lone_out = m.n_out % 2 == 1
        self.scale = float(scale)
        self.n1 = m.n1 if n1 is None else n1
        self.keys = {}                          # (jo, ji) -> sorted offsets
        for (jo, ji), d in m.diags.items():
            self.keys.setdefault((jo // 2, ji // 2), set()).update(d)
        self.babies, self.giants = {}, {}
        for (jo, ji), ks in self.keys.items():
            for k in ks:
                b, g = m._bg(k, self.n1)
                self.babies.setdefault(ji, set()).add(b)
                self.giants.setdefault(jo, set()).add(g)

    def _real(self, ji):
        return self.lone_in and ji == self.n_in - 1

    def _vec(self, jo, ji, k):
        def get(a, b):
            d = self.m.diags.get((a, b), {}).get(k)
            if d is None:
                return 0.0
            return d() if callable(d) else d
        rr, ir = get(2 * jo, 2 * ji), get(2 * jo + 1, 2 * ji)
        if self._real(ji):
            return None, self.scale * (np.asarray(rr) + 1j * np.asarray(ir))
        ri, ii = get(2 * jo, 2 * ji + 1), get(2 * jo + 1, 2 * ji + 1)
        A = 0.5 * self.scale * ((np.asarray(rr) + ii) + 1j * (np.asarray(ir) - ri))
        B = 0.5 * self.scale * ((np.asarray(rr) - ii) + 1j * (np.asarray(ir) + ri))
        return B, A

    @property
    def n_pts(self):
        return sum(len(ks) * (1 if self._real(ji) else 2) for (jo, ji), ks in self.keys.items())

    def rotations(self):
        steps = {b for s in self.babies.values() for b in s} | {g for s in self.giants.values() for g in s}
        return sorted({s % self.slots for s in steps} - {0})

    def stats(self):
        return {"pts": self.n_pts, "n1": self.n1, "babies": sum(len(b - {0}) * (1 if self._real(ji) else 2)
                                                                for ji, b in self.babies.items()),
                "giants": sum(len(g - {0}) for g in self.giants.values()), "conj": self.n_in - self.lone_in}

    bank = None

    def apply(self, ops, zs):
        assert len(zs) == self.n_in, (len(zs), self.n_in, self.name)
        bab = {}
        for ji, bs in self.babies.items():
            steps = sorted(bs)
            srcs = [("z", zs[ji])] if self._real(ji) else [("z", zs[ji]), ("c", ops.conjugate(zs[ji]))]
            for tag, x in srcs:
                rots = ops.rotate_many(x, [s for s in steps if s])
                it = iter(rots)
                for s in steps:
                    bab[(ji, tag, s)] = x if s == 0 else next(it)
        ys = []
        for jo in range(self.n_out):
            groups = {}
            for ji in range(self.n_in):
                for k in sorted(self.keys.get((jo, ji), ()), key=lambda k: self.m._bg(k, self.n1)):
                    b, g = self.m._bg(k, self.n1)
                    B, A = self._vec(jo, ji, k)
                    for w, tag, v in ((1, "z", A), (0, "c", B)):
                        if v is None or not np.any(v):
                            continue
                        key = None if self.name is None else f"{self.name}.{jo}.{ji}.{k}.{tag}"
                        vec = (lambda jo=jo, ji=ji, k=k, w=w, g=g: np.roll(self._vec(jo, ji, k)[w], g))
                        groups.setdefault(g, []).append((bab[(ji, tag, b)], vec, key))
                    del A, B
            acc = _giant_sum(ops, groups, self.name, self.bank, jo)
            bias = [self.m.bias.get(2 * jo), self.m.bias.get(2 * jo + 1)]
            if any(x is not None for x in bias):
                vec = self.scale * ((bias[0] if bias[0] is not None else 0.0)
                                    + 1j * (bias[1] if bias[1] is not None else 0.0))
                key = None if self.name is None else f"{self.name}.{jo}.bias"
                acc = ops.add_pt(acc, vec, key=key)
            ys.append(acc)
        return ys


class RealOutMap:
    """A real `LinearMap` with one real output ciphertext (m.n_out == 1) on ComplexMap's input packing, its real part
    taken once at the end instead of the conjugate-input products. With complex inputs z_j = x_2j + i x_2j+1
        y = Re sum_j sum_k (P_k - i Q_k) rot_k(z_j)      (P, Q: the diagonals of x_2j, x_2j+1)
    (a lone real input's term is P_k rot_k(x)), and with one lone real input x (m.n_in == 1), folded once into
    x' = x + i rot(x, N/2), the diagonals k and k + N/2 in one product:
        y = Re sum_{k mod N/2} (P_k - i P_{k+N/2}) rot_k(x')
    Half the products of the real map's lone-output part in ComplexMap, no conjugated input (its baby rotations), the
    folded input's rotations over half the offsets; one conjugation for the real part (u + conj u = 2 Re u: the 1/2
    in the plaintexts), one rotation by N/2 for the fold. `apply` returns `scale` y (+ scale b), as ComplexMap's lone
    output w does."""

    def __init__(self, m: LinearMap, scale=1.0, n1=None, fold=True):
        assert m.n_out == 1, (m.name, m.n_out)
        self.m, self.slots, self.name, self.scale = m, m.slots, m.name, float(scale)
        self.n_in, self.n_out = -(-m.n_in // 2), 1
        self.fold = fold and m.n_in == 1
        n, h = m.slots, m.slots // 2
        half = 0.5 * self.scale
        diags = {}

        def get(ji, k):
            d = m.diags.get((0, ji), {}).get(k % n)
            if d is None:
                return 0.0
            return np.asarray(d() if callable(d) else d)
        if self.fold:
            cls = sorted({_centered(k % h, h) for k in m.diags.get((0, 0), {})})
            diags[(0, 0)] = {c % n: (lambda c=c: half * (get(0, c) - 1j * get(0, c + h))) for c in cls}
        else:
            for ji in range(self.n_in):
                ks = set(m.diags.get((0, 2 * ji), {})) | set(m.diags.get((0, 2 * ji + 1), {}))
                diags[(0, ji)] = {k: (lambda ji=ji, k=k: half * (get(2 * ji, k) - 1j * get(2 * ji + 1, k)))
                                  for k in ks}
        self.inner = LinearMap(diags, self.n_in, 1, n, name=m.name, n1=n1)
        self.n1, self.babies, self.giants = self.inner.n1, self.inner.babies, self.inner.giants

    @property
    def bank(self):
        return self.inner.bank

    @bank.setter
    def bank(self, b):
        self.inner.bank = b

    @property
    def n_pts(self):
        return self.inner.n_pts

    def rotations(self):
        r = set(self.inner.rotations())
        if self.fold:
            r.add(self.slots // 2)
        return sorted(r)

    def stats(self):
        s = self.inner.stats()
        s["conj"] = 1
        s["fold"] = int(self.fold)
        return s

    def apply(self, ops, zs):
        assert len(zs) == self.n_in, (len(zs), self.n_in, self.name)
        if self.fold:
            zs = [ops.add(zs[0], ops.mult_i(ops.rotate(zs[0], self.slots // 2)))]
        u = self.inner.apply(ops, zs)[0]
        y = ops.add(u, ops.conjugate(u))
        b = self.m.bias.get(0)
        if b is not None:
            key = None if self.name is None else f"{self.name}.0.bias"
            y = ops.add_pt(y, self.scale * np.asarray(b), key=key)
        return [y]


def split(ops, w):
    """A complex ciphertext w = (y1 + i y2) / 2 (ComplexMap with scale 1/2) as the reals [y1, y2]: w + conj w and
    -i (w - conj w), one conjugation."""
    c = ops.conjugate(w)
    return [ops.add(w, c), ops.mult_i(ops.sub(c, w))]


def join(ops, xs):
    """Real ciphertexts [x0, x1, ...] as complex ones x0 + i x1, ... (a lone last one alone)."""
    out = []
    for j in range(0, len(xs), 2):
        out.append(xs[j] if j + 1 == len(xs) else ops.add(xs[j], ops.mult_i(xs[j + 1])))
    return out
