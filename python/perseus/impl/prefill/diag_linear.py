"""Dense linears on the token layout by the diagonal method."""
from __future__ import annotations

import numpy as np

from .chunks import Chunks


class DiagLinear:
    """y = x W on dense token-layout ciphertexts, BSGS diagonal method (Halevi-Shoup) on B x B blocks, B = N / t:
        y_m = sum_g rot( sum_{n, j} P[n, m, g, j] * rot(x_n, j t), g b t ); `rows` (pinned) or `pts` (slots)."""

    def __init__(self, n_in, n_out, b, g, pts=None, rows=None, tags=None, bias=None, name=None):
        self.n_in, self.n_out, self.b, self.g = n_in, n_out, b, g
        self.pts, self.rows, self.tags, self.bias, self.name = pts, rows, tags, bias, name

    @staticmethod
    def split(B):
        b = 1 << ((B.bit_length() - 1 + 1) // 2)          # b ~ sqrt(B), a power of two, b >= g
        return b, B // b

    @classmethod
    def slot_vectors(cls, W, N, t, scale=1.0):
        """(n_in, n_out, g, b, N) plaintext slot vectors of W (n_in B, n_out B) in the order the call consumes."""
        W = np.asarray(W, dtype=np.float64) * scale
        B = N // t
        n_in, n_out = W.shape[0] // B, W.shape[1] // B
        b, g = cls.split(B)
        i = np.arange(B)
        out = np.empty((n_out, g, n_in, b, N))
        for m in range(n_out):
            for n in range(n_in):
                blk = W[n * B:(n + 1) * B, m * B:(m + 1) * B]
                for gg in range(g):
                    for j in range(b):
                        k = gg * b + j
                        v = np.repeat(blk[(i + k) % B, i], t)
                        out[m, gg, n, j] = np.roll(v, gg * b * t)
        return out

    @classmethod
    def encode(cls, W, N, t, scale=1.0, bias=None, name=None, pinned=None, core=None, cache=None):
        """From dense W (n_in B, n_out B): pinned coefficient rows (cached at `cache`) when `pinned`, else slots."""
        B = N // t
        n_in, n_out = W.shape[0] // B, W.shape[1] // B
        b, g = cls.split(B)
        bvec = None
        if bias is not None:
            bvec = [np.repeat(np.asarray(bias, dtype=np.float64)[m * B:(m + 1) * B] * scale, t) for m in range(n_out)]
        if pinned is None:
            return cls(n_in, n_out, b, g, pts=cls.slot_vectors(W, N, t, scale), bias=bvec, name=name)
        import os

        from ..layout import coeff_rows
        n_rows = n_out * g * n_in * b
        if cache is not None and os.path.exists(cache + ".coeff.npy") and os.path.exists(cache + ".tags.npy"):
            src = np.load(cache + ".coeff.npy", mmap_mode="r")
            tags = np.load(cache + ".tags.npy")
        else:
            pts = cls.slot_vectors(W, N, t, scale).reshape(n_rows, N)
            src = coeff_rows(pts)
            tags = core.pt_tag_fields(np.ascontiguousarray(pts))
            if cache is not None:
                for path, arr in ((cache + ".coeff.npy", src), (cache + ".tags.npy", tags)):
                    tmp = path + f".{os.getpid()}.tmp.npy"
                    np.save(tmp, arr)
                    os.replace(tmp, path)
        rows = pinned(n_rows, 2 * N)
        rows[:] = src
        lin = cls(n_in, n_out, b, g, rows=rows, tags=np.ascontiguousarray(tags), bias=bvec, name=name)
        lin.src = (np.asarray(W, dtype=np.float64), N, t, scale)
        return lin

    def _sum(self, ops, xs, m, gg):
        """sum_{n, j} P[n, m, gg, j] * xs[n][j]."""
        cts = [x for xn in xs for x in xn]
        k = self.n_in * self.b
        r0 = (m * self.g + gg) * k
        if self.rows is not None and hasattr(ops, "mult_coeff_sum"):
            return ops.mult_coeff_sum(cts, self.rows[r0:r0 + k], self.tags[r0:r0 + k], _LazyRows(self, m, gg))
        vecs = self.pts[m, gg].reshape(k, -1)
        return ops.mult_pt_sum(cts, vecs)


class _LazyRows:
    """Slot vectors of one (m, g) group, built only when mult_coeff_sum falls back to mult_pt_sum."""

    def __init__(self, lin, m, gg):
        self.lin, self.m, self.gg = lin, m, gg

    def __array__(self, dtype=None, copy=None):
        lin = self.lin
        W, N, t, scale = lin.src
        B = N // t
        i = np.arange(B)
        out = np.empty((lin.n_in * lin.b, N))
        for n in range(lin.n_in):
            blk = W[n * B:(n + 1) * B, self.m * B:(self.m + 1) * B] * scale
            for j in range(lin.b):
                k = self.gg * lin.b + j
                out[n * lin.b + j] = np.roll(np.repeat(blk[(i + k) % B, i], t), self.gg * lin.b * t)
        return out if dtype is None else out.astype(dtype)


def diag_apply(rt, Xs, lins, scale_bias=None):
    """DiagLinears `lins` (same n_in) on input blocks Xs of one ciphertext group; per linear, its n_out blocks."""
    ops, d = rt.ops, rt.dims
    b = lins[0].b
    for x in Xs:
        ops.bootstrap_hint(x, ops.headroom(2), True)       # the products (one unit deeper) stay under the limit
    xs = [[x] + ops.rotate_many(x, [j * d.t for j in range(1, b)]) for x in Xs]
    for xn in xs:
        for x in xn:
            ops.realize(x)
    out = []
    for lin in lins:
        blocks = []
        for m in range(lin.n_out):
            acc = None
            for gg in range(lin.g):
                tmp = lin._sum(ops, xs, m, gg)
                if gg:
                    tmp = ops.rotate(tmp, gg * lin.b * d.t)
                if acc is None:
                    acc = tmp
                else:
                    ops.inplace_add(acc, tmp)
            blocks.append(acc)
        out.append(blocks)
    return out


def diag_bias(rt, y, lin, m, ch: Chunks, c: int):
    """Output block m of ciphertext c plus (b + i b) on the filled lanes."""
    if lin.bias is None:
        return y
    d = rt.dims
    na = len(ch.lanes(2 * c))
    nb = len(ch.lanes(2 * c + 1)) if ch.has(2 * c + 1) else 0
    lane = np.arange(d.N) % d.t
    fac = (lane < na).astype(np.float64) + 1j * (lane < nb)
    return rt.add_mask(y, ("pf.dbias", lin.name or id(lin), m, na, nb), lambda: lin.bias[m] * fac)


def diag_rot_steps(dims) -> set[int]:
    b, g = DiagLinear.split(dims.N // dims.t)
    steps = {j * dims.t for j in range(1, b)} | {k * b * dims.t for k in range(1, g)}
    return {s % dims.N for s in steps if s % dims.N}
