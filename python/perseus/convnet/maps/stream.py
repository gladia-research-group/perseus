"""The plaintexts of streamed maps as coefficient rows, expanded on the device per use."""
from __future__ import annotations

import numpy as np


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


class _LazyVecs:
    def __init__(self, terms):
        self.terms = terms

    def __array__(self, dtype=None, copy=None):
        return np.stack([v() for _c, v, _k in self.terms])
