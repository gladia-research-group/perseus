"""The prompt's layout: chunks of t tokens, two real chunks per complex ciphertext; its encoding and decryption."""
from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class Chunks:
    """A prompt of T tokens in chunks of t lanes; ciphertext c carries chunks 2c (real) and 2c+1 (imaginary)."""
    T: int
    t: int
    base: int = 0            # absolute position of token 0
    bidir: bool = False      # every query sees every key (encoders), not only the earlier ones
    keys: int = 0            # bidir: the first `keys` tokens are attended (0: all T; the rest is padding)

    @property
    def n_keys(self):
        return self.keys or self.T

    @property
    def key_tag(self):
        """The geometry part of a mask key: (T, base), plus (keys,) on a bidirectional prompt."""
        return (self.T, self.base) + ((("bidir", self.n_keys),) if self.bidir else ())

    @property
    def n_chunks(self):
        return (self.T + self.t - 1) // self.t

    @property
    def n_ct(self):
        return (self.n_chunks + 1) // 2

    def idx(self, k):
        """Prompt indices of chunk k's filled lanes."""
        return list(range(k * self.t, min(self.T, (k + 1) * self.t)))

    def lanes(self, k):
        """Absolute positions of chunk k's filled lanes."""
        return [self.base + i for i in self.idx(k)]

    def has(self, k):
        return k < self.n_chunks

    @property
    def n_pairs(self):
        """Token pairs (lane l of ciphertext c = pair c t + l)."""
        return sum(len(self.lanes(2 * c)) for c in range(self.n_ct))


def split(ops, X):
    """(2 Re X, 2 Im X): one conjugate, no level."""
    cj = ops.conjugate(X)
    return ops.add(X, cj), ops.mult_i(ops.sub(cj, X))


def join(ops, A, B):
    """A + i B (the monomial: no level); B None leaves A."""
    return A if B is None else ops.add(A, ops.mult_i(B))


def name_inputs(inf, Xs):
    """Name inputs after the first pf_in<c>: anon_<n> numbering differs between a capture and its planned run."""
    if hasattr(inf, "name_ct"):
        for c, X in enumerate(Xs[1:], 1):
            inf.name_ct(X, f"pf_in{c}")


def prompt_slots(rows, ch: Chunks, d):
    """encode_prompt's slot vectors (chunk pair c: real half 2c, imaginary half 2c + 1, stride t)."""
    rows = np.asarray(rows, dtype=np.float64)
    out = []
    idx = np.arange(rows.shape[1]) * d.t
    for c in range(ch.n_ct):
        v = np.zeros(d.N, dtype=np.complex128)
        for half in (0, 1):
            if ch.has(2 * c + half):
                for lane, p in enumerate(ch.idx(2 * c + half)):
                    v[idx + lane] += (1j if half else 1.0) * rows[p]
        out.append(v)
    return out


def encode_prompt(rt, rows, ch: Chunks):
    """The prompt rows as ch.n_ct complex ciphertexts at the bootstrap output level (encrypted zero + slot vector)."""
    ops, d = rt.ops, rt.dims
    out = []
    for v in prompt_slots(rows, ch, d):
        zero = ops.core.encode_token_input(ops.inf, np.zeros(d.dim))
        out.append(ops.add_pt(zero, v))
    return out


def decrypt_prompt(rt, Xs, ch: Chunks, d_real: int):
    """(T, d_real) rows of a hid-layout complex stream (stride t)."""
    ops, d = rt.ops, rt.dims
    rows = np.zeros((ch.T, d_real))
    idx = np.arange(d_real) * d.t
    for c, X in enumerate(Xs):
        v = ops.decrypt_slots_complex(X)
        for half, part in ((0, v.real), (1, v.imag)):
            for lane, p in enumerate(ch.idx(2 * c + half)):
                rows[p] = part[idx + lane]
    return rows
