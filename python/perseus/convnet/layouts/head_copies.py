"""A pooled head whose fc runs on the output's free copies: 24 products and 35 rotations where the plain one (paired.py) takes
576 and 122, the same two levels. For one full ciphertext of 512 channels of 7 x 7 pixels at gap 8 on a 64 x 64 grid."""
from __future__ import annotations

import numpy as np

COPIES, BABIES = 32, 16
LEVEL = 48              # the convs' level: the last refresh raises short like the others


def _sum(ops, x, terms, name):
    """sum_k rot(x, k) * vector_k: `terms` [(k, vector)]."""
    rot = iter(ops.rotate_many(x, [k for k, _v in terms if k]))
    acc = None
    for k, v in terms:
        t = ops.mult_pt(x if k == 0 else next(rot), v, key=f"{name}.{k}")
        if acc is None:
            acc = t
        else:
            ops.inplace_add(acc, t)
    return acc


class HeadCopies:
    def __init__(self, W, b, g):
        """W x + b of the pixel sums x of the map `g` (the layout's `sums` leave them at every channel's pixel (0, 0)).
        Only slots 0 .. O-1 of the result are read, so the output has COPIES free copies:
        * the sums compacted by 8 masked rotations (row u of every block to slots 8 u + v), three rotate-and-adds by
          4096 + 64 and three by 512, 1024, 2048: every slot holds a channel, `chan`[slot], each run of 512 all of them,
          the runs of each block shifted by 64 against the one before;
        * z' = z + i rot(z, 256), and output copy r at slots r p + o: a copy reads other channels with the same baby
          rotations, so BABIES products cover all of them; rotate-and-adds by p 2^j bring the copies onto copy 0, one
          conjugation takes the real part. The other slots end up with partial sums of the logits."""
        n, C, O = g.slots, g.C, len(b)
        if (n, C, g.nb, g.sub, g.S, g.grid, g.n_ct, g.H) != (1 << 15, 512, 8, 64, 4096, 64, 1, 7):
            raise ValueError(f"the head on copies reads 512 channels of 7 x 7 at gap 8 on 2^15 slots, not {g}")
        self.slots, block, row = n, np.arange(8)[:, None] * 4096, np.arange(8)[None, :]
        self.masks = []
        for u in range(8):
            v = np.zeros(n)
            v[(block + 8 * u + row).reshape(-1)] = 1.0
            self.masks.append((56 * u, v))
        self.repeat = [4160, 2 * 4160, 4 * 4160, -512, -1024, -2048]
        chan = np.full(n, -1)
        for q in range(8):
            for j in range(8):
                for k in range(8):
                    chan[(q * 4096 - 64 * j + 512 * k + np.arange(64)) % n] = ((q + j) % 8) * 64 + np.arange(64)
        assert (chan >= 0).all()
        p, babies, c = self._spacing(chan, O)
        vecs = np.zeros((BABIES, n), dtype=np.complex128)
        for o in range(O):                                      # each channel once, at its first (part, baby, copy)
            ch, at = np.unique(c[..., o], return_index=True)
            h, k, r = np.unravel_index(at, c.shape[:3])
            np.add.at(vecs, (k, r * p + o), 0.5 * W[o, ch] * np.where(h == 0, 1.0, -1j))
        self.fc = [(int(k), v) for k, v in zip(babies, vecs)]
        self.gather = [p << j for j in range(COPIES.bit_length() - 1)]
        self.bias = np.zeros(n)
        self.bias[:O] = b

    @staticmethod
    def _spacing(chan, O):
        """(p, the baby steps, the channel at (part, baby, copy, output)): the first spacing p of the copies whose shifts
        cover every channel."""
        n, C, o = len(chan), chan.max() + 1, np.arange(O)
        covers = lambda c, outputs: all(len(np.unique(c[..., k])) == C for k in outputs)
        for p in range(O, n // COPIES + 1):
            base = np.arange(COPIES)[:, None] * p + o
            if base.max() >= n:
                continue
            for e in (1, 2, 4, 8, 16):
                d = np.arange(BABIES) * e
                c = np.stack([chan[(base[None] + d[:, None, None] + h) % n] for h in (0, 256)])
                if covers(c, range(0, O, 37)) and covers(c, o):         # a few outputs first: most fail there
                    return p, d, c
        raise ValueError("no spacing of the copies covers the channels")

    @property
    def babies(self):
        """The step lists rotated together, as a map's (linear.LinearMap)."""
        return {name: [k for k, _v in t] for name, t in (("compact", self.masks), ("fc", self.fc))}

    def rotations(self):
        steps = [k for b in self.babies.values() for k in b] + self.repeat + self.gather + [256]
        return sorted({s % self.slots for s in steps} - {0})

    def apply(self, ops, x):
        z = _sum(ops, x, self.masks, "head.compact")
        for s in self.repeat:
            z = ops.add(z, ops.rotate(z, s))
        z = ops.add(z, ops.mult_i(ops.rotate(z, 256)))
        y = _sum(ops, z, self.fc, "head.fc")
        for s in self.gather:
            y = ops.add(y, ops.rotate(y, s))
        y = ops.add(y, ops.conjugate(y))
        return [ops.add_pt(y, self.bias, key="head.fc.0.bias")]
