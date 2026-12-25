"""ResNet-18 / ImageNet (224 x 224) on the multiplexed conv (impl/mconv.py): every map in 64 x 64 blocks, 56 x 56 at
gap 1 (layer1) down to 7 x 7 at gap 8 (layer4), every ciphertext full, no repack.

The client sends the image space-to-depth by 4 (48 channels of 56 x 56); the 7 x 7 / stride-2 stem is then a 3 x 3
conv on that grid whose 256 outputs are the stem's 64 channels at the four stride-2 phases of its 112 x 112 map (phase
(a, b) holds pixel (2 h + a, 2 w + b)). The 3 x 3 / stride-2 max pool reads the phases: rows {P1(h - 1), P0(h), P1(h)},
columns alike, six pairwise maxes max(a, b) = b + ReLU(a - b), the shifted operands one-pixel rotations (the grid's
spare rows / columns are the zero padding: the ReLU follows the pool, so max(window, 0) is unchanged). Then the eight
BasicBlocks and the pooled 1000-way head.

The activation is the hook `act(ops, cts, site, gain, geom=)` of examples/resnet (the composite-sign ReLU on [-1, 1]).
With `scales` ({site: B}) every ReLU input arrives divided by its B (the producing conv carries the 1 / B) and every
activation is carried at a known scale (examples/resnet/model.py). The stem conv carries 1 / (2 B_stem): the pool's
operands are on [-1/2, 1/2], their differences on [-1, 1], the pool's last ReLU reads 2 m on [-1, 1]."""
from __future__ import annotations

import contextlib

import os

import numpy as np

from perseus.settings import switch

from perseus.impl.mconv import ComplexMap, MGeom, RealOutMap, StreamBank, conv_map, join, split, triples_map

from . import weights as R

GRID = 64


def _step(ops, label):
    inf = getattr(ops, "inf", None)
    return inf.step(label) if hasattr(inf, "step") else contextlib.nullcontext()


def relu_exact(ops, xs, site, gain=1.0, geom=None):
    return [gain * np.maximum(x.real, 0.0) for x in xs]


def relu_act(section):
    """examples/resnet's relu_act, with the max-pool comparisons (sites mp.*) on their own composite when the section
    has one ("mp": {"stages": ...}: a max-pool ReLU has no conv after it, so it may take the whole refresh window).
    `act.mp_stages`: those stages (None: the ReLUs')."""
    from perseus.examples.resnet.run import relu_act as base
    from perseus.impl.relu import relu_config, relu_folded, relu_unit, unit_stages
    act0, stages, B = base(section)
    mp = section.get("mp")
    if not mp:
        act0.mp_stages = None
        return act0, stages, B
    mp_stages, _ = relu_config({"stages": mp["stages"], "sites": {}})
    coefs = unit_stages(mp_stages)
    unit = relu_folded if section.get("eval") == "folded" else relu_unit

    def act(ops, xs, site, gain=1.0, geom=None):
        if site.startswith("mp."):
            return [unit(ops, x, coefs, gain) for x in xs]
        return act0(ops, xs, site, gain, geom)
    act.mp_stages = mp_stages
    return act, stages, B


def lp_act(spec):
    """The low-depth activations of the configs.json "lp" section (lowdepth.py): each ReLU site its own Chebyshev series
    (impl/relu.relu_direct), the pool's comparisons one composite sign (relu_folded on the pool's scale)."""
    from perseus.impl.relu import relu_direct, relu_folded, unit_stages
    coefs = {k: [float(c) for c in v["cheb"]] for k, v in spec["sites"].items()}
    t3 = {k for k, v in spec["sites"].items() if v.get("eval") == "t3"}     # relu.cheb_series_t3
    mp_st = [(np.asarray(st["cheb"], dtype=np.float64), float(st["h"])) for st in spec.get("mp", {}).get("stages", [])]
    mpc = unit_stages(mp_st)
    # a comparison on its own composite (lp "mp" "sites": calibrate --mp-site)
    mps = {k: unit_stages([(np.asarray(st["cheb"], dtype=np.float64), float(st["h"])) for st in v["stages"]])
           for k, v in spec.get("mp", {}).get("sites", {}).items()}

    def act(ops, xs, site, gain=1.0, geom=None):
        if site.startswith("mp."):
            return [relu_folded(ops, x, mps.get(site, mpc), gain) for x in xs]
        return [relu_direct(ops, x, coefs[site], gain, t3=site in t3) for x in xs]
    act.mp_stages = mp_st
    return act


def _bcast(v, shape):
    """A per-channel scale as an array broadcasting against `shape` (a scalar stays one)."""
    return np.reshape(np.asarray(v, dtype=np.float64), shape) if np.ndim(v) else float(v)


def _scalar(v, what):
    v = np.asarray(v, dtype=np.float64)
    assert np.allclose(v, v.flat[0], rtol=1e-9, atol=0.0), (what, v.min(), v.max())
    return float(v.flat[0])


def stem_s2d(W):
    """The 7 x 7 / stride-2 / pad-3 stem (64, 3, 7, 7) as a 3 x 3 conv from the space-to-depth-4 input (48 channels,
    c 16 + 4 r + s) to the four stride-2 phases of its output (256 channels, (2 a + b) 64 + co)."""
    Co = W.shape[0]
    Wn = np.zeros((4 * Co, 48, 3, 3))
    for a in (0, 1):
        for b in (0, 1):
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    for r in range(4):
                        for s in range(4):
                            i, j = 4 * di + r + 3 - 2 * a, 4 * dj + s + 3 - 2 * b
                            if 0 <= i < 7 and 0 <= j < 7:
                                Wn[(2 * a + b) * Co:(2 * a + b + 1) * Co, np.arange(3) * 16 + 4 * r + s, di + 1, dj + 1] \
                                    = W[:, :, i, j]
    return Wn


def _dead_last(stem, blks, B, dead):
    """The stem's channels reordered live first, `dead` last (the stem's output and layer1's residual stream: the
    stem's rows, layer1's c1 / sc inputs, c2 outputs and a2 scales, layer2.0's c1 / sc inputs)."""
    C = len(stem[1])
    if not len(dead):
        return stem, blks, B
    P = np.array([c for c in range(C) if c not in set(dead)] + sorted(dead))
    io = lambda Wb: (np.asarray(Wb[0])[:, P], Wb[1])                    # input channels
    oo = lambda Wb: (np.asarray(Wb[0])[P], np.asarray(Wb[1])[P])        # output channels
    stem = oo(stem)
    out, sites = [], {"stem"}
    for name, stride, c1, c2, sh in blks:
        if name.startswith("layer1."):
            out.append((name, stride, io(c1), oo(c2), sh))
            sites.add(name + ".a2")
        elif name == "layer2.0":
            out.append((name, stride, io(c1), c2, io(sh)))
        else:
            out.append((name, stride, c1, c2, sh))

    def Bp(site):
        v = B(site)
        return np.asarray(v)[P] if site in sites and np.ndim(v) else v
    return stem, out, Bp


def s2d4(img):
    """(3, 224, 224) -> (48, 56, 56): channel c 16 + 4 r + s holds pixel (4 h + r, 4 w + s)."""
    x = np.asarray(img, dtype=np.float64).reshape(3, 56, 4, 56, 4)
    return x.transpose(0, 2, 4, 1, 3).reshape(48, 56, 56)


class ResNet18:
    def __init__(self, sd, act=relu_exact, slots=1 << 15, scales=None, one_stage=True, n1=None, cplx=True,
                 stream=(), conv_step=False, lp=None, fold=False, dead=(), pool_late=False, head_copies=False):
        """`cplx`: the ciphertexts between the ReLUs complex-packed (two real ciphertexts per complex one,
        mconv.ComplexMap: half the plaintexts and products); a conv's output is split into its reals for the ReLU (one
        conjugation; the split doubles, so every conv carries 1 / (2 B)) and the ReLU outputs joined back (free).
        `stream`: name prefixes of the convs whose plaintexts stream as coefficient rows (mconv.StreamBank: a quarter
        of a resident plaintext's bytes at the convs' 4-6 limbs, expanded on the device per use); "all" for every
        conv. `scales` {site: B} (a float or per channel); `lp` the configs.json "lp" section (lowdepth.py): the pool on B_stem itself (the stem ReLU reads its output
        undoubled), the comparisons' per-channel constants, the head's spare-slot constant. `dead`: stem channels whose
        ReLU output is 0 on every input (weights.dead_stem), left out of the stem conv, the pool and the stem ReLU (the
        live channels first, whole real ciphertexts: layer1 reads the dead ones as the zero imaginary part); exact.
        `pool_late` (lp pool "own"): the pool stays on its own scale and the stem ReLU multiplies by B_mp / B_stem after
        its refresh (else the last comparison's other operand takes that product, one level past the refresh entry).
        `head_copies`: the head's fc on the output's free copies (`_head_copies`)."""
        stem, blks, (fw, fb) = R.blocks(sd)
        self.act, self.one_stage, self.slots, self.cplx = act, one_stage, slots, cplx
        self.conv_step = conv_step
        B = (lambda site: 1.0) if scales is None else (
            lambda site: np.asarray(scales[site], dtype=np.float64) if np.ndim(scales[site]) else float(scales[site]))
        if len(dead):
            stem, blks, B = _dead_last(stem, blks, B, dead)
        dbl = 2.0 if cplx else 1.0
        self.stem_double = lp is None           # the pool on 2 B_stem, the stem ReLU reading 2 m
        # lp: a ReLU's output join in the ReLU's step (FORBID_STEPS=relu keeps refreshes off the next conv's input: the
        # convs stay at the bottom of the chain)
        self.join_relu = lp is not None
        # lp "hold": the blocks (name prefixes) whose first conv and its split run in the step "hold" (FORBID_STEPS
        # hold: no refresh between the block's input and a1, so one per block, on the residual sum before a2)
        self.hold = tuple(lp.get("hold", ())) if lp is not None else ()

        def sc(Wb, s_in, s_out):
            return (Wb[0] * _bcast(s_in, (1, -1, 1, 1)) / _bcast(s_out, (-1, 1, 1, 1)),
                    Wb[1] / _bcast(s_out, (-1,)))

        def cm(Wb, gi, go, stride, name):
            m = conv_map(Wb[0], Wb[1], gi, go, stride, name=name, n1=n1)
            if cplx and fold and m.n_out == 1:      # one real output: its real part once, no conjugated products
                return RealOutMap(m)
            return ComplexMap(m) if cplx else m

        prod = ["stem"] + [name + ".a2" for name, *_r in blks]
        carried = {p: B(p) for p in prod}
        for p, (name, _st, _c1, _c2, short) in zip(prod, blks):
            if short is None:
                carried[p] = dbl * B(name + ".a2")
        self.gain = {p: _scalar(B(p) / carried[p], p) for p in prod}
        self.g_in = MGeom(48, 56, 1, GRID, slots)
        self.g_ph = MGeom(64, 56, 1, GRID, slots)       # one phase
        self.mp_shift = {}
        # lp arrays over the stem's channels in the model's order (the dead ones last)
        Pd = np.array([c for c in range(64) if c not in set(dead)] + sorted(dead)) if len(dead) else np.arange(64)
        pst = lambda v: np.asarray(v, dtype=np.float64)[Pd] if np.ndim(v) else v
        # lp pool "own" (lowdepth.scales): the pool on its own scale B_mp, the stem ReLU on B_stem; the last comparison
        # scales its output by k = B_mp / B_stem (a scalar: the profiles are tied), folded into its ReLU branch's gain
        # and its other operand (one scalar product off the branch's levels)
        own = lp is not None and lp.get("pool") == "own"
        self.k_pool = 1.0
        live = len(stem[1]) - len(dead)
        assert live % self.g_ph.cpc == 0, (live, self.g_ph.cpc)
        self.n_ph = live // self.g_ph.cpc
        g_ph = MGeom(4 * live, 56, 1, GRID, slots)
        pool_B = (2.0 if self.stem_double else 1.0) * B("stem")      # the pool's operands: y / pool_B
        if own:
            pool_B = pst(lp["mp"]["B"])
            self.k_pool = _scalar(pool_B / B("stem"), "lp pool own: B_mp / B_stem")
        self.k_late, self.k_pool = (self.k_pool, 1.0) if pool_late else (1.0, self.k_pool)
        Ws, bs = sc((np.asarray(stem[0])[:live], np.asarray(stem[1])[:live]), 1.0,
                    dbl * (np.asarray(pool_B)[:live] if np.ndim(pool_B) else pool_B))
        self.stem = conv_map(stem_s2d(Ws), np.tile(bs, 4), self.g_in, g_ph, 1, name="stem", n1=n1)
        if cplx:
            self.stem = ComplexMap(self.stem)
        if lp is not None:
            assert np.allclose(pst(lp["mp"]["B"]), pool_B, rtol=1e-12), "lp: the pool reads B_stem"
            for k, v in lp["mp"].get("shift", {}).items():
                sh = pst(v) / pool_B * (self.k_pool if k == "mp.5" else 1.0)
                self.mp_shift[k] = self.g_ph.pack(np.broadcast_to(sh[:, None, None], (self.g_ph.C, 56, 56)))
        # lp: a ReLU site's per-channel constant on its output's valid pixels, at the scale the output is carried at
        self.relu_shift = {}
        rsh = {} if lp is None else {k: np.asarray(v["shift"], dtype=np.float64) for k, v in lp["sites"].items()
                                     if "shift" in v}
        if "stem" in rsh:
            sh = pst(rsh["stem"]) / np.broadcast_to(carried["stem"], (64,))
            self.relu_shift["stem"] = self.g_ph.pack(np.broadcast_to(sh[:, None, None], (64, 56, 56)))
        s, g = carried["stem"], self.g_ph
        self.blocks = []
        for name, stride, c1, c2, short in blks:
            b1, b2 = B(name + ".a1"), B(name + ".a2")
            g1 = MGeom(c1[0].shape[0], -(-g.H // stride), g.g * stride, GRID, slots)
            m1 = cm(sc(c1, s, dbl * b1), g, g1, stride, name + ".c1")
            m2 = cm(sc(c2, b1, dbl * b2), g1, g1, 1, name + ".c2")
            msh = None if short is None else cm(sc(short, s, dbl * b2), g, g1, stride, name + ".sc")
            assert msh is not None or np.allclose(s, dbl * b2, rtol=1e-12), (name, s, b2)
            self.blocks.append((name, m1, m2, msh, g1))
            for site, sv in ((name + ".a1", b1), (name + ".a2", carried[name + ".a2"])):
                if site in rsh:
                    v = rsh[site][Pd] if name.startswith("layer1.") and site.endswith(".a2") else rsh[site]
                    sh = v / np.broadcast_to(sv, v.shape)
                    self.relu_shift[site] = g1.pack(np.broadcast_to(sh[:, None, None], (g1.C, g1.H, g1.H)))
            s, g = carried[name + ".a2"], g1
        self.g_out = g
        if lp is not None:              # the head's sums read the spare slots: their constant (lowdepth.spare_tail)
            from .lowdepth import spare_tail
            n_sp = (1 << max(g.H - 1, 0).bit_length()) ** 2 - g.H ** 2
            fb = fb - fw @ (n_sp * spare_tail(lp, blks, dead) / g.H ** 2)
        self.head_copies = head_copies
        (self._head_copies if head_copies else self._head)(fw, fb, s, g)
        self._attach_stream(stream)

    def _attach_stream(self, stream):
        self.bank = None
        if not stream:
            return
        self.bank = StreamBank()
        self.bank.load_tags(switch("R18_TAG_CACHE"))
        for m in self.maps():
            if m.name and m.name.split(".")[0] != "head" and (stream == "all" or any(
                    m.name.startswith(p) for p in stream)):
                m.bank = self.bank

    # ── the head: mean pool + fc ──
    def _head(self, fw, fb, s, g):
        """Pixel sums by rotations (the pixels of channel (q, u, v) at slots q S + (g h + u) GRID + g w + v, h, w <
        next pow2(H), the spare ones 0), the sums compacted to slots 0..C-1 (`compact`), replicated with period C, and
        the fc as the C diagonals of y[o] = sum_d W[o, (o + d) mod C] z[o + d] (`fc`); logit o at slot o."""
        n, C = self.slots, g.C
        assert g.n_ct == 1 and g.nb * g.sub == g.cpc == C, g
        self.pool_steps = []
        k = 1
        while k < g.H:
            self.pool_steps += [g.g * k, g.g * k * GRID]
            k *= 2
        c = np.arange(C)
        b, u, v = g.chan_pos(c)
        self.compact = triples_map(c, b * g.S + u * GRID + v, np.ones(C), n, name="head.compact")
        self.rep_steps = []
        k = C
        while k < n:
            self.rep_steps.append(-k)
            k *= 2
        O = fw.shape[0]
        assert O <= n // 2, O
        o = np.repeat(np.arange(O), C)
        cc = np.tile(c, O)
        cols = o + (cc - o) % C
        W = fw * (s / g.H ** 2)
        bias = np.zeros(n)
        bias[:O] = fb
        self.fc = triples_map(o, cols, W[o, cc], n, name="head.fc", bias=bias)
        self.n_cls = O

    def _head_copies(self, fw, fb, s, g, R=32, B=16):
        """The head in 24 products and 35 rotations (`_head`: 576 and 122), the same two levels. Only slots 0..O-1 of
        the result are read, so the output has R free copies:
        * `compact` as 8 masked rotations (row u of every block to slots 8 u + v), three rotate-and-adds by 4096 + 64 and
          three by 512, 1024, 2048: every slot holds a channel, `kap`[slot], each run of 512 all of them, the runs of
          each block shifted by 64 against the one before;
        * z' = z + i rot(z, 256), and output copy r at slots r p + o: a copy reads other channels with the same B baby
          rotations, so the B products cover all of them; log2(R) rotate-and-adds by p 2^j bring the copies onto copy 0,
          one conjugation takes the real part. The other slots end up with partial sums of the logits."""
        n, C, O = self.slots, g.C, fw.shape[0]
        assert (n, C, g.nb, g.sub, g.S, GRID, g.n_ct) == (1 << 15, 512, 8, 64, 4096, 64, 1), g
        assert g.H == 7
        self.pool_steps = [g.g * k * m for k in (1, 2, 4) for m in (1, GRID)]
        blk, r8 = np.arange(8)[:, None] * 4096, np.arange(8)[None, :]
        self.hc_masks = []
        for u in range(8):
            v = np.zeros(n)
            v[(blk + 8 * u + r8).reshape(-1)] = 1.0
            self.hc_masks.append((56 * u, v))
        self.rep_steps = [4160, 2 * 4160, 4 * 4160, -512, -1024, -2048]
        kap = np.full(n, -1)
        for b in range(8):
            for j in range(8):
                for q in range(8):
                    kap[(b * 4096 - 64 * j + 512 * q + np.arange(64)) % n] = ((b + j) % 8) * 64 + np.arange(64)
        assert (kap >= 0).all()
        o = np.arange(O)
        for p in range(O, n // R + 1):                          # the copies' spacing whose shifts cover every channel
            base = np.arange(R)[:, None] * p + o
            if base.max() >= n:
                continue
            for e in (1, 2, 4, 8, 16):
                d = np.arange(B) * e
                c = np.stack([kap[(base[None] + d[:, None, None] + h) % n] for h in (0, 256)])     # (2, B, R, O)
                if all(len(np.unique(c[..., k])) == C for k in range(0, O, 37)) and \
                        all(len(np.unique(c[..., k])) == C for k in o):
                    break
            else:
                continue
            break
        else:
            raise ValueError("head_copies: no spacing covers the channels")
        W = fw * (s / g.H ** 2)
        vecs = np.zeros((B, n), dtype=np.complex128)
        for k in o:                                             # each channel once, at its first (part, baby, copy)
            ch, at = np.unique(c[..., k], return_index=True)
            h, b, r = np.unravel_index(at, c.shape[:3])
            np.add.at(vecs, (b, r * p + k), 0.5 * W[k, ch] * np.where(h == 0, 1.0, -1j))
        self.hc_fc = [(int(d[b]), vecs[b]) for b in range(B)]
        self.hc_sum = [p << j for j in range(R.bit_length() - 1)]
        self.hc_bias = np.zeros(n)
        self.hc_bias[:O] = fb
        self.hc_plan = {"p": p, "babies": d.tolist(), "copies": R}
        self.compact = self.fc = None
        self.n_cls = O

    def _head_copies_stage(self, ops, x):
        def msum(x, terms, name):
            rot = iter(ops.rotate_many(x, [k for k, _v in terms if k]))
            acc = None
            for k, v in terms:
                t = ops.mult_pt(x if k == 0 else next(rot), v, key=f"{name}.{k}")
                if acc is None:
                    acc = t
                else:
                    ops.inplace_add(acc, t)
            return acc
        z = msum(x, self.hc_masks, "head.compact")
        for st in self.rep_steps:
            z = ops.add(z, ops.rotate(z, st))
        z = ops.add(z, ops.mult_i(ops.rotate(z, 256)))
        y = msum(z, self.hc_fc, "head.fc")
        for st in self.hc_sum:
            y = ops.add(y, ops.rotate(y, st))
        y = ops.add(y, ops.conjugate(y))
        return [ops.add_pt(y, self.hc_bias, key="head.fc.0.bias")]

    def head_stage(self, ops, xs):
        with _step(ops, "head"):
            x = xs[0]
            if self.head_copies:        # at the convs' level: the last refresh then raises short like the others
                x = ops.level_drop(x, 48)
            for st in self.pool_steps:
                x = ops.add(x, ops.rotate(x, st))
            if self.head_copies:
                return self._head_copies_stage(ops, x)
            z = self.compact.apply(ops, [x])[0]
            for st in self.rep_steps:
                z = ops.add(z, ops.rotate(z, st))
            return self.fc.apply(ops, [z])

    def encode(self, img):
        """A normalized (3, 224, 224) image as the input slot vectors (space-to-depth 4; complex-packed in pairs)."""
        v = self.g_in.pack(s2d4(img))
        if not self.cplx:
            return v
        return [v[j] + 1j * v[j + 1] if j + 1 < len(v) else v[j] for j in range(0, len(v), 2)]

    def _rshift(self, ops, xs, site):
        """A ReLU's outputs plus its per-channel constant (lp, the valid pixels only)."""
        if site not in self.relu_shift:
            return xs
        return [ops.add_pt(z, self.relu_shift[site][j], key=f"relu.{site}.{j}.shift") for j, z in enumerate(xs)]

    def _split(self, ops, ws, n_real):
        """Complex conv outputs -> their n_real reals (a lone last one doubled: the split's factor 2)."""
        if not self.cplx:
            return ws
        out = []
        for j, w in enumerate(ws):
            out += split(ops, w) if 2 * j + 1 < n_real else [ops.add(w, w)]
        return out

    def _join(self, ops, xs):
        return join(ops, xs) if self.cplx else xs

    def _out_join(self, ops, xs):
        """The join of a ReLU's outputs (in the ReLU's step with `join_relu`)."""
        if not self.join_relu:
            return self._join(ops, xs)
        with _step(ops, "relu"):
            return self._join(ops, xs)

    def logits(self, cts):
        return np.real(np.asarray(cts[0]))[:self.n_cls]

    def maps(self):
        out = [self.stem]
        for _n, m1, m2, msh, _g in self.blocks:
            out += [m1, m2] + ([msh] if msh is not None else [])
        return out + ([] if self.head_copies else [self.compact, self.fc])

    def rotation_groups(self):
        """The step lists rotated together (each map's hoisted baby steps of one input), mod slots."""
        hc = [[k for k, _v in t] for t in (self.hc_masks, self.hc_fc)] if self.head_copies else []
        return [{int(b) % self.slots for b in bs} - {0} for bs in
                [bs for m in self.maps() for bs in m.babies.values()] + hc]

    def rotations(self):
        steps = {s for m in self.maps() for s in m.rotations()}
        steps |= {s % self.slots for s in self.pool_steps + self.rep_steps + [-1, -GRID]}
        if self.head_copies:
            steps |= {s % self.slots for s in [k for k, _v in self.hc_masks + self.hc_fc] + self.hc_sum + [256]}
        return sorted(steps - {0})

    # ── stages ──
    def _max(self, ops, a, b, site, gain=1.0):
        """gain max(a, b) = gain b + gain ReLU(a - b) (the difference is the ReLU's input: a refresh may land on it, not
        inside; the gain in the branch's series and one scalar product on b), plus the comparison's per-channel
        constant (lp) on the valid pixels."""
        d = [ops.sub(x, y) for x, y in zip(a, b)]
        with _step(ops, "relu"):
            r = self.act(ops, d, site, gain, geom=self.g_ph)
        if gain != 1.0:
            b = [ops.mult(y, gain) for y in b]
        out = [ops.add(y, z) for y, z in zip(b, r)]
        if site in self.mp_shift:
            out = [ops.add_pt(z, self.mp_shift[site][j], key=f"pool.{site}.{j}.shift") for j, z in enumerate(out)]
        return out

    def _conv(self, ops):
        """The convs' step: "conv" with `conv_step` (a plan forbidding refreshes there splits a complex conv output
        into its reals first, at the bottom: the pair refresh returns the two reals, no conjugation on top)."""
        return _step(ops, "conv") if self.conv_step else contextlib.nullcontext()

    def _hold(self, ops, name):
        """The step "hold" for a block of `self.hold` (lp "hold"), else none."""
        return _step(ops, "hold") if any(name.startswith(h) for h in self.hold) else contextlib.nullcontext()

    def stem_stage(self, ops, xs):
        with self._conv(ops):
            w = self.stem.apply(ops, xs)
        n = self.n_ph
        y = self._split(ops, w, 4 * n)
        P = {(a, b): y[(2 * a + b) * n:(2 * a + b + 1) * n] for a in (0, 1) for b in (0, 1)}
        shc = lambda t: [ops.rotate(x, -1) for x in t]
        shr = lambda t: [ops.rotate(x, -GRID) for x in t]
        c0 = self._max(ops, self._max(ops, P[0, 0], P[0, 1], "mp.0"), shc(P[0, 1]), "mp.1")
        c1 = self._max(ops, self._max(ops, P[1, 0], P[1, 1], "mp.2"), shc(P[1, 1]), "mp.3")
        m = self._max(ops, self._max(ops, c0, c1, "mp.4"), shr(c1), "mp.5", self.k_pool)
        m2 = [ops.add(x, x) for x in m] if self.stem_double else m
        with _step(ops, "relu"):
            if self.k_late != 1.0:
                m2 = [ops.mult(x, self.k_late) for x in m2]
            out = self._rshift(ops, self.act(ops, m2, "stem", self.gain["stem"], geom=self.g_ph), "stem")
        return self._out_join(ops, out)

    def block_stage(self, ops, xs, bi):
        name, m1, m2, msh, g1 = self.blocks[bi]
        with self._hold(ops, name):
            with self._conv(ops):
                w = m1.apply(ops, xs)
            y = self._split(ops, w, g1.n_ct)
        with _step(ops, "relu"):
            h = self._join(ops, self._rshift(ops, self.act(ops, y, name + ".a1", geom=g1), name + ".a1"))
        with self._conv(ops):
            y = m2.apply(ops, h)
            r = msh.apply(ops, xs) if msh is not None else xs
            w = [ops.add(a, c) for a, c in zip(y, r)]
        y = self._split(ops, w, g1.n_ct)
        with _step(ops, "relu"):
            out = self._rshift(ops, self.act(ops, y, name + ".a2", self.gain[name + ".a2"], geom=g1), name + ".a2")
        return out if bi == len(self.blocks) - 1 else self._out_join(ops, out)

    def stages(self):
        out = [("stem", self.stem_stage)]
        out += [(name, lambda ops, xs, b=b: self.block_stage(ops, xs, b)) for b, (name, *_r) in enumerate(self.blocks)]
        out += [("head", self.head_stage)]
        if not self.one_stage:
            return out

        def net(ops, xs):
            for _lab, fn in out:
                xs = fn(ops, xs)
            return xs
        return [("net", net)]

    def forward(self, ops, xs):
        for _lab, fn in self.stages():
            xs = fn(ops, xs)
        return xs

    def stats(self):
        out = {"stem": self.stem.stats()}
        for name, m1, m2, msh, _g in self.blocks:
            out[name + ".c1"], out[name + ".c2"] = m1.stats(), m2.stats()
            if msh is not None:
                out[name + ".sc"] = msh.stats()
        if self.head_copies:
            out["head"] = {"pts": len(self.hc_masks) + len(self.hc_fc), **self.hc_plan}
        else:
            out["head.compact"], out["head.fc"] = self.compact.stats(), self.fc.stats()
        return out
