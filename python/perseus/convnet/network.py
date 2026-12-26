"""The encrypted forward of a residual network, the same for every layout: stem, blocks, head. Every conv carries the
scales of the activations around it (scales.py)."""
from __future__ import annotations

import contextlib

import numpy as np

from . import scales
from .layouts.base import step
from .weights import max_pool, reorder


class Network:
    def __init__(self, weights, act, layout, *, one_stage=True, refresh=False, tail=(), dead=(), pool_late=False,
                 conv_step=False):
        """`one_stage`: the whole network as one stage, the planner placing every refresh; else one a block, `refresh`
        a refresh of each stage's inputs. `tail`: more stages [(label, fn(ops, cts) -> cts)] after the head. `dead`: stem
        channels that are 0 on every input (weights.dead_stem), which the layout leaves out. `pool_late`: the stem's ReLU
        multiplies by the pool's scale ratio after its refresh (else the last comparison's other operand takes that product,
        one level past the refresh's entry). `conv_step`: the convs in a step "conv" of their own (a plan that forbids
        refreshes there splits a complex output into its reals first, at the bottom)."""
        arch = weights.arch
        if len(dead):                   # the live channels first
            order = np.array([c for c in range(arch.stem.channels) if c not in set(dead)] + sorted(dead))
            weights, act, layout.dead = reorder(weights, order), act.reorder(order, arch.ties()[0]), len(dead)
        self.arch, self.act, self.layout = arch, act, layout
        self.one_stage, self.refresh, self.tail, self.conv_step = one_stage, refresh, list(tail), conv_step
        B = {s: act.scale(s) for s in arch.sites}
        at, self.gain = scales.carry(weights.blocks, B, layout.half)
        out = lambda s: layout.half * B[s]
        to = out("stem")
        if arch.pool:                   # the pool on its own scale; the stem's ReLU reads its output times `k_pool`
            p = act.pool_scale
            k, to = scales.ratio(p, B["stem"], "the pool"), layout.half * p
            self.twice = k == 2.0       # by an addition, else in the last comparison or in the ReLU
            self.k_late, self.k_pool = (k, 1.0) if pool_late and not self.twice else (1.0, k)
            by = lambda s: self.k_pool if s == "mp.5" and not self.twice else 1.0
            self.pool_shift = {s: layout.constant("stem", v / p * by(s)) for s, v in act.pool_shift.items()}
        self.stem = layout.conv(scales.fold(weights.stem, 1.0, to), "input", "stem", arch.stem.stride, "stem")
        self.blocks, src = [], "stem"
        for b in weights.blocks:
            convs, s, c_src = [], at[src], src
            for j, (Wb, stride, site) in enumerate(zip(b.convs, b.strides, b.sites), 1):
                convs.append(layout.conv(scales.fold(Wb, s, out(site)), c_src, site, stride, f"{b.name}.c{j}"))
                s, c_src = B[site], site
            end = b.sites[-1]
            short = None if b.shortcut is None else \
                layout.conv(scales.fold(b.shortcut, at[src], out(end)), src, end, b.stride, b.name + ".sc")
            self.blocks.append((b.name, b.sites, convs, short))
            src = end
        # what the slots without a pixel hold in the last map: an identity shortcut hands it on, a conv clears it
        empty = act.empty(0.0, "stem")
        if len(dead) and np.ndim(empty):
            empty = np.where(np.arange(len(empty)) < len(empty) - len(dead), empty, 0.0)
        for b in weights.blocks:
            empty = act.empty(empty if b.shortcut is None else 0.0, b.sites[-1])
        layout.head(*weights.fc, at[src], empty)
        self.shift = {s: layout.constant(s, np.asarray(v) / at.get(s, B[s])) for s, v in act.shift.items()}

    @property
    def batch(self):
        return self.layout.batch

    @property
    def bank(self):
        return self.layout.bank

    def encode(self, x):
        return self.layout.encode(x)

    def logits(self, vals):
        return self.layout.logits(vals)

    def convs(self):
        return [self.stem] + [m for _n, _s, ms, short in self.blocks for m in ms + [short] if m is not None]

    def rotations(self):
        return sorted(self.layout.rotations() | {s for m in self.convs() for s in m.rotations()})

    def rotation_groups(self):
        """The step lists rotated together (a map's hoisted baby steps of one input), mod slots."""
        n = self.layout.slots
        return [{int(b) % n for b in bs} - {0} for m in self.convs() + self.layout.head_maps() for bs in m.babies.values()]

    # ── stages ──
    def _in(self, ops, xs):
        # a copy: a refresh is in place, and the recorder reads a stage's input by name after the stage
        return [ops.bootstrap(ops.copy(x)) for x in xs] if self.refresh else xs

    def _conv(self, ops):
        return step(ops, "conv") if self.conv_step else contextlib.nullcontext()

    def _act(self, ops, xs, site):
        return self.layout.activate(ops, xs, site, self.act, self.gain.get(site, 1.0), self.shift.get(site),
                                    last=site == self.arch.sites[-1])

    def _max(self, ops, a, b, site, gain=1.0):
        """gain max(a, b) = gain b + gain ReLU(a - b), plus the comparison's constants. The difference is the ReLU's
        input: a refresh may land on it, not inside."""
        d = [ops.sub(x, y) for x, y in zip(a, b)]
        with step(ops, "relu"):
            r = self.act.compare(ops, d, site, gain, geom=self.layout.geom("stem"))
        if gain != 1.0:
            b = [ops.mult(y, gain) for y in b]
        out = [ops.add(y, z) for y, z in zip(b, r)]
        if site not in self.pool_shift:
            return out
        return [ops.add_pt(z, v, key=f"pool.{site}.{j}.shift") for j, (z, v) in enumerate(zip(out, self.pool_shift[site]))]

    def _pool(self, ops, xs):
        L = self.layout
        m = max_pool(L.phases(ops, xs), lambda t, down: L.shifted(ops, t, down),
                     lambda a, b, site: self._max(ops, a, b, site, self.k_pool if site == "mp.5" and not self.twice else 1.0))
        return [ops.add(x, x) for x in m] if self.twice else m

    def _stem(self, ops, xs):
        with self._conv(ops):
            ys = self.layout.apply(ops, self.stem, xs)
        if not self.arch.pool:
            return self._act(ops, self.layout.reals(ops, ys, "stem"), "stem")
        ys = self._pool(ops, ys)
        if self.k_late != 1.0:
            with step(ops, "relu"):
                ys = [ops.mult(y, self.k_late) for y in ys]
        return self._act(ops, ys, "stem")

    def _block(self, ops, h, i):
        L, (name, sites, convs, short) = self.layout, self.blocks[i]
        h = self._in(ops, h)
        x = y = L.expand(ops, h, self.blocks[i - 1][1][-1] if i else "stem")
        for m, site in zip(convs[:-1], sites):
            held = site == sites[0] and name.startswith(self.act.hold)
            with step(ops, "hold") if held else contextlib.nullcontext():
                with self._conv(ops):
                    y = L.apply(ops, m, y)
                y = L.reals(ops, y, site)
            y = L.expand(ops, self._act(ops, y, site), site)
        with self._conv(ops):
            y = L.residual(ops, convs[-1], y, short, x, h)
        return self._act(ops, L.reals(ops, y, sites[-1]), sites[-1])

    def _head(self, ops, xs):
        with step(ops, "head"):         # a plan can give the head, with no refresh after it, its own envelope
            return self.layout.run_head(ops, self._in(ops, xs))

    def stages(self):
        """[(label, fn(ops, cts) -> cts)]"""
        out = [("stem", self._stem)]
        out += [(b[0], lambda ops, xs, i=i: self._block(ops, xs, i)) for i, b in enumerate(self.blocks)]
        out += [("head", self._head)] + self.tail
        if not self.one_stage:
            return out

        def net(ops, xs):
            for _label, fn in out:
                xs = fn(ops, xs)
            return xs
        return [("net", net)]

    def forward(self, ops, xs):
        for _label, fn in self.stages():
            xs = fn(ops, xs)
        return xs
