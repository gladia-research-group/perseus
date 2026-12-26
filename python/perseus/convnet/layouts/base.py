"""The interface between the network's forward (network.py) and a layout of its maps.

A map between two activations is a list of ciphertexts in one of two forms: what a conv writes (an activation reads it)
and what an activation writes (a conv reads it). Which site a map belongs to says its size: `Arch.shapes`, "input" the
image."""
from __future__ import annotations

import contextlib


def step(ops, label):
    """A step label on the CPU recording (the planner's FORBID_STEPS and envelope settings read it); nothing elsewhere."""
    inf = getattr(ops, "inf", None)
    return inf.step(label) if hasattr(inf, "step") else contextlib.nullcontext()


class Layout:
    half = 1.0              # what a conv's outputs are divided by besides the scale (scales.carry)
    batch = 1               # images a run
    dead = 0                # stem channels that are 0 on every input, the last ones: a layout may leave them out
    bank = None             # the streamed plaintexts (maps/stream.StreamBank)

    def __init__(self, arch, slots=1 << 15):
        self.arch, self.slots = arch, slots
        self.ends = {b.sites[-1] for b in arch.blocks}

    # ── building (weights already scaled) ──
    def conv(self, Wb, src, dst, stride, name):
        """The conv (W, b) from the map of site `src` to the one of site `dst`."""
        raise NotImplementedError

    def head(self, W, b, s, empty):
        """Set the head: the mean over the pixels of the last map, carried at `s`, then W x + b. `empty`: what the map's
        slots without a pixel hold, in true units; a head that sums them too takes it off."""
        raise NotImplementedError

    def constant(self, site, v):
        """One value a channel on the valid pixels of a site's map: a plaintext a ciphertext."""
        raise NotImplementedError

    def geom(self, site):
        """The geometry of a site's map."""
        raise NotImplementedError

    def head_maps(self) -> list:
        """The head's own maps."""
        return []

    def rotations(self) -> set:
        """The rotation steps the layout itself takes (the convs have theirs)."""
        raise NotImplementedError

    # ── running ──
    def encode(self, x):
        """The image (or `batch` of them) as slot vectors."""
        raise NotImplementedError

    def logits(self, vals):
        """The logits from the output's slot vectors."""
        raise NotImplementedError

    def apply(self, ops, conv, xs):
        raise NotImplementedError

    def run_head(self, ops, xs):
        raise NotImplementedError

    def expand(self, ops, xs, site):
        """An activation's output made ready for the convs that read it (a layout with copies fills them here)."""
        return xs

    def residual(self, ops, conv, xs, shortcut, x, h):
        """A block's last conv on `xs` plus its shortcut: a conv on `x`, the block's expanded input, or `h`, the input as
        its activation wrote it."""
        y = self.apply(ops, conv, xs)
        r = h if shortcut is None else self.apply(ops, shortcut, x)
        return [ops.add(a, c) for a, c in zip(y, r)]

    def reals(self, ops, xs, site):
        """A conv's output as the ciphertexts its activation reads (`activate`)."""
        return xs

    def phases(self, ops, xs):
        """The stem conv's output before a max pool: {(a, b): reals of its pixels (2 h + a, 2 w + b)}."""
        raise NotImplementedError

    def shifted(self, ops, xs, down):
        """The reals moved by one pixel, down or to the right, zeros coming in."""
        raise NotImplementedError

    def activate(self, ops, xs, site, act, gain, shift, last=False):
        """The activation of a site on `reals`, then its constants `shift` (`constant`, or None). `last`: the
        head reads it."""
        with step(ops, "relu"):
            ys = act(ops, xs, site, gain, geom=self.geom(site))
            if shift is None:
                return ys
            return [ops.add_pt(y, v, key=f"relu.{site}.{j}") for j, (y, v) in enumerate(zip(ys, shift))]
