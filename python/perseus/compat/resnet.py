"""The earlier names of examples/resnet (ResNet-20) on perseus.convnet: the networks take a state dict, an activation
hook `act(ops, cts, site, gain)` and scales {site: B}, and keep their attributes, stages and maps. resnet18.py builds on
this module."""
from __future__ import annotations

import operator
from typing import NamedTuple

import numpy as np

from perseus.convnet import weights as W
from perseus.convnet.activation import Exact, Series, lp_section
from perseus.convnet.arch import Arch, Conv, Stage
from perseus.convnet.layouts.batch import Batch
from perseus.convnet.layouts.gapped import Gapped
from perseus.convnet.layouts.mux import Mux
from perseus.convnet.maps.gapped import fold_bn
from perseus.convnet.network import Network
from perseus.convnet.tfhe import SCALE as TFHE_SCALE  # noqa: F401
from perseus.convnet.tfhe import Argmax, SignSwitch

WIDTHS = (16, 32, 64)
DEPTH = 3                  # blocks per stage
B16 = 16
load_lp = lp_section


# ── weights.py: a state dict of any classes and widths, tensors it does not know left alone ──
class Block(NamedTuple):
    """One residual block as the earlier tuple, readable as convnet.weights.Layer."""
    name: str
    stride: int
    conv1: tuple
    conv2: tuple
    shortcut: tuple | None

    convs = property(lambda self: [self.conv1, self.conv2])
    strides = property(lambda self: (self.stride, 1))
    sites = property(lambda self: (self.name + ".a1", self.name + ".a2"))


def folded(sd, stages, depth):
    """(stem, [Block], fc) of a state dict: every conv as (W, b) with its BN folded."""
    def conv(name, bn):
        norm = (sd[f"{bn}.{k}"] for k in ("weight", "bias", "running_mean", "running_var"))
        return fold_bn(sd[name + ".weight"], None, *norm)
    out = []
    for s in range(stages):
        for i in range(depth):
            p = f"layer{s + 1}.{i}"
            short = conv(p + ".downsample.0", p + ".downsample.1") if p + ".downsample.0.weight" in sd else None
            out.append(Block(p, 2 if s and not i else 1, conv(p + ".conv1", p + ".bn1"), conv(p + ".conv2", p + ".bn2"),
                             short))
    return conv("conv1", "bn1"), out, (sd["fc.weight"], sd["fc.bias"])


def blocks(sd):
    """(stem, [(name, stride, conv1, conv2, shortcut | None)], fc): every conv as (W, b) with its BN folded."""
    return folded(sd, len(WIDTHS), DEPTH)


def arch(stem, blks, fc, size=32, pool=False):
    """The description of folded weights."""
    stages = {}
    for b in map(Block._make, blks):
        stages.setdefault(b.name.split(".")[0], []).append(b)
    co, ci, k, _ = stem[0].shape
    stages = tuple(Stage(len(v), len(v[0].conv1[1]), v[0].stride) for v in stages.values())
    return Arch("resnet" if pool else "cifar_resnet", size, Conv(co, k, 2 if pool else 1), stages, len(fc[1]), pool,
                colours=ci)


def network(stem, blks, fc, size=32, pool=False):
    """Folded weights as convnet.weights.Weights."""
    layers = [W.Layer(b.name, b.stride, b.convs, b.strides, b.shortcut, b.sites) for b in map(Block._make, blks)]
    return W.Weights(arch(stem, blks, fc, size, pool), stem, layers, fc)


def forward64(net, x, *hooks):
    """convnet.weights.forward in float64, numpy in and out, the images in one batch."""
    import torch
    with torch.no_grad():
        return W.forward(net.to(torch.float64), torch.from_numpy(np.asarray(x, dtype=np.float64)), *hooks).numpy()


def reference(sd, x, relu=None):
    """float64 forward of normalized images x (n, 3, 32, 32) on the folded convs -> (n, 10) logits; `relu(t, site)`
    replaces the activation (default: the exact max(t, 0)); sites "stem", "<block>.a1", "<block>.a2"."""
    return forward64(network(*blocks(sd)), x, relu or W.exact)


def site_max(sd, x, batch=500):
    from perseus.examples.resnet.calibrate import site_max as new
    return new(network(*blocks(sd)), x, batch)


class Net:
    """fit_relu.py's network in float32, called as net(x, act)."""

    def __init__(self, sd):
        import torch
        f = lambda w: None if w is None else tuple(torch.from_numpy(np.asarray(v)).float() for v in w)
        stem, blks, fc = blocks(sd)
        self.arch = arch(stem, blks, fc)
        self.stem, self.fc = f(stem), f(fc)
        self.blocks = [Block(b.name, b.stride, f(b.conv1), f(b.conv2), f(b.shortcut)) for b in blks]
        self.sites, self.ties = self.arch.sites, self.arch.ties()

    def __call__(self, x, act):
        return W.forward(self, x, act)


# ── even_relu.py, run.py: activation hooks ──
def per_channel(v, shape):
    """A scale as a factor of a weight tensor: a float, or one per channel along `shape`'s -1."""
    return np.reshape(np.asarray(v, dtype=np.float64), shape) if np.ndim(v) else float(v)


def lp_scales(spec):
    return {k: np.asarray(v["B"], dtype=np.float64) for k, v in spec["sites"].items()}


def lp_shifts(spec):
    return {} if spec is None else {k: np.asarray(v["shift"], dtype=np.float64) for k, v in spec["sites"].items()}


def series(spec):
    """The "lp" section's Series; a hook alone may come without the scales."""
    return Series({**spec, "sites": {k: {"B": 1.0, **v} for k, v in spec["sites"].items()}})


def lp_act(spec):
    """The networks' activation hook on inputs already divided by B; `mask`: the result times that slot vector."""
    s = series(spec)

    def act(ops, xs, site, gain=1.0, geom=None, mask=None):
        return s(ops, xs, site, gain, mask=mask)
    return act


def lp_reference(spec):
    """relu(t, site) in torch: what the encrypted series computes, noise-free (`reference`)."""
    import torch
    from numpy.polynomial import chebyshev as C

    def relu(t, site):
        v = spec["sites"][site]
        b, k = (np.asarray(v[n], dtype=np.float64)[:, None, None] for n in ("B", "shift"))
        return torch.from_numpy(b * C.chebval(t.numpy() / b, v["cheb"]) + k)
    return relu


def relu_exact(ops, xs, site, gain=1.0, geom=None, mask=None):
    return [gain * np.maximum(x.real, 0.0) * (1.0 if mask is None else mask) for x in xs]


def relu_act(section):
    """(act(ops, cts, site), stages, {site: B}) from the configs.json "relu" section; the act reads inputs already
    divided by their B. "eval": "folded" evaluates by impl/relu.relu_folded."""
    from perseus.impl.relu import relu_config, relu_folded, relu_unit, unit_stages
    stages, B = relu_config(section)
    coefs = unit_stages(stages)
    unit = relu_folded if section.get("eval") == "folded" else relu_unit

    def act(ops, xs, site, gain=1.0, geom=None):
        return [unit(ops, x, coefs, gain) for x in xs]
    return act, stages, B


def tfhe_act(ops, xs, site, gain=1.0, geom=None):
    """gain * ReLU, its sign by scheme switching (convnet.tfhe.SignSwitch); inputs divided by B TFHE_SCALE."""
    return SignSwitch({})(ops, xs, site, gain, geom=geom)


# ── model.py, mux.py, batch.py: the networks ──
class Hook(Exact):
    """An activation hook as the activation of a convnet.network.Network. `scales` {site: B} (None: 1), `shift` {site:
    one constant a channel}, `takes` the keywords the hook gets besides the gain."""

    def __init__(self, fn, sites, scales=None, shift=None, takes=("geom",)):
        super().__init__({s: 1.0 if scales is None else per_channel(scales[s], (-1,)) for s in sites})
        self.fn, self.shift, self.takes = fn, dict(shift or {}), takes

    def __call__(self, ops, xs, site, gain=1.0, geom=None, mask=None):
        kw = {"geom": geom, "mask": mask}
        return self.fn(ops, xs, site, gain, **{k: kw[k] for k in self.takes})

    compare = __call__


def at(path):
    """An attribute that is one of an inner object, "net.act.fn"."""
    path, name = path.rsplit(".", 1)
    owner = operator.attrgetter(path)
    return property(lambda self: getattr(owner(self), name), lambda self, v: setattr(owner(self), name, v))


class Wrapped:
    """What the networks share: `net` is the Network that runs."""
    act, gain, stem, slots = at("net.act.fn"), at("net.gain"), at("net.stem"), at("net.layout.slots")
    g_in = property(lambda self: self.net.layout.geoms["input"])

    def encode(self, img):
        return self.net.encode(img)

    def logits(self, cts):
        return self.net.logits(cts)

    def rotations(self):
        return self.net.rotations()

    def stages(self):
        """[(label, fn(ops, cts) -> cts)]"""
        return self.net.stages()

    def forward(self, ops, xs):
        for _lab, fn in self.stages():
            xs = fn(ops, xs)
        return xs


class Staged(Wrapped):
    """One stage a block, or the whole network as one (`one_stage`: the planner places every refresh)."""
    tail = ()

    def stem_stage(self, ops, xs):
        return self.net._stem(ops, xs)

    def block_stage(self, ops, xs, b):
        return self.net._block(ops, xs, b)

    def head_stage(self, ops, xs):
        return self.net._head(ops, xs)

    def stages(self):
        out = [("stem", self.stem_stage)]
        out += [(b[0], lambda ops, xs, i=i: self.block_stage(ops, xs, i)) for i, b in enumerate(self.blocks)]
        out += [("head", self.head_stage), *self.tail]
        if not self.one_stage:
            return out

        def net(ops, xs):
            for _lab, fn in out:
                xs = fn(ops, xs)
            return xs
        return [("net", net)]


class ResNet20(Staged):
    refresh, head = at("net.refresh"), at("net.layout.fc")

    def __init__(self, sd, act=relu_exact, slots=1 << 15, scales=None, refresh=False, one_stage=False, argmax=False,
                 argmax_scale=1 / 16, conv_m=None):
        """`refresh`: a bootstrap of every block / head stage's inputs on entry. `argmax`: a last stage that adds the
        encrypted one-hot of the logits' argmax, the differences read at `argmax_scale`. `conv_m`: every conv's baby
        steps over the channel offsets (None: about their square root)."""
        w = network(*blocks(sd))
        self.one_stage, self.argmax, self.argmax_scale = one_stage, argmax, float(argmax_scale)
        self.net = Network(w, Hook(act, w.arch.sites, scales), Gapped(w.arch, slots, conv_m), refresh=refresh)
        self.blocks = [(n, *ms, sh) for n, _s, ms, sh in self.net.blocks]

    @property
    def tail(self):
        return [("argmax", self.argmax_stage)] if self.argmax else []

    def argmax_stage(self, ops, xs):
        """The logits and the one-hot of their argmax (convnet.tfhe.Argmax)."""
        return Argmax(self.head.go, self.argmax_scale)(ops, xs)

    def onehot(self, cts):
        """The argmax stage's one-hot (its last ciphertext; class c at block slot 0 of block c)."""
        return Argmax(self.head.go).onehot(cts)

    def specs(self):
        return self.net.convs() + [self.head]


class ResNet20Mux(Wrapped):
    one, steps, fc = at("net.layout.one"), at("net.layout.sums"), at("net.layout.fc")

    def __init__(self, sd, act=relu_exact, slots=1 << 15, scales=None, lp=None):
        """`scales`: {site: B}, a float or one per channel; `lp`: the "lp" section, whose "shift" adds one constant per
        channel to each ReLU's output."""
        w = network(*blocks(sd))
        self.net = Network(w, Hook(act, w.arch.sites, scales, lp_shifts(lp), ("mask",)), Mux(w.arch, slots))
        self.O, self.shift = w.arch.classes, {k: v[0] for k, v in self.net.shift.items()}
        self.blocks, src, geom = [], "stem", self.net.layout.geom
        for n, sites, ms, sh in self.net.blocks:
            self.blocks.append((n, src in self.one, geom(src), geom(sites[-1]), *ms, sh))
            src = sites[-1]

    def maps(self):
        return self.net.convs() + [self.fc]


class ResNet20Batch(Wrapped):
    batch = B16
    shift, steps, out, fc = at("net.shift"), at("net.layout.sums"), at("net.layout.out"), at("net.layout.fc")

    def __init__(self, sd, act=relu_exact, slots=1 << 15, scales=None, lp=None):
        """`scales`, `lp`: ResNet20Mux's."""
        w = network(*blocks(sd))
        self.net = Network(w, Hook(act, w.arch.sites, scales, lp_shifts(lp), ()), Batch(w.arch, slots))
        self.O, self.blocks = w.arch.classes, [(n, *ms, sh) for n, _s, ms, sh in self.net.blocks]
        self.geoms = {g.g: g for s, g in self.net.layout.geoms.items() if s != "input"}

    def encode(self, imgs):
        """(16, 3, 32, 32) -> 4 complex slot vectors."""
        return self.net.encode(imgs)

    def maps(self):
        """[(map, times applied)]"""
        times = lambda m, cts: (m, cts // m.n_in)
        cts = self.g_in.n_ct // self.stem.n_in
        out = [times(self.stem, self.g_in.n_ct)]
        for _n, m1, m2, ms in self.blocks:
            nxt = cts // m1.n_in
            out += [times(m1, cts), times(m2, nxt)] + ([times(ms, cts)] if ms is not None else [])
            cts = nxt
        return out + [(self.fc, 1)]
