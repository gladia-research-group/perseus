"""A checkpoint as the convs of its Arch with BatchNorm folded in, and the float network on them: `forward` with hooks for
the activations, which the references, the calibration and the range check share."""
from __future__ import annotations

import dataclasses

import numpy as np

from . import models
from .arch import Arch
from .maps.gapped import fold_bn


@dataclasses.dataclass
class Layer:
    """One residual block: [(W, b)] of its convs, their strides, the shortcut's (W, b) or None (the identity)."""
    name: str
    stride: int
    convs: list
    strides: tuple
    shortcut: tuple | None
    sites: tuple


@dataclasses.dataclass
class Weights:
    arch: Arch
    stem: tuple
    blocks: list
    fc: tuple

    def to(self, dtype, device="cpu"):
        """The same with torch tensors."""
        import torch
        f = lambda Wb: None if Wb is None else tuple(torch.as_tensor(np.asarray(v), dtype=dtype, device=device) for v in Wb)
        return Weights(self.arch, f(self.stem), [dataclasses.replace(b, convs=[f(c) for c in b.convs],
                                                                     shortcut=f(b.shortcut)) for b in self.blocks], f(self.fc))


def load(sd: dict, arch: Arch) -> Weights:
    """The Weights of a state dict {name: array}; a tensor that is missing, left over or of another shape is an error."""
    rename = getattr(models.family(arch.family), "rename", lambda n: n)
    sd, used = {rename(k): v for k, v in sd.items() if not k.endswith("num_batches_tracked")}, set()

    def get(name, shape):
        if name not in sd or tuple(sd[name].shape) != tuple(shape):
            raise ValueError(f"{name}: {tuple(sd[name].shape) if name in sd else 'missing'}, the description has {tuple(shape)}")
        used.add(name)
        return np.asarray(sd[name], dtype=np.float64)

    def folded(conv, bn, c_in, c, k):
        return fold_bn(get(conv + ".weight", (c, c_in, k, k)), None,
                       *(get(f"{bn}.{n}", (c,)) for n in ("weight", "bias", "running_mean", "running_var")))
    c = arch.stem.channels
    stem = folded("conv1", "bn1", arch.colours, c, arch.stem.kernel)
    blocks = []
    for b in arch.blocks:
        convs, c_in = [], c
        for j, v in enumerate(b.convs, 1):
            convs.append(folded(f"{b.name}.conv{j}", f"{b.name}.bn{j}", c_in, v.channels, v.kernel))
            c_in = v.channels
        short = folded(f"{b.name}.downsample.0", f"{b.name}.downsample.1", c, c_in, 1) if b.shortcut else None
        blocks.append(Layer(b.name, b.stride, convs, tuple(v.stride for v in b.convs), short, b.sites))
        c = c_in
    fc = get("fc.weight", (arch.classes, c)), get("fc.bias", (arch.classes,))
    if left := sorted(set(sd) - used):
        raise ValueError(f"tensors the description has no place for: {', '.join(left[:8])}")
    return Weights(arch, stem, blocks, fc)


def max_pool(P, shifted, mx):
    """The 3 x 3 / stride-2 max pool of a map given by its stride-2 phases P[a, b] (pixels (2 h + a, 2 w + b)), as six
    pairwise maxes: `mx(a, b, site)` at sites mp.0 .. mp.5, `shifted(t, down)` the map moved by one pixel, zeros coming
    in (a ReLU follows: max(window, 0) is unchanged)."""
    c0 = mx(mx(P[0, 0], P[0, 1], "mp.0"), shifted(P[0, 1], False), "mp.1")
    c1 = mx(mx(P[1, 0], P[1, 1], "mp.2"), shifted(P[1, 1], False), "mp.3")
    return mx(mx(c0, c1, "mp.4"), shifted(c1, True), "mp.5")


def reorder(net: Weights, P) -> Weights:
    """The same network with the stem's channels, and those of the sites an identity ties to them, in the order `P`."""
    tie, src, blocks = set(net.arch.ties()[0]), "stem", []
    cols, rows = lambda Wb: (Wb[0][:, P], Wb[1]), lambda Wb: (Wb[0][P], Wb[1][P])
    for b in net.blocks:
        convs, short, end = list(b.convs), b.shortcut, b.sites[-1]
        if src in tie:
            convs[0], short = cols(convs[0]), None if short is None else cols(short)
        if end in tie:
            convs[-1] = rows(convs[-1])
        blocks.append(dataclasses.replace(b, convs=convs, shortcut=short))
        src = end
    return Weights(net.arch, rows(net.stem), blocks, cols(net.fc) if src in tie else net.fc)


def exact(t, site):
    return t.clamp_min(0)


def exact_max(a, b, site):
    import torch
    return torch.maximum(a, b)


def forward(net: Weights, x, act=exact, mx=exact_max, dead=(), batch=None):
    """The logits of images x (n, C, H, H), all torch (`Weights.to`): `act(t, site)` the activation, `mx(a, b, site)` the
    pool's pairwise max, `dead` stem channels at 0 after their ReLU (`dead_stem`), `batch` images at a time in the convs."""
    import torch
    import torch.nn.functional as F

    def conv(t, Wb, stride):
        f = lambda v: F.conv2d(v, Wb[0], Wb[1], stride=stride, padding=Wb[0].shape[-1] // 2)
        return f(t) if batch is None else torch.cat([f(v) for v in t.split(batch)])
    y = conv(x, net.stem, net.arch.stem.stride)
    if net.arch.pool:
        y = max_pool({(a, b): y[:, :, a::2, b::2] for a in (0, 1) for b in (0, 1)},
                     lambda t, down: F.pad(t, (0, 0, 1, 0))[:, :, :-1] if down else F.pad(t, (1, 0))[..., :-1], mx)
    h = act(y, "stem")
    if len(dead):
        h[:, list(dead)] = 0.0
    for b in net.blocks:
        t = h
        for Wb, s, site in zip(b.convs[:-1], b.strides, b.sites):
            t = act(conv(t, Wb, s), site)
        t = conv(t, b.convs[-1], b.strides[-1])
        h = act(t + (h if b.shortcut is None else conv(h, b.shortcut, b.stride)), b.sites[-1])
    return h.mean(dim=(2, 3)) @ net.fc[0].T + net.fc[1]


def reference(net: Weights, x, act=exact, mx=exact_max, dead=(), batch=50):
    """float64 logits of normalized images (numpy, numpy out), `batch` at a time."""
    import torch
    net = net.to(torch.float64)
    with torch.no_grad():
        return np.concatenate([forward(net, torch.from_numpy(np.asarray(x[i:i + batch], dtype=np.float64)), act, mx, dead)
                               .numpy() for i in range(0, len(x), batch)])


def dead_stem(net: Weights, xmax: float):
    """The stem's channels whose conv is negative on every input with |x| <= xmax: 0 after the ReLU, so leaving them out
    is exact."""
    W, b = net.stem
    return [int(c) for c in np.nonzero(np.abs(W).reshape(len(W), -1).sum(1) * xmax + b < 0)[0]]
