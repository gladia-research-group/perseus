"""The input ranges of the activations. A series is only right on [-B, B]: an image that goes past it anywhere gives a
wrong answer, so the scales B come from the largest inputs over training images, times a margin, and are checked on
images the scales have not seen, each as it is, flipped, shifted, and both."""
from __future__ import annotations

import dataclasses

import numpy as np

from .weights import exact, exact_max, forward

COPIES = ("as is", "flipped", "shifted", "flipped and shifted")


def copies(x, seed, black=0.0):
    """[(name, images)] of a batch (n, C, H, H): COPIES, the shifts up to an eighth of the side, one an image, the
    pixels that come in `black` (a number or one a colour: 0 in the normalized units)."""
    import torch
    n, _c, H, _ = x.shape
    p, bg = H // 8, torch.as_tensor(np.asarray(black), dtype=x.dtype).reshape(-1, 1, 1)
    to = torch.from_numpy(np.random.default_rng(seed).integers(0, 2 * p + 1, (2, n, 2)))

    def shift(v, at):
        big = torch.zeros(*v.shape[:2], H + 2 * p, H + 2 * p, dtype=v.dtype) + bg
        big[:, :, p:p + H, p:p + H] = v
        return torch.stack([b[:, i:i + H, j:j + H] for b, (i, j) in zip(big, at.tolist())])
    f = x.flip(3)
    return list(zip(COPIES, (x, f, shift(x, to[0]), shift(f, to[1]))))


def maxima(net, batches, black=0.0, augment=True):
    """({site: largest |input| a channel}, largest |logit|) of the float network over `batches` of images and their
    copies (`augment`), the pool's comparisons as sites "mp.<k>"."""
    import torch
    top, logit = {}, 0.0

    def see(t, site):
        a = t.abs().amax((0, 2, 3))
        top[site] = torch.maximum(top[site], a) if site in top else a

    def act(t, site):
        see(t, site)
        return exact(t, site)

    def mx(a, b, site):
        see(a - b, site)
        return exact_max(a, b, site)
    with torch.no_grad():
        for i, x in enumerate(batches):
            for _name, v in copies(x, i, black) if augment else [(COPIES[0], x)]:
                logit = max(logit, float(forward(net, v, act, mx).abs().max()))
    return {k: v.double().cpu().numpy() for k, v in top.items()}, logit


def scales(top, ties, margin, floor=0.1):
    """({site: B a channel}, the pool comparisons' B or None): margin * the site's largest input * its profile over the
    channels (at least `floor`), one profile for the sites of a tie, the comparisons on the stem's. `margin`: {site: m}
    ("pool" the comparisons')."""
    pool = sorted(k for k in top if k.startswith("mp."))
    unit = lambda s: top[s] / max(float(top[s].max()), 1e-300)
    B, B_pool = {}, None
    for tie in ties + [[s] for s in top if s not in pool and not any(s in t for t in ties)]:
        stem = "stem" in tie
        prof = np.maximum(np.max([unit(s) for s in tie + (pool if stem else [])], axis=0), floor)
        B.update({s: margin[s] * float(top[s].max()) * prof for s in tie})
        if stem and pool:
            B_pool = margin["pool"] * max(float(top[k].max()) for k in pool) * prof
    return B, B_pool


@dataclasses.dataclass
class Outside:
    images: int                 # looked at, the copies counted
    out: dict                   # {copy: images past a range somewhere}
    largest: dict               # {site: largest |input| / B, over the images in range at every site before it}

    @property
    def total(self):
        return sum(self.out.values())

    def __str__(self):
        s = max(self.largest, key=self.largest.get)
        return (f"{self.total} of {self.images} images out of range ({', '.join(f'{k} {v}' for k, v in self.out.items())}); "
                f"largest input {self.largest[s]:.3f} of the range, at {s}")


def outside(net, act, batches, dead=(), black=0.0):
    """The images of `batches` (and their copies) that leave a range, with the approximations themselves in the network:
    their errors move the later inputs."""
    import torch
    r, worst = Outside(0, dict.fromkeys(COPIES, 0), {}), None

    def see(t, site):
        B = torch.as_tensor(np.asarray(act.scale(site)), dtype=t.dtype).reshape(-1, 1, 1)
        u = (t.abs() / B).amax((1, 2, 3)).nan_to_num(float("inf"), float("inf"))
        r.largest[site] = max(r.largest.get(site, 0.0), float(torch.where(worst > 1.0, 0.0, u).max()))
        torch.maximum(worst, u, out=worst)

    def relu(t, site):
        see(t, site)
        return act.float(t, site)

    def mx(a, b, site):
        see(a - b, site)
        return act.float_max(a, b, site)
    with torch.no_grad():
        for i, x in enumerate(batches):
            for name, v in copies(x, i, black):
                worst = torch.zeros(len(v), dtype=v.dtype)
                forward(net, v, relu, mx, dead)
                r.images += len(v)
                r.out[name] += int((worst > 1.0).sum())
    return r
