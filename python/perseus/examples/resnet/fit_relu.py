"""The ReLU of the default ResNet-20 plans, fitted (even_relu.py; CPU, original network and weights):

    python -m perseus.examples.resnet.fit_relu --name my_resnet20       # fit, check, write configs/.../my_resnet20
    python -m perseus.examples.resnet.fit_relu --check-only --name resnet20

Every input u = x / B of a series must stay in [-1, 1]: outside, a degree-30 polynomial explodes and the image is lost. The
range rule:
  1. B, one per channel: the largest |x| of `--n` training images, each as it is, flipped, shifted by up to 4 pixels, and
     both (the copies the network was trained on), times `--margin`, or a site's own `--site-margin`;
  2. the check: the network with the fitted series on the training images never used for the ranges, with the same four
     copies, has no input outside. One image outside fails the command: widen the site it names.
A wider B costs accuracy, not levels. The fit is least squares on |u| / 2, weighted by the density of the site's inputs on
`--fit-n` images; one constant per channel then centres each site's error on the same images. No test image is read."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

COPIES = ("as is", "flipped", "shifted", "both")
SITE_MARGINS = ("layer1.0.a1=2", "layer2.0.a2=1.8")
BINS = 4000


def images(n=50000):
    """The first n CIFAR-10 training images, uint8 (n, 3, 32, 32)."""
    import datasets
    import torch
    ds = datasets.load_dataset("uoft-cs/cifar10", split="train").select(range(n))
    return torch.from_numpy(np.stack([np.asarray(r["img"].convert("RGB")) for r in ds])).permute(0, 3, 1, 2)


def copy(raw, ids, k):
    """Copy k (COPIES) of the images `ids`, normalized; the shift is drawn per image and copy, black outside."""
    import torch
    import torch.nn.functional as F
    from . import weights as R
    out = []
    for i in ids:
        x = raw[i]
        if k in (1, 3):
            x = x.flip(2)
        if k >= 2:
            a, b = torch.randint(0, 9, (2,), generator=torch.Generator().manual_seed(100000 * k + i)).tolist()
            x = F.pad(x, (4, 4, 4, 4))[:, a:a + 32, b:b + 32]
        out.append(x)
    m, s = (torch.tensor(v).float()[:, None, None] for v in (R.MEAN, R.STD))
    return (torch.stack(out).float() / 255 - m) / s


class Net:
    """weights.reference in float32, with the weights converted once."""

    def __init__(self, sd):
        import torch
        from . import weights as R
        f = lambda W: None if W is None else tuple(torch.from_numpy(np.asarray(v)).float() for v in W)
        stem, blks, fc = R.blocks(sd)
        self.stem, self.fc = f(stem), f(fc)
        self.blocks = [(n, st, f(c1), f(c2), f(sh)) for n, st, c1, c2, sh in blks]
        self.sites = ["stem"] + [n + a for n, *_r in blks for a in (".a1", ".a2")]
        # the sites an identity shortcut ties share one profile over the channels: a stage's a2 (and the stem)
        self.ties = [["stem"] + [s for s in self.sites if s.startswith("layer1.") and s.endswith("a2")]]
        self.ties += [[s for s in self.sites if s.startswith(p) and s.endswith("a2")] for p in ("layer2.", "layer3.")]

    def __call__(self, x, act):
        import torch.nn.functional as F
        conv = lambda t, W, s: F.conv2d(t, W[0], W[1], stride=s, padding=W[0].shape[-1] // 2)
        h = act(conv(x, self.stem, 1), "stem")
        for n, st, c1, c2, sh in self.blocks:
            y = conv(act(conv(h, c1, st), n + ".a1"), c2, 1)
            h = act(y + (h if sh is None else conv(h, sh, st)), n + ".a2")
        return h.mean((2, 3)) @ self.fc[0].T + self.fc[1]


class EvenRelu:
    """u / 2 + E(u), E(u) = sum_k even[k] T_k(2 u^2 - 1), on u = t / B, times B, plus the channel's constant."""

    def __init__(self, B, even, shift):
        self.B, self.even, self.shift, self.top = B, even, shift, {}      # top: the largest |u| of each image, by site

    def __call__(self, t, site):
        import torch
        b = self.B[site][:, None, None]
        u = t / b
        self.top[site] = u.abs().amax((1, 2, 3))
        v = 2 * u * u - 1
        b1, b2 = torch.zeros_like(v), torch.zeros_like(v)
        c = self.even[site]
        for a in c[:0:-1]:
            b1, b2 = 2 * v * b1 - b2 + float(a), b1
        y = 0.5 * t + b * (v * b1 - b2 + float(c[0]))
        return y + self.shift[site][:, None, None] if site in self.shift else y


def ranges(net, raw, ids, batch=125, log=print):
    """{site: the largest |x| of each channel} over the four copies of the images `ids` (kept in half precision)."""
    import torch
    top = {}

    def act(t, s):
        m = t.abs().amax((0, 2, 3))
        top[s] = torch.maximum(top[s], m) if s in top else m
        return t.clamp_min(0)
    for k, name in enumerate(COPIES):
        t0 = time.time()
        for i in range(0, len(ids), batch):
            net(copy(raw, ids[i:i + batch], k), act)
        log(f"[fit] ranges: {len(ids)} images {name}, {time.time() - t0:.0f}s")
    return {s: v.half().float() for s, v in top.items()}


def scales(net, top, margin, site_margins, floor=0.1):
    """{site: B}: the site's largest value times its margin times a profile over the channels (at least `floor`)."""
    import torch
    prof = {s: (top[s] / top[s].max()).clamp_min(floor) for s in net.sites}
    for tie in net.ties:
        p = torch.stack([top[s] / top[s].max() for s in tie]).amax(0).clamp_min(floor)
        prof.update({s: p for s in tie})
    m = {s: next((v for p, v in site_margins.items() if s.startswith(p)), margin) for s in net.sites}
    return {s: prof[s] * float(top[s].max()) * m[s] for s in net.sites}


def fit(net, B, x, degree=30, kappa=3e-4, batch=250):
    """The even series and the constants on the normalized images x -> EvenRelu."""
    import torch
    from numpy.polynomial import chebyshev as C
    H = {}

    def count(t, s):
        H[s] = H.get(s, 0) + torch.histc(t / B[s][:, None, None], BINS, -1, 1)
        return t.clamp_min(0)
    for i in range(0, len(x), batch):
        net(x[i:i + batch], count)
    even = {}
    grid, ends = (np.arange(BINS) + 0.5) / BINS * 2 - 1, np.cos(np.linspace(0, np.pi, 400))
    u = np.r_[grid, ends]
    V = C.chebvander(u, degree)[:, 0::2]
    for s in net.sites:
        rho = (H[s] / H[s].sum() * BINS / 2).double().numpy()
        w = np.r_[np.sqrt(rho + kappa * max(rho.max(), 1.0) + kappa), np.full(len(ends), np.sqrt(kappa))]
        even[s] = np.linalg.lstsq(V * w[:, None], np.abs(u) / 2 * w, rcond=None)[0]
    act = EvenRelu(B, even, {})

    def centre(t, s):       # the exact network in the first half of the batch, the fitted one in the second
        a, b = t.chunk(2)
        y, z = a.clamp_min(0), act(b, s)
        act.shift[s] = (y - z).mean((0, 2, 3))
        return torch.cat([y, z + act.shift[s][:, None, None]])
    net(torch.cat([x, x]), centre)
    return act


def section(net, act, meta):
    """The configs.json "lp" section."""
    sites = {}
    for s in net.sites:
        c = np.zeros(2 * len(act.even[s]) - 1)
        c[0::2] = act.even[s]
        c[1] = 0.5
        sites[s] = {"B": act.B[s].double().tolist(), "cheb": c.tolist(), "shift": act.shift[s].double().tolist()}
    return {"form": "half", **meta, "sites": sites}


def load(net, lp):
    """`section` read back."""
    import torch
    f = lambda k: {s: torch.tensor(v[k], dtype=torch.float64).float() for s, v in lp["sites"].items()}
    return EvenRelu(f("B"), {s: np.asarray(v["cheb"][0::2]) for s, v in lp["sites"].items()}, f("shift"))


def check(net, act, raw, ids, batch=125, log=print):
    """The number of copies of the images `ids` with an input outside its range in the network with the fitted ReLUs."""
    import torch
    out, worst, same = 0, {s: 0.0 for s in net.sites}, 0
    for k, name in enumerate(COPIES):
        t0, bad = time.time(), 0
        for i in range(0, len(ids), batch):
            x = copy(raw, ids[i:i + batch], k)
            y = net(x, act)
            top = torch.stack([act.top[s] for s in net.sites])
            bad += int((~(top <= 1)).any(0).sum())      # a NaN is outside too
            for s, v in zip(net.sites, top.amax(1).tolist()):
                worst[s] = max(worst[s], v)
            if k == 0:
                same += int((y.argmax(1) == net(x, lambda t, s: t.clamp_min(0)).argmax(1)).sum())
        out += bad
        log(f"[fit] check: {len(ids)} images {name}, {bad} out of range, {time.time() - t0:.0f}s")
    log("[fit] largest |x| / B: " + " ".join(f"{s}={v:.2f}" for s, v in worst.items()))
    log(f"[fit] same class as the exact network: {same}/{len(ids)}")
    log(f"[fit] {'OK' if not out else 'FAILED'}: {out} of {4 * len(ids)} held-out copies out of range")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="configs/model/approximation/<name>/configs.json")
    ap.add_argument("--check-only", action="store_true", help="check the ReLU of --name, write nothing")
    ap.add_argument("--n", type=int, default=20000, help="training images for the ranges (the first ones)")
    ap.add_argument("--fit-n", type=int, default=2000, help="of these, the ones for the densities and the constants")
    ap.add_argument("--check-n", type=int, default=30000, help="held-out training images for the check (from image --n on)")
    ap.add_argument("--degree", type=int, default=30)
    ap.add_argument("--margin", type=float, default=1.5)
    ap.add_argument("--site-margin", action="append", metavar="SITE=MARGIN", help="a site (or prefix) with a margin of its "
                    f"own, repeatable (default: {' '.join(SITE_MARGINS)}; 'none' for none)")
    ap.add_argument("--kappa", type=float, default=3e-4, help="the weight floor where no input falls")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args(argv)
    import torch
    from perseus._paths import CONFIGS
    from . import weights as R
    from .even_relu import load_lp
    assert a.fit_n <= a.n and 0 < a.check_n <= 50000 - a.n, "the check needs images the ranges did not read"
    if a.threads:
        torch.set_num_threads(a.threads)
    log = lambda m: print(m, flush=True)
    path = os.path.join(CONFIGS, a.name, "configs.json")
    net = Net(R.state_dict())
    raw = images(a.n + a.check_n)
    with torch.no_grad():
        if a.check_only:
            act = load(net, load_lp(json.load(open(path))["lp"]))
        else:
            own = [m for m in (a.site_margin or SITE_MARGINS) if m != "none"]
            act = fit(net, scales(net, ranges(net, raw, range(a.n), log=log), a.margin,
                                  {k: float(v) for k, v in (m.split("=") for m in own)}),
                      copy(raw, range(a.fit_n), 0), a.degree, a.kappa)
        bad = check(net, act, raw, range(a.n, a.n + a.check_n), log=log)
    if bad or a.check_only:
        return int(bad > 0)
    meta = {"degs": [a.degree] * 3, "margin": a.margin, "kappa": a.kappa, "site_margins": ",".join(own).replace("=", "*"),
            "ranges": f"largest |x| of training images 0-{a.n - 1:,} as they are, flipped, shifted by up to 4 pixels, and both"}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"lp": section(net, act, meta), "conv": {"layout": "mux"}}, f, indent=1)
    log(f"[fit] -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
