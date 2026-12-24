"""Low-depth activations for ResNet-18 / ImageNet on the original network (configs resnet18_imagenet_o1, _o2): every
ReLU one direct Chebyshev series r(x) ~ ReLU(x) (degree 31: 5 levels, 15: 4), the max-pool comparisons a short
composite sign; the checkpoint's convs, no training, no labels, calibration images only (weights.calib_indices: never
a test image).

* Per-channel scales. A ReLU site reads x = t / B[c], B[c] = margin * (the site's max |t|) * profile[c], the profile
  the site's per-channel max over its max, floored at `floor`. Sites joined by an identity skip share one profile up to
  a scalar (`GROUPS`: the stem's pool and ReLU with layer1's a2 inputs, each later stage's two a2 inputs), so every
  gain between them is a scalar (model.py folds it into the series); the a1 sites are free. The max pool's six
  comparisons read d / B_stem (the stem conv carries the scale, model.py).
* One series per ReLU site, least squares on [-1, 1] weighted by the site's input density (float network) plus a
  small uniform floor (`form` "free"; "zero": r(0) = 0).
* Constants (`constants`): per channel and site one additive constant, the mean error of the approximate network's
  own activation there over calibration images, site after site on the activations the sites before it produce, on
  the valid pixels only; the head's sums read the spare slots' value (`spare_tail`).

    python -m perseus.examples.resnet18.calibrate --lp --orig --consts --drop-dead --name resnet18_imagenet_o1 --r2 31 --r1 31 --mp-degs 15,15 --mp-eps 0.015625 --margin 1.65
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import weights as R

MP = tuple(f"mp.{i}" for i in range(6))
GROUPS = [list(MP) + ["stem", "layer1.0.a2", "layer1.1.a2"]] + [[f"layer{k}.0.a2", f"layer{k}.1.a2"] for k in (2, 3, 4)]
NB = 4000            # density bins on [-1, 1]
GUARD = 2.0          # the client's guard: |logit| <= GUARD x the calibration images' largest (spec["guard"])


# ── fits ──
def fit_relu(deg, rho, form="zero", kappa=3e-3):
    """Chebyshev coefficients (numpy chebval convention, on [-1, 1]) of r ~ ReLU, least squares weighted by the
    density `rho` (NB bins on [-1, 1]) plus a floor kappa (and kappa on 400 Chebyshev nodes: r stays bounded on the
    whole interval). form "free": any degree-`deg` series; "zero": x S(x), deg S = deg - 1; "lin": a x + x Q(x), Q odd
    of degree < deg (the odd part linear); "even": a x + E(x), E even of degree <= deg (impl/relu.relu_direct evaluates
    E as a series in T_2(x): one level more than "free" of degree deg / 2 + 1); "half": x / 2 + E(x), E the fit of |x| / 2
    (ReLU(x) = x / 2 + |x| / 2)."""
    from numpy.polynomial import chebyshev as C
    u = (np.arange(NB) + 0.5) / NB * 2 - 1
    w = np.sqrt(rho + kappa * max(float(rho.max()), 1.0) + kappa)
    u = np.concatenate([u, np.cos(np.linspace(0, np.pi, 400))])
    w = np.concatenate([w, np.full(400, np.sqrt(kappa))])
    y = np.maximum(u, 0.0)
    if form == "free":
        V = C.chebvander(u, deg)
    elif form == "even":
        V = C.chebvander(u, deg)[:, [1] + list(range(0, deg + 1, 2))]
    elif form == "half":
        V, y = C.chebvander(u, deg)[:, 0::2], np.abs(u) / 2
    else:
        S = C.chebvander(u, deg - 1)
        if form == "lin":
            S = S[:, [1] + list(range(1, deg, 2))]
            S[:, 0] = 1.0                                   # column 0: a (x * 1), then x T_j, j odd
        elif form != "zero":
            raise ValueError(form)
        V = u[:, None] * S
    s = np.linalg.lstsq(V * w[:, None], y * w, rcond=None)[0]
    if form == "free":
        return s
    if form == "half":
        c = np.zeros(deg + 1)
        c[0::2] = s
        c[1] = 0.5
        return c
    if form == "even":
        c = np.zeros(deg + 1)
        c[1] = s[0]
        c[0::2] = s[1:]
        return c
    if form == "lin":
        q = np.zeros(deg)
        q[0] = s[0]
        q[1::2] = s[1:]
        s = q
    return C.chebmulx(s)[:deg + 1]


def comp_stages(degs, eps):
    from perseus.calibrate.approximations.relu import fit_composite_sign
    return [(np.asarray(c, dtype=np.float64), float(h)) for c, h in fit_composite_sign(list(degs), float(eps))]


# ── the activations (torch, any device / dtype): what the encrypted model computes, noise-free ──
def _cheb(u, c):
    b1 = b2 = 0.0 * u
    for a in c[:0:-1]:
        b1, b2 = 2.0 * u * b1 - b2 + a, b1
    return u * b1 - b2 + c[0]


class Act:
    """relu(t, site) = B r_site(t / B) and mx(a, b, site) = b + d step(d / B_mp) + shift_site (d = a - b), from the
    configs.json "lp" section (`spec`, arrays as lists; B_mp = spec["mp"]["B"], the pool's one scale). `mp_B`:
    per-comparison scales instead (study only: the encrypted pool has one scale)."""

    def __init__(self, spec, mp_B=None):
        self.B = {k: np.asarray(v["B"], dtype=np.float64) for k, v in spec["sites"].items()}
        self.c = {k: [float(a) for a in v["cheb"]] for k, v in spec["sites"].items()}
        mp = spec["mp"]
        self.stages = [([float(a) for a in st["cheb"]], float(st["h"])) for st in mp["stages"]]
        # a comparison on its own composite (calibrate_orig mp_sites)
        self.site_stages = {k: [([float(a) for a in st["cheb"]], float(st["h"])) for st in v["stages"]]
                            for k, v in mp.get("sites", {}).items()}
        self.shift = {k: np.asarray(v, dtype=np.float64) for k, v in mp.get("shift", {}).items()}
        # a ReLU site's per-channel constant (calibrate_orig), added to its output on the valid pixels
        self.rs = {k: np.asarray(v["shift"], dtype=np.float64) for k, v in spec["sites"].items() if "shift" in v}
        self.mp_B = mp_B
        self.Bm = np.asarray(mp["B"], dtype=np.float64)
        self.over = 0.0
        self._t = {}

    def _ten(self, key, arr, like):
        k = (key, like.device, like.dtype)
        if k not in self._t:
            import torch
            self._t[k] = torch.as_tensor(arr, device=like.device, dtype=like.dtype)[:, None, None]
        return self._t[k]

    def __call__(self, t, site):
        b = self._ten(("B", site), self.B[site], t)
        u = t / b
        self.over = max(self.over, float(u.abs().max()))
        out = b * _cheb(u, self.c[site])
        if site in self.rs:
            out = out + self._ten(("r", site), self.rs[site], t)
        return out

    def step(self, d, site):
        Bm = self.mp_B[site] if self.mp_B is not None else self.Bm
        u = d / self._ten(("Bm", site), Bm, d)
        self.over = max(self.over, float(u.abs().max()))
        y = u
        for c, h in self.site_stages.get(site, self.stages):
            y = _cheb(y / h, c)
        return y

    def mx(self, a, b, site):
        d = a - b
        out = b + d * self.step(d, site)
        if site in self.shift:
            out = out + self._ten(("s", site), self.shift[site], d)
        return out


def exact_relu(t, site):
    return t.clamp_min(0)


def exact_mx(a, b, site):
    import torch
    return torch.maximum(a, b)


# ── the folded network as tensors, its forward ──
class Net:
    def __init__(self, stem, blks, fc, dev="cpu", dtype=None):
        import torch
        dtype = dtype or torch.float64
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype, device=dev)
        self.stem = (f(stem[0]), f(stem[1]))
        self.blks = [(p, s, (f(a[0]), f(a[1])), (f(b[0]), f(b[1])), None if c is None else (f(c[0]), f(c[1])))
                     for p, s, a, b, c in blks]
        self.fc = (f(fc[0]), f(fc[1]))
        self.dev, self.dtype = dev, dtype

    def numpy(self):
        """(stem, blks, fc) of float64 arrays (weights.blocks' form)."""
        g = lambda W: (W[0].double().cpu().numpy(), W[1].double().cpu().numpy())
        return (g(self.stem), [(p, s, g(a), g(b), None if c is None else g(c)) for p, s, a, b, c in self.blks],
                g(self.fc))


def conv(t, Wb, stride):
    import torch.nn.functional as F
    return F.conv2d(t, Wb[0], Wb[1], stride=stride, padding=Wb[0].shape[-1] // 2)


def pool(y, mx):
    P, shc, shr = R.maxpool_parts(y)
    c0 = mx(mx(P[0, 0], P[0, 1], "mp.0"), shc(P[0, 1]), "mp.1")
    c1 = mx(mx(P[1, 0], P[1, 1], "mp.2"), shc(P[1, 1]), "mp.3")
    return mx(mx(c0, c1, "mp.4"), shr(c1), "mp.5")


def forward(net, x, relu=exact_relu, mx=exact_mx):
    h = relu(pool(conv(x, net.stem, 2), mx), "stem")
    for p, s, c1, c2, sh in net.blks:
        t = conv(relu(conv(h, c1, s), p + ".a1"), c2, 1)
        h = relu(t + (conv(h, sh, s) if sh is not None else h), p + ".a2")
    return h.mean((2, 3)) @ net.fc[0].T + net.fc[1]


def logits(net, X, relu=exact_relu, mx=exact_mx, bs=50):
    import torch
    with torch.no_grad():
        return torch.cat([forward(net, X[i:i + bs].to(net.dev, net.dtype), relu, mx).double().cpu()
                          for i in range(0, len(X), bs)]).nan_to_num().numpy()


# ── calibration ──
def site_amax(net, X, bs=50, lmax=None):
    """{site: per-channel max |input|} of the float network (mp sites: the comparison's difference); `lmax` (a list):
    each batch's largest |logit| appended."""
    import torch
    amax = {}

    def rec(t, s):
        a = t.abs().amax((0, 2, 3))
        amax[s] = torch.maximum(amax[s], a) if s in amax else a

    def relu(t, s):
        rec(t, s)
        return t.clamp_min(0)

    def mx(a, b, s):
        rec(a - b, s)
        return torch.maximum(a, b)
    with torch.no_grad():
        for i in range(0, len(X), bs):
            y = forward(net, X[i:i + bs].to(net.dev, net.dtype), relu, mx)
            if lmax is not None:
                lmax.append(float(y.abs().max()))
    return {k: v.double().cpu().numpy() for k, v in amax.items()}


def scales(amax, margin=1.5, mp_margin=1.25, floor=0.1, pool="max"):
    """({site: B[c]}, B_mp[c]): margin * site max * profile (tied sites share the max of their profiles), mp sites
    mp_margin. The pool's one scale B_mp (`pool`): "max" the largest comparison's, the stem ReLU reading the pool's
    output at that scale too (B_stem = B_mp); "stem2" twice the stem ReLU's (raised to half the largest comparison's
    where that is larger); "own": the pool on B_mp, the stem ReLU on its own scale (model.py scales the last comparison's
    output by B_mp / B_stem, a scalar: the profiles are tied); "site": each comparison its own (study only; B_mp
    None)."""
    prof = {k: np.maximum(v / max(v.max(), 1e-300), floor) for k, v in amax.items()}
    for gr in GROUPS:
        p = np.maximum(np.max([amax[s] / max(amax[s].max(), 1e-300) for s in gr], axis=0), floor)
        for s in gr:
            prof[s] = p
    B = {k: (mp_margin if k in MP else margin) * float(amax[k].max()) * prof[k] for k in amax}
    mpB = max(float(B[k].max()) for k in MP) * prof["stem"] / float(prof["stem"].max())
    if pool == "max":
        B["stem"] = mpB
        return B, mpB
    if pool == "own":
        return B, mpB
    if pool == "stem2":
        B["stem"] = np.maximum(B["stem"], mpB / 2)
        return B, 2 * B["stem"]
    assert pool == "site", pool
    return B, None


def density(net, X, B, bs=50):
    """{site: density of x = t / B on [-1, 1]} (NB bins, unit mass per unit length times NB / 2) of the float network."""
    import torch
    H = {}

    def cb(t, s):
        if s not in B:
            return
        h = torch.histc((t / torch.as_tensor(B[s], device=t.device, dtype=t.dtype)[:, None, None]).float(), NB, -1, 1)
        H[s] = H[s] + h if s in H else h

    def relu(t, s):
        cb(t, s)
        return t.clamp_min(0)
    with torch.no_grad():
        for i in range(0, len(X), bs):
            forward(net, X[i:i + bs].to(net.dev, net.dtype), relu, exact_mx)
    return {s: (h / h.sum() * NB / 2).double().cpu().numpy() for s, h in H.items()}


def constants(net, act, X, dead=(), bs=50):
    """act.shift (the pool's comparisons) and act.rs (the ReLU sites): one constant per channel and site, the mean of
    (the float network's activation - the approximate one) over X, site after site on the approximate network's own
    inputs (the convs untouched); `dead` stem channels 0 after the stem ReLU (as the encrypted model has them)."""
    import torch
    with torch.no_grad():
        def bmap(fn, *ts):
            return torch.cat([fn(*[t[i:i + bs] for t in ts]) for i in range(0, len(ts[0]), bs)])
        y = torch.cat([conv(X[i:i + bs].to(net.dev, net.dtype), net.stem, 2) for i in range(0, len(X), bs)])
        P, shc, shr = R.maxpool_parts(y)
        act.shift, act.rs = {}, {}
        act._t.clear()

        def mxp(a, ah, b, bh, k):
            t = torch.maximum(a, b)
            th = bmap(lambda p, q: act.mx(p, q, k), ah, bh)
            s = (t - th).mean((0, 2, 3))
            act.shift[k] = s.double().cpu().numpy()
            act._t.clear()
            return t, th + s[:, None, None]

        def rl(t, th, k):
            h = t.clamp_min(0)
            hh = bmap(lambda v: act(v, k), th)
            s = (h - hh).mean((0, 2, 3))
            act.rs[k] = s.double().cpu().numpy()
            act._t.clear()
            return h, hh + s[:, None, None]
        c0 = mxp(P[0, 0], P[0, 0], P[0, 1], P[0, 1], "mp.0")
        c0 = mxp(*c0, shc(P[0, 1]), shc(P[0, 1]), "mp.1")
        c1 = mxp(P[1, 0], P[1, 0], P[1, 1], P[1, 1], "mp.2")
        c1 = mxp(*c1, shc(P[1, 1]), shc(P[1, 1]), "mp.3")
        m = mxp(*c0, *c1, "mp.4")
        m = mxp(*m, shr(c1[0]), shr(c1[1]), "mp.5")
        del y, P, c0, c1
        h, hh = rl(*m, "stem")
        if len(dead):
            hh[:, list(dead)] = 0.0
        del m
        for p, s, c1, c2, sh in net.blks:
            f1 = lambda x: conv(x, c1, s)
            a, ah = rl(bmap(f1, h), bmap(f1, hh), p + ".a1")
            f2 = lambda x, q: conv(x, c2, 1) + (conv(q, sh, s) if sh is not None else q)
            h, hh = rl(bmap(f2, a, h), bmap(f2, ah, hh), p + ".a2")
            del a, ah


def trimmed(c):
    """A series as the encrypted evaluation trims it (poly._cheb_trim), zero-padded to its length: the reference is
    then exact."""
    from perseus.impl.poly import _cheb_trim
    c = [float(v) for v in c]
    t = _cheb_trim(c)
    return t + [0.0] * (len(c) - len(t))


def calibrate_orig(sd=None, r2=31, r1=15, mp_degs=(15, 7, 7), mp_eps=1 / 128, margin=1.5, mp_margin=1.25, floor=0.1,
                   form="free", consts=True, dead=(), n_scale=2000, n_density=500, n_fit=1500, dev="cpu", dtype=None,
                   bs=50, X=None, log=print, series_eval=None, site_specs=(), hold=(), mp_sites=(), amax_more=None,
                   lmax_more=(0.0, 0), pool="max"):
    """The "lp" section for the ORIGINAL network (the convs untouched, no weights file): per-channel scales (the pool's
    one scale the largest comparison's, the stem ReLU reading it), one series per ReLU site, the pool's composite, and
    with `consts` one additive constant per channel and site (constants()). `site_specs` [(fnmatch pattern, form,
    degree)]: the sites a pattern matches take that form and degree (the last match wins; e.g. ("layer1.*.a1", "free",
    15)); `hold` block-name prefixes whose first conv and split run in the forbidden step "hold" (model.py); `mp_sites`
    [(fnmatch pattern, degs, eps)]: the comparisons a pattern matches on their own composite (spec["mp"]["sites"]);
    `amax_more` ({site: per-channel max}, site_amax of more images): merged into the scales' maxima; `lmax_more`
    (largest |logit|, images) of those images: with the calibration images', the client's guard (spec["guard"]: a
    decrypted logit beyond GUARD x the float network's largest |logit| means an input past the series' range)."""
    import fnmatch
    import time

    import torch
    t0 = time.time()
    dtype = dtype or torch.float32
    sd = sd if sd is not None else R.state_dict()
    net = Net(*R.blocks(sd), dev=dev, dtype=dtype)
    if X is None:
        X = torch.from_numpy(R.images(R.calib_indices(n_scale))[0]).to(dtype)
    lm = []
    amax = site_amax(net, X[:n_scale], bs, lm)
    if amax_more is not None:
        amax = {k: np.maximum(v, amax_more[k]) for k, v in amax.items()}
    B, Bm = scales(amax, margin, mp_margin, floor, pool)
    rho = density(net, X[:n_density], B, bs)
    sites = {}
    for k in B:
        if k in MP:
            continue
        deg, f = (r1 if k.endswith(".a1") else r2), form
        for pat, f_, d_ in site_specs:
            if fnmatch.fnmatchcase(k, pat):
                f, deg = f_, int(d_)
        sites[k] = {"B": B[k].tolist(), "cheb": trimmed(fit_relu(deg, rho[k], f)), "deg": int(deg)}
        if f != form:
            sites[k]["form"] = f
        if series_eval:     # model.lp_act's evaluation of the series ("t3": impl/relu.cheb_series_t3)
            sites[k]["eval"] = series_eval
    st = comp_stages(mp_degs, mp_eps)
    spec = {"form": form, "margin": margin, "mp_margin": mp_margin, "floor": floor, "sites": sites, "pool": pool,
            "original": True, "mp": {"degs": [int(d) for d in mp_degs], "eps": float(mp_eps), "B": Bm.tolist(),
                                     "stages": [{"cheb": c.tolist(), "h": h} for c, h in st]},
            "n_images": {"scale": n_scale, "density": n_density, "constants": n_fit if consts else 0},
            "mp_over_pool": {k: float(B[k].max() / Bm.max()) for k in MP},
            "stem_over_own": float(B["stem"].max() / (margin * amax["stem"].max()))}
    lmax = max(max(lm), lmax_more[0])
    spec["guard"] = {"max_abs_logit": lmax, "images": n_scale + lmax_more[1], "bound": GUARD * lmax}
    if hold:
        spec["hold"] = list(hold)
    for k in MP:
        for pat, d_, e_ in mp_sites:
            if fnmatch.fnmatchcase(k, pat):
                spec["mp"].setdefault("sites", {})[k] = {"degs": [int(d) for d in d_], "eps": float(e_), "stages": [
                    {"cheb": c.tolist(), "h": h} for c, h in comp_stages(d_, e_)]}
    log(f"[lp] original network: scales + density + fits {time.time() - t0:.0f}s; comparison scale / the pool's: "
        f"{ {k: round(v, 3) for k, v in spec['mp_over_pool'].items()} }, stem ReLU scale / its own "
        f"{spec['stem_over_own']:.3f}")
    if consts:
        act = Act(spec)
        constants(net, act, X[:n_fit], dead, bs)
        spec["mp"]["shift"] = {k: v.tolist() for k, v in act.shift.items()}
        for k, v in act.rs.items():
            sites[k]["shift"] = v.tolist()
        spec["dead"] = [int(c) for c in dead]
        log(f"[lp] constants {time.time() - t0:.0f}s")
    return spec


def spare_tail(spec, blks, dead=()):
    """The value (per channel, true units) the last map holds in the grid's spare slots: a conv writes exact zeros
    there, a ReLU makes B r(0 / B) of them (its constant goes to the valid pixels only) and an identity skip carries it
    on (model.py's head subtracts it); `dead` stem channels are never formed (0)."""
    from numpy.polynomial import chebyshev as C
    st = spec["sites"]

    def r(site, t):
        B = np.asarray(st[site]["B"], dtype=np.float64)
        return B * C.chebval(t / B, np.asarray(st[site]["cheb"], dtype=np.float64))
    s = r("stem", 0.0)
    if len(dead):
        s = np.array(np.broadcast_to(s, np.shape(st["stem"]["B"])), dtype=np.float64)
        s[list(dead)] = 0.0
    for p, _s, _c1, _c2, sh in blks:
        s = r(p + ".a2", 0.0 if sh is not None else s)
    return s
