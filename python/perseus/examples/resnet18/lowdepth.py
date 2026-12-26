"""Low-depth activations for ResNet-18 / ImageNet on the original network (configs resnet18_imagenet_o1, _o2): every
ReLU one direct Chebyshev series r(x) ~ ReLU(x) (degree 31: 5 levels, 15: 4), the max-pool comparisons a short
composite sign; the checkpoint's convs, no training, no labels, calibration images only (weights.calib_indices: never
a test image).

* Per-channel scales. A ReLU site reads x = t / B[c], B[c] = margin * (the site's max |t|) * profile[c], the profile
  the site's per-channel max over its max, floored at `floor`. Sites joined by an identity skip share one profile up to
  a scalar (`Arch.ties`: the stem's pool and ReLU with layer1's a2 inputs, each later stage's two a2 inputs), so every
  gain between them is a scalar (convnet/scales.carry); the a1 sites are free. The max pool's six
  comparisons read d / B_stem (the stem conv carries the scale).
* One series per ReLU site, least squares on [-1, 1] weighted by the site's input density (float network) plus a
  small uniform floor (`form` "free"; "zero": r(0) = 0).
* Constants (convnet/fit.constants): per channel and site one additive constant, the mean error of the approximate network's
  own activation there over calibration images, site after site on the activations the sites before it produce, on
  the valid pixels only; the head takes the spare slots' value off (`Layout.head`).

    python -m perseus.examples.resnet18.calibrate --lp --orig --consts --drop-dead --name resnet18_imagenet_o1 --r2 31 --r1 31 --mp-degs 15,15 --mp-eps 0.015625 --margin 1.65
"""
from __future__ import annotations

import numpy as np

from perseus.compat import earlier_first, moved
from perseus.convnet import fit, ranges
from perseus.convnet.activation import Series

MP = tuple(f"mp.{i}" for i in range(6))
GUARD = 2.0          # the client's guard: |logit| <= GUARD x the calibration images' largest (spec["guard"])


def fit_relu(deg, rho, form="zero", kappa=3e-3):
    """Chebyshev coefficients (numpy chebval convention, on [-1, 1]) of r ~ ReLU, least squares weighted by the density
    `rho` plus a floor kappa. convnet.fit's forms ("half", "even": E even of degree <= deg, impl/relu.relu_direct evaluates
    it as a series in T_2(x); "free"), and "zero": x S(x), deg S = deg - 1; "lin": a x + x Q(x), Q odd of degree < deg (the
    odd part linear)."""
    from numpy.polynomial import chebyshev as C
    if form not in ("zero", "lin"):
        return fit.relu_series(deg, rho, form, kappa)
    u, w = fit.grid(rho, kappa)
    S = C.chebvander(u, deg - 1)
    if form == "lin":
        S = S[:, [1] + list(range(1, deg, 2))]
        S[:, 0] = 1.0                                   # column 0: a (x * 1), then x T_j, j odd
    s = np.linalg.lstsq(u[:, None] * S * w[:, None], np.maximum(u, 0.0) * w, rcond=None)[0]
    if form == "lin":
        q = np.zeros(deg)
        q[0] = s[0]
        q[1::2] = s[1:]
        s = q
    return C.chebmulx(s)[:deg + 1]


def comp_stages(degs, eps):
    from perseus.calibrate.approximations.relu import fit_composite_sign
    return [(np.asarray(c, dtype=np.float64), float(h)) for c, h in fit_composite_sign(list(degs), float(eps))]


@earlier_first("resnet18")
def scales(arch, amax, margin=1.5, mp_margin=1.25, floor=0.1, pool="max"):
    """({site: B[c]}, B_mp[c]): margin * site max * profile (tied sites share the max of their profiles), mp sites
    mp_margin. The pool's one scale B_mp (`pool`): "max" the largest comparison's, the stem ReLU reading the pool's
    output at that scale too (B_stem = B_mp); "stem2" twice the stem ReLU's (raised to half the largest comparison's
    where that is larger); "own": the pool on B_mp, the stem ReLU on its own scale (the network scales the last comparison's
    output by B_mp / B_stem, a scalar: the profiles are tied); "site": each comparison its own (study only; B_mp
    None)."""
    prof = {k: np.maximum(v / max(v.max(), 1e-300), floor) for k, v in amax.items()}
    for gr in arch.ties():
        gr = gr + list(MP) if "stem" in gr else gr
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


def trimmed(c):
    """A series as the encrypted evaluation trims it (poly._cheb_trim), zero-padded to its length: the reference is
    then exact."""
    from perseus.impl.poly import _cheb_trim
    c = [float(v) for v in c]
    t = _cheb_trim(c)
    return t + [0.0] * (len(c) - len(t))


@earlier_first("resnet18")
def calibrate_orig(net, r2=31, r1=15, mp_degs=(15, 7, 7), mp_eps=1 / 128, margin=1.5, mp_margin=1.25, floor=0.1,
                   form="free", consts=True, dead=(), n_scale=2000, n_density=500, n_fit=1500, dev="cpu",
                   bs=50, X=None, log=print, series_eval=None, site_specs=(), hold=(), mp_sites=(), amax_more=None,
                   lmax_more=(0.0, 0), pool="max", dtype=None):
    """The "lp" section for the ORIGINAL network (the convs untouched, no weights file): per-channel scales (the pool's
    one scale the largest comparison's, the stem ReLU reading it), one series per ReLU site, the pool's composite, and
    with `consts` one additive constant per channel and site (convnet.fit.constants). `site_specs` [(fnmatch pattern, form,
    degree)]: the sites a pattern matches take that form and degree (the last match wins; e.g. ("layer1.*.a1", "free",
    15)); `hold` block-name prefixes whose first conv and split run in the forbidden step "hold" (convnet/network.py); `mp_sites`
    [(fnmatch pattern, degs, eps)]: the comparisons a pattern matches on their own composite (spec["mp"]["sites"]);
    `amax_more` ({site: per-channel max} of more images): merged into the scales' maxima; `lmax_more`
    (largest |logit|, images) of those images: with the calibration images', the client's guard (spec["guard"]: a
    decrypted logit beyond GUARD x the float network's largest |logit| means an input past the series' range)."""
    import fnmatch
    import time

    import torch
    t0 = time.time()
    dtype = dtype or torch.float32
    net = net.to(dtype, dev)
    if X is None:
        from . import weights as R
        X = torch.from_numpy(R.images(R.calib_indices(n_scale))[0])
    X = X.to(dev, dtype)
    amax, lmax = ranges.maxima(net, X[:n_scale].split(bs), augment=False)
    if amax_more is not None:
        amax = {k: np.maximum(v, amax_more[k]) for k, v in amax.items()}
    B, Bm = scales(net.arch, amax, margin, mp_margin, floor, pool)
    rho = fit.densities(net, X[:n_density], B, bs)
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
        if series_eval:     # convnet/activation.Series' evaluation of the series ("t3": impl/relu.cheb_series_t3)
            sites[k]["eval"] = series_eval
    st = comp_stages(mp_degs, mp_eps)
    spec = {"form": form, "margin": margin, "mp_margin": mp_margin, "floor": floor, "sites": sites, "pool": pool,
            "original": True, "mp": {"degs": [int(d) for d in mp_degs], "eps": float(mp_eps), "B": Bm.tolist(),
                                     "stages": [{"cheb": c.tolist(), "h": h} for c, h in st]},
            "n_images": {"scale": n_scale, "density": n_density, "constants": n_fit if consts else 0},
            "mp_over_pool": {k: float(B[k].max() / Bm.max()) for k in MP},
            "stem_over_own": float(B["stem"].max() / (margin * amax["stem"].max()))}
    lmax = max(lmax, lmax_more[0])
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
        act = Series(spec)
        fit.constants(net, act, X[:n_fit], dead, bs)
        spec["mp"]["shift"] = {k: v.tolist() for k, v in act.pool_shift.items()}
        for k, v in act.shift.items():
            sites[k]["shift"] = v.tolist()
        spec["dead"] = [int(c) for c in dead]
        log(f"[lp] constants {time.time() - t0:.0f}s")
    return spec


__getattr__ = moved(__name__)
