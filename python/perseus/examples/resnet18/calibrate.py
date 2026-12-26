"""The composite-sign ReLU calibration of ResNet-18 / ImageNet (calibrate/approximations/relu.py): per-site max |x| over
calibration images (weights.calib_indices: never a test image), the ladder fitted once, written as the configs.json
"relu" section. Site "stem" is the stem conv's output (the max pool and its ReLU read it at 1 / (2 B), convnet/activation.Ladder).

    python -m perseus.examples.resnet18.calibrate --degs 15,7,7 --eps 0.0078125 --margin 1.5 --n 1000

--per-channel: per-channel scales for the ladder (lowdepth.scales, the identity skips' sites tied; config
resnet18_imagenet_fp). --lp --orig: the low-depth activations on the original network instead (lowdepth.calibrate_orig:
one Chebyshev series per ReLU, the pool's comparisons a short composite, per-channel scales; --consts one additive
constant per channel and site), the "lp" section:

    python -m perseus.examples.resnet18.calibrate --lp --orig --consts --drop-dead --name resnet18_imagenet_o1 --r2 31 --r1 31 --mp-degs 15,15 --mp-eps 0.015625 --margin 1.65

--site PATTERN=FORM:DEG gives the matching sites their own series and --hold the blocks one refresh each (before a2;
convnet/network.py "hold"), e.g. layer1's blocks on a degree-15 a1 inside the refresh window of a2:

    ... --form half --t3 --r2 46 --r1 46 --site 'layer1.*.a1=free:15' --hold layer1
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from omegaconf import OmegaConf

from perseus.compat import earlier_first


@earlier_first("resnet18")
def site_max(net, x, batch=50):
    """({site: max |x|} of the ReLUs, "stem" the stem conv's output, {comparison: max |a - b|} of the pool)."""
    from perseus.convnet.weights import exact, exact_max, reference
    mx, mp = {}, {}

    def see(into, site, *ts):
        into[site] = max([into.get(site, 0.0)] + [float(t.abs().max()) for t in ts])

    def act(t, site):
        if site != "stem":
            see(mx, site, t)
        return exact(t, site)

    def pool(a, b, site):
        see(mp, site, a - b)
        if site in ("mp.0", "mp.2"):        # the four phases of the stem conv's output
            see(mx, "stem", a, b)
        return exact_max(a, b, site)
    reference(net, x, act, pool, batch=batch)
    return mx, mp


def main(argv=None):
    from perseus._paths import CONFIGS
    from perseus.calibrate.approximations.relu import fit_relu_section

    from . import weights as R
    ap = argparse.ArgumentParser()
    ap.add_argument("--degs", default="15,7,7")
    ap.add_argument("--eps", type=float, default=2 ** -7)
    ap.add_argument("--margin", type=float, default=1.5)
    ap.add_argument("--n", type=int, default=1000, help="calibration images")
    ap.add_argument("--name", default="resnet18_imagenet")
    ap.add_argument("--eval", default="folded", choices=("folded", "unit"))
    ap.add_argument("--mp-degs", default="", help="the max-pool comparisons' composite (default: the ReLUs')")
    ap.add_argument("--mp-eps", type=float, default=None, help="default 2^-10 (--lp: 1/48)")
    ap.add_argument("--lp", action="store_true", help="the low-depth activations (lowdepth.py)")
    ap.add_argument("--r2", type=int, default=31, help="--lp: the stem and a2 ReLUs' degree")
    ap.add_argument("--r1", type=int, default=31, help="--lp: the a1 ReLUs' degree")
    ap.add_argument("--form", default="free", choices=("free", "even", "half", "zero", "lin"))
    ap.add_argument("--mp-margin", type=float, default=1.25)
    ap.add_argument("--floor", type=float, default=0.1)
    ap.add_argument("--device", default=None)
    ap.add_argument("--per-channel", action="store_true", help="per-channel scales (lowdepth.scales: margin * site max * "
                    "profile, --floor, the identity skips' sites tied; the pool on 2 B_stem, B_stem raised to half the "
                    "largest comparison's scale, --mp-margin) for the composite ladder of the original network")
    ap.add_argument("--orig", action="store_true", help="--lp on the ORIGINAL network: no conv refit and no weights "
                    "file (lowdepth.calibrate_orig), --consts adds one constant per channel and site, --drop-dead "
                    "computes them with the zero stem channels left out")
    ap.add_argument("--consts", action="store_true")
    ap.add_argument("--t3", action="store_true", help="--lp --orig: the even series' cubic pieces on one shared T_3 "
                    "(impl/relu.cheb_series_t3: u/2 + even 46 in 11 products and 6 levels)")
    ap.add_argument("--drop-dead", action="store_true")
    ap.add_argument("--site", action="append", default=[], help="--lp --orig: PATTERN=FORM:DEG, the sites the fnmatch "
                    "pattern matches take that form and degree (repeatable; e.g. 'layer1.*.a1=free:15')")
    ap.add_argument("--mp-site", action="append", default=[], help="--lp --orig: PATTERN=DEGS/EPS, the pool "
                    "comparisons the fnmatch pattern matches on that composite (repeatable; e.g. 'mp.[0-3]=15,7/0.0208')")
    ap.add_argument("--hold", default="", help="--lp --orig: block-name prefixes (comma list) whose first conv and split "
                    "run in the step 'hold' (plan with FORBID_STEPS=relu,hold: one refresh per such block, before a2)")
    ap.add_argument("--scale-images", default=None, help="--lp --orig: an image parquet (an 'image' column; e.g. ImageNet "
                    "training images resized to 256, never a test image; read from disk, not downloaded) whose rows "
                    "perm[--scale-start:][:--scale-n] (perm = default_rng(--scale-seed).permutation) add to the "
                    "calibration images' per-channel maxima: the scales only (the densities and constants keep the "
                    "calibration images)")
    ap.add_argument("--scale-n", type=int, default=10000)
    ap.add_argument("--scale-start", type=int, default=0)
    ap.add_argument("--scale-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="--scale-images: decoding processes")
    ap.add_argument("--scale-cache", default=None, help="--scale-images: an .npz of their maxima and largest |logit| "
                    "(written if missing, read if present: the same rows)")
    ap.add_argument("--pool", default="max", choices=("max", "own"), help="--lp --orig: 'max' the stem ReLU reads the "
                    "pool's scale (the largest comparison's); 'own' its own (the last comparison's output scaled by "
                    "B_mp / B_stem in the model)")
    a = ap.parse_args(argv)
    if a.lp:
        return _lp(a)
    a.mp_eps = 2 ** -10 if a.mp_eps is None else a.mp_eps
    net = R.network()
    x, _ = R.images(R.calib_indices(a.n))
    sites, mp = site_max(net, x)
    cfg = OmegaConf.create({"degs": [int(d) for d in a.degs.split(",")], "eps": a.eps, "margin": a.margin})
    section = fit_relu_section(sites, cfg)
    if a.per_channel:
        import torch

        from perseus.convnet.ranges import maxima

        from . import lowdepth as L
        amax, _ = maxima(net.to(torch.float32), torch.from_numpy(x).float().split(50), augment=False)
        B, _Bm = L.scales(net.arch, amax, a.margin, a.mp_margin, a.floor, pool="stem2")
        section["sites"] = {k: {"B": B[k].tolist()} for k in sorted(B) if not k.startswith("mp.")}
        section.update(per_channel={"margin": a.margin, "mp_margin": a.mp_margin, "floor": a.floor, "pool": "stem2"})
    if a.eval == "folded":      # the product by x rides the last series: no level of its own
        section["eval"] = "folded"
        section["depth"] -= 1
    if a.mp_degs:               # the max-pool comparisons on their own composite (scale 2 B_stem)
        from perseus.calibrate.approximations.relu import depth, fit_composite_sign
        degs = [int(d) for d in a.mp_degs.split(",")]
        st = fit_composite_sign(degs, a.mp_eps)
        section["mp"] = {"degs": degs, "eps": a.mp_eps, "depth": depth(degs) - (a.eval == "folded"),
                         "stages": [{"cheb": c.tolist(), "h": h} for c, h in st]}
    out = os.path.join(CONFIGS, a.name, "configs.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    doc = {"relu": section, "meta": {"model": "torchvision/resnet18 IMAGENET1K_V1", "dataset":
           "hunarbatra/imagenet1k_val_3k (images 3 c + 1, 3 c + 2)", "n_images": a.n,
           "maxpool_diff_max_over_stem_max": {k: v / sites["stem"] for k, v in sorted(mp.items())}}}
    json.dump(doc, open(out, "w"), indent=2)
    print(f"[calibrate] {len(section['sites'])} sites, depth {section['depth']} -> {out}")
    print("[calibrate] B:", {k: round(max(v["B"]) if isinstance(v["B"], list) else v["B"], 2) for k, v in section["sites"].items()})
    print("[calibrate] max-pool |a - b| / max|stem|:", doc["meta"]["maxpool_diff_max_over_stem_max"])
    return 0


def _site(s):
    """--site PATTERN=FORM:DEG -> (pattern, form, degree)."""
    pat, _, fd = s.partition("=")
    f, _, d = fd.partition(":")
    return pat, f, int(d)


def _mp_site(s):
    """--mp-site PATTERN=DEGS/EPS -> (pattern, degs, eps)."""
    pat, _, de = s.partition("=")
    d, _, e = de.partition("/")
    return pat, [int(x) for x in d.split(",")], float(e)


def _lp(a):
    from perseus._paths import CONFIGS

    from . import lowdepth as L
    degs = [int(d) for d in (a.mp_degs or "15,7").split(",")]
    eps = 1 / 48 if a.mp_eps is None else a.mp_eps
    if a.orig:
        from perseus.convnet.weights import dead_stem

        from . import weights as R
        net = R.network()
        dead = dead_stem(net, R.XMAX) if a.drop_dead else ()
        more, lmore = _scale_images(a, net) if a.scale_images else (None, (0.0, 0))
        spec = L.calibrate_orig(net, r2=a.r2, r1=a.r1, mp_degs=degs, mp_eps=eps, margin=a.margin,
                                mp_margin=a.mp_margin, floor=a.floor, form=a.form, consts=a.consts, dead=dead,
                                series_eval="t3" if a.t3 else None, site_specs=[_site(s) for s in a.site],
                                hold=tuple(h for h in a.hold.split(",") if h), mp_sites=[_mp_site(s) for s in a.mp_site],
                                dev=a.device or "cpu", amax_more=more, lmax_more=lmore, pool=a.pool)
        d = os.path.join(CONFIGS, a.name)
        os.makedirs(d, exist_ok=True)
        doc = {"lp": spec, "meta": {"model": "torchvision/resnet18 IMAGENET1K_V1 (original convs)", "dataset":
               "hunarbatra/imagenet1k_val_3k (images 3 c + 1, 3 c + 2)", "method": "lowdepth.calibrate_orig"}}
        if more is not None:
            spec["n_images"]["scale_more"] = a.scale_n
            doc["meta"]["scale_images"] = {"file": os.path.basename(a.scale_images), "rows": a.scale_n,
                                           "start": a.scale_start, "seed": a.scale_seed,
                                           "selection": "numpy default_rng(seed).permutation(rows)[start:start + rows]",
                                           "preprocess": "shorter side 256, center crop 224 (weights.preprocess)"}
        out = os.path.join(d, "configs.json")
        json.dump(doc, open(out + ".part", "w"), indent=1)
        os.replace(out + ".part", out)
        print(f"[calibrate] lp original: degrees {a.r2} / {a.r1}, pool {degs} eps {eps:.4g}, constants {a.consts} -> {out}")
        return 0
    raise SystemExit("--lp needs --orig")


def _scale_images(a, net):
    """--scale-images: the per-channel maxima (convnet.ranges.maxima) of the parquet's rows, chunk by chunk, and (their
    largest |logit|, rows)."""
    import time

    import numpy as np
    import torch

    from perseus.convnet.ranges import maxima

    from . import weights as R
    t0 = time.time()
    key = [os.path.abspath(a.scale_images), a.scale_n, a.scale_start, a.scale_seed]
    if a.scale_cache and os.path.exists(a.scale_cache):
        z = np.load(a.scale_cache)
        assert list(z["key"]) == [str(k) for k in key], (a.scale_cache, list(z["key"]), key)
        print(f"[calibrate] scale images: maxima from {a.scale_cache}", flush=True)
        return {k[2:]: z[k] for k in z.files if k.startswith("a:")}, (float(z["lmax"]), a.scale_n)
    dev = a.device or "cpu"
    net = net.to(torch.float32, dev)
    amax, n, lm = {}, 0, []
    for x in R.parquet_images(a.scale_images, a.scale_n, a.scale_start, a.scale_seed, workers=a.workers):
        m, top = maxima(net, torch.from_numpy(x).to(dev).split(50), augment=False)
        lm.append(top)
        amax = m if not amax else {k: np.maximum(v, m[k]) for k, v in amax.items()}
        n += len(x)
        print(f"[calibrate] scale images {n}/{a.scale_n} {time.time() - t0:.0f}s", flush=True)
    if a.scale_cache:
        np.savez(a.scale_cache, key=np.array([str(k) for k in key]), lmax=max(lm), **{"a:" + k: v for k, v in amax.items()})
    return amax, (max(lm), n)


if __name__ == "__main__":
    sys.exit(main())
