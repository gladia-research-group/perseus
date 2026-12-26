"""The per-site fits of the SANA port's polynomial maps (configs.json, which dit.nonlinear.PolyNL reads), from stats.py's
ranges; each kind of map's own fit is in dit/fits.py.

    .venv/bin/python -m perseus.examples.sana.fit --stats stats_ref.npz --out configs.json
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from perseus.dit import fits
from perseus.dit.fits import fit_exp, fit_gelu_clip, fit_recip_cgs, fit_relu, fit_silu_site, softmax_recips

from . import hf

DEG_ALIGN, SM_LAST, EXP_TARGET = False, 1e-5, 1e-9     # calibrate's align, sm_last, exp_target when not given


def calibrate_text(summ_g, summ_s, align=None):
    """The caption stage's sites: Gemma's final norm (g.norm, stats.py --gemma) and the caption projection's (ref.py:
    caption.*). Gemma's layers are the general encoder's (decoder/encoder: decoder/calibrate.py
    --first 207, its own configs: impl_text.TEXT_CONFIGS)."""
    align = DEG_ALIGN if align is None else align
    cfg = {"ln": {}}
    st = summ_g["g.norm"]
    cfg["ln"]["g.norm"] = fits.fit_ln(st["lo"], st["hi"], 16 * math.sqrt(st["hi"]), align)
    a = summ_s["caption.act"]
    cfg["gelu_clip"] = {"caption.act": fit_gelu_clip(1.5 * max(abs(a["lo"]), abs(a["hi"])))}
    st = summ_s["caption.norm"]
    cfg["ln"]["caption.norm"] = fits.fit_ln(st["lo"], st["hi"], summ_s["caption.norm.in"]["absmax"], align)
    return cfg


def resid_scale(resid, target=128.0):
    """(D,) power-of-two r >= 1: the residual stream carried as x / r stays within ~target on every channel."""
    m = np.asarray(resid).max(0)
    return np.exp2(np.ceil(np.log2(np.maximum(1.0, m / target))))


def calibrate(summ, xa_center, n_layers=28, la_delta=1e-3, relu=((13, 13, 13, 13), 11, 1.5, (3, 3)), sm_rounds=4,
              kc_max=12, resid=None, silu_degs=(15, 27), den_margin=16.0, sm_loose=0.3, den_zero_margin=256.0,
              center_margin=2.0, umax=7.0, qnorm_margin=1.5, qnorm_eps=0.01, qnorm_deg=14, sm_last=None,
              exp_target=None, align=None):
    """SANA's sites from stats.py's summary; `xa_center` {b<i>: [L, U]}: the cross-attention's row-centred score range
    per block; `sm_last`: the softmax's last reciprocal's target; `align`: fits.py's _fit_site."""
    sm_last, exp_target, align = (d if v is None else v for v, d in (
        (sm_last, SM_LAST), (exp_target, EXP_TARGET), (align, DEG_ALIGN)))
    cfg = {"la_delta": la_delta, "sm_rounds": sm_rounds, "relu": fit_relu(*relu), "inv_sqrt": {}, "recip": {},
           "exp": {}, "silu": {}, "ln": {},
           "resid_scale": (resid_scale(resid) if resid is not None else np.ones(1152)).tolist()}
    for b in range(n_layers):
        p = f"b{b}"
        for site in (p + ".la.q", p + ".la.k"):
            cfg["relu"]["sites"][site] = {"B": relu[2] * summ[site]["absmax"]}
        for site in (p + ".la.knorm", p + ".xa.qnorm", p + ".xa.knorm"):
            cfg["inv_sqrt"][site] = fits.fit_inv_sqrt(summ[site]["lo"], summ[site]["hi"], align)
        den = summ[p + ".la.den"]
        # 2 (den + delta), the scale sigma carried by S and z (linear_attention): the band [2 lo, 2 max] / sigma, lo the
        # smallest recorded quantile above the zero class (a query with no positive feature: den = num = 0, any finite
        # reciprocal) over den_margin, so the band is the data's, not delta's
        sigma = max(den["hi"], 1.0) / 4.0
        q0 = float(den["q"][0])                      # the 1e-4 quantile
        lo_den = max(la_delta, q0 / den_margin) if q0 > 1e-6 * den["hi"] else la_delta
        if lo_den == la_delta:
            # the zero class reaches the 1e-4 quantile: from the first quantile above it over den_zero_margin (delta's
            # band puts the reciprocal near 1 / delta on those rows: too large to refresh; below the floor the
            # recursion under-converges, bounded, and those rows' numerators are 0)
            qs = [float(v) for v in den["q"] if v > 1e-6 * den["hi"]]
            lo_den = max(la_delta, qs[0] / den_zero_margin) if qs else la_delta
        # the Chebyshev-scaled Goldschmidt recursion
        cfg["recip"][p + ".la.den"] = dict(fit_recip_cgs(2 * lo_den / sigma, 2 * den["hi"] * 2 / sigma), sigma=sigma)
        if p + ".la.hq" in summ:
            # SANA_LA_QNORM (linear_attention._qnorm_recips): H the top of the kernel's 2 sum relu(q) per head (u = that / H in
            # [0, 1], qnorm_margin over the data: the series' domain); gain a puts the top of 2 den / sigma / (u + eps)
            # <= (2 / sigma) zbar H / 2 / (1 + eps) on den's own data top 8 (the band's top is 16)
            H = 2.0 * qnorm_margin * summ[p + ".la.hq"]["hi"]
            cfg.setdefault("la_qnorm", {"eps": qnorm_eps, "deg": qnorm_deg})[p + ".la"] = {
                "H": H, "a": 8.0 * (1.0 + qnorm_eps) * sigma / (summ[p + ".la.zbar"]["hi"] * H)}
        # the scores less their row mean (cross_attention.center_keys) on [L, U] (xa_center's, times center_margin); the fewest
        # rounds that put U / 2^r under umax; exp anchored at the top (every value <= 1); the row's largest centred
        # score is >= 0, so its sum >= e^(-U / 2^r)
        L, U = (center_margin * float(v) for v in xa_center[p])
        r = 0
        while U / 2 ** r > umax:
            r += 1
        cfg["exp"][p + ".xa.sm.exp"] = fit_exp(L, U, U, r, target=exp_target)
        cfg.setdefault("sm_rounds_site", {})[p + ".xa.sm"] = r
        softmax_recips(cfg["recip"], p + ".xa.sm", (0.5 * math.exp(-U / 2 ** r), 1.05 * kc_max),
                       (0.5 / kc_max, 1.05), r, sm_loose, cgs=True, last=sm_last)
        for site in (p + ".ff.act1", p + ".ff.act2"):
            # act1 reads a PCMM output (10 products of room): p1 at degree 13 (6 levels) fits the series under the guard
            degs = (13, silu_degs[1]) if site.endswith("act1") else silu_degs
            cfg["silu"][site] = fit_silu_site(summ[site]["absmax"], 1.5, *degs)
        for site in (p + ".ln1", p + ".ln2"):
            cfg["ln"][site] = fits.fit_ln(summ[site]["lo"], summ[site]["hi"], summ[site + ".in"]["absmax"], align)
    cfg["ln"]["out.ln"] = fits.fit_ln(summ["out.ln"]["lo"], summ["out.ln"]["hi"], summ["out.ln.in"]["absmax"], align)
    return cfg


def main():
    """The shipped configs' recipe by default (hf.CONFIGS: its `meta` records the arguments)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="stats_ref.npz", help="stats.py's SANA sites (under the scratch root)")
    ap.add_argument("--stats-gemma", default="stats_gemma.npz", help="stats.py --gemma's: the caption stage's final "
                    "norm (absent: no text side)")
    ap.add_argument("--out", default="configs.json")
    ap.add_argument("--la-delta", type=float, default=1e-3)
    ap.add_argument("--silu-degs", default="15,27", help="THOR p1, p2 degrees (the sites no single series fits; "
                    "15,27: depth 12, the room a PCMM output lands with)")
    ap.add_argument("--relu-degs", default="13,13,13,13", help="the one-sided sign composite's stage degrees")
    ap.add_argument("--relu-eps-bits", type=float, default=11, help="its margin 2^-bits (of the site bound B)")
    ap.add_argument("--relu-margin", type=float, default=1.5, help="the ReLU sites' bound over their max |x|")
    ap.add_argument("--relu-polish", default="3,3", help="m,k: a smoothstep S(m, k) on the composite's step (its "
                    "ripple flattened; none subtracted); '' for none")
    ap.add_argument("--relu-k", default="13,13,27/10/3,3", help="degs/eps_bits[/m,k]: the keys' own composite "
                    "(their features are summed over the tokens: a wider step is tolerated); '' for relu's")
    ap.add_argument("--sm-last", type=float, default=1e-5, help="the softmax's last reciprocal round's target "
                    "(Llama prefill's SM_CHEB_GS: 1e-3)")
    ap.add_argument("--exp-target", type=float, default=1e-9, help="the softmax exp series' relative error "
                    "(Llama prefill's coarser exp: PF_SM_EXP_EPS)")
    ap.add_argument("--sm-rounds", type=int, default=4, help="softmax squaring rounds (exp on the 2^-r scaled scores)")
    ap.add_argument("--sm-loose", type=float, default=0.3, help="the softmax's intermediate reciprocals to this "
                    "relative error (the next round cancels it), the last to 1e-5")
    ap.add_argument("--kc-max", type=int, default=12, help="SANA cross-attention keys at most (BOS + prompt tokens)")
    ap.add_argument("--xa-center-margin", type=float, default=2.0, help="the centred scores' range over the recorded")
    ap.add_argument("--xa-umax", type=float, default=7.0, help="the largest top of a round's exp domain")
    ap.add_argument("--den-margin", type=float, default=16.0, help="la.den's band from its smallest recorded "
                    "quantile above the zero class over this margin")
    ap.add_argument("--den-zero-margin", type=float, default=256.0, help="la.den: blocks whose zero class reaches the "
                    "1e-4 quantile from the first quantile above it over this margin")
    ap.add_argument("--deg-align", action="store_true", help="inv_sqrt / ln seeds ranked by eval_chebyshev's "
                    "units (series_units + 4 per Newton): the fewest units, then the lowest degree, meeting the same "
                    "targets")
    a = ap.parse_args()
    st = np.load(hf.scratch(a.stats), allow_pickle=True)
    summ = st["summary"].item()
    # the cross-attention's row-centred score range per block (ref.cross_attention's site)
    xa_center = {f"b{b}": [summ[f"b{b}.xa.sm.c"]["lo"], summ[f"b{b}.xa.sm.c"]["hi"]] for b in range(28)}
    polish = lambda v: tuple(int(x) for x in v.split(",")) if v else None          # noqa: E731
    cfg = calibrate(summ, xa_center, la_delta=a.la_delta, resid=st["resid"],
                    relu=(tuple(int(d) for d in a.relu_degs.split(",")), a.relu_eps_bits, a.relu_margin,
                          polish(a.relu_polish)),
                    sm_rounds=a.sm_rounds, kc_max=a.kc_max, den_margin=a.den_margin, sm_loose=a.sm_loose,
                    den_zero_margin=a.den_zero_margin, center_margin=a.xa_center_margin, umax=a.xa_umax,
                    silu_degs=tuple(int(d) for d in a.silu_degs.split(",")), sm_last=a.sm_last,
                    exp_target=a.exp_target, align=a.deg_align)
    if a.relu_k:
        parts = a.relu_k.split("/")
        cfg["relu_k"] = fit_relu(tuple(int(d) for d in parts[0].split(",")), float(parts[1]), a.relu_margin,
                                 polish(parts[2]) if len(parts) > 2 else None)
        cfg["relu_k"].pop("sites")                      # the bounds stay relu's
    if os.path.exists(hf.scratch(a.stats_gemma)):
        sg = np.load(hf.scratch(a.stats_gemma), allow_pickle=True)
        txt = calibrate_text(sg["summary"].item(), summ, a.deg_align)
        cfg["ln"].update(txt.pop("ln"))
        cfg.update(txt)
    cfg["meta"] = {"tool": "python -m perseus.examples.sana.fit", "args": vars(a)}
    with open(hf.scratch(a.out), "w") as f:
        json.dump(cfg, f, indent=1)
    r = cfg["recip"]
    print(f"[fit] {hf.scratch(a.out)}: relu ripple {cfg['relu']['ripple']:.2e}; la.den iters "
          f"{sorted(set(v.get('iters', v.get('cgs', {}).get('k', -1)) for k, v in r.items() if k.endswith('la.den')))}"
          f" (-1: Chebyshev seed); exp degs {sorted(set(len(v['cheb']) - 1 for v in cfg['exp'].values()))}")


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)


if __name__ == "__main__":
    main()
