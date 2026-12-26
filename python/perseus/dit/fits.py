"""How the polynomial maps of nonlinear.py are fitted, one function per kind of site, from the site's input range.

  relu      one-sided composite sign (calibrate/approximations/relu.py's stages, the step delayed by its gap and lowered
            by its ripple): ReLU(x) ~ x s(x) with s <= 0 on x <= 0, so f(q).z >= 0 and the attention's division stays
            in its band
  inv_sqrt  Chebyshev seed + Newton on the pre-scaled statistic c^2 z (refit_norm_cheb.fit_site)
  recip     Goldschmidt from the Chebyshev-optimal linear seed on [lo, hi]
  exp       one Chebyshev series of exp((x / 2 - c) 2^-r) (x = 2 s, the split's)
  silu      THOR composite (decoder/calibrate.fit_silu) in the Chebyshev basis
  ln        the LayerNorm's NormCfg (center scale, the inverse sqrt's seed + Newton) for blocked.norm_blocked"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

from .nonlinear import goldschmidt
from .refresh import series_units

_UTILS = os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts", "utils")
DEG_STEPS = (2, 6, 14, 28, 60)              # the degrees at which eval_chebyshev's cost steps up (series_units)


def _fit_site(lo, hi, scale, target, align, max_deg=31):
    """(key, degree, Newton iterations, seed, error) of scale / sqrt(x) on [lo, hi]. `align`: ranked by eval_chebyshev's
    own cost (series_units, + 4 per Newton iteration) instead of refit_norm_cheb's log2(deg) depth: the default fits often
    land 1-3 degrees above a step (seeds at 15-17 and 29-31 cost what 28 and 60 cost). Aligned: the fewest units meeting
    the target, then the lowest degree (no extra multiplications for accuracy past the target)."""
    if align:
        return _fit_site_aligned(lo, hi, scale, target)
    sys.path.insert(0, _UTILS)
    from refit_norm_cheb import fit_site
    return fit_site(lo, hi, scale, target, max_deg)


def _fit_site_aligned(lo, hi, scale, target, max_nr=4):
    """refit_norm_cheb.fit_site's chain (the reweighted minimax relative seed, then Newton) ranked by units
    (series_units(deg) + 4 nr: nl.inv_sqrt's hint room), then deg + 3 nr: each step's top decides whether the step
    can meet the target with nr iterations, the step is then scanned up from its bottom."""
    from perseus.impl.poly import NumpyOps, eval_chebyshev, inv_sqrt_newton_d2
    ops = NumpyOps()
    t = np.cos(np.pi * (np.arange(400) + 0.5) / 400)
    xs = (t + 1) / 2 * (hi - lo) + lo
    f = scale / np.sqrt(xs)
    grid = np.geomspace(lo, hi, 4001)
    exact = scale / np.sqrt(grid)
    seeds = {}

    def err(deg, nr):
        if deg not in seeds:
            w = 1.0 / f
            c = np.polynomial.chebyshev.chebfit(t, f, deg, w=w)
            for _ in range(30):
                r = np.abs(np.polynomial.chebyshev.chebval(t, c) / f - 1)
                c = np.polynomial.chebyshev.chebfit(t, f, deg, w=w * (r / r.max() + 0.05))
            seeds[deg] = c
        y = inv_sqrt_newton_d2(ops, grid, eval_chebyshev(ops, grid, seeds[deg], lo, hi), nr, 1.0 / (scale * scale))
        return float(np.max(np.abs(y / exact - 1)))

    best = None
    for bot, top in zip((1,) + DEG_STEPS[:-1], DEG_STEPS):
        for nr in range(max_nr + 1):
            u = series_units(top) + 4 * nr
            if best is not None and u > best[0][0]:
                break
            if err(top, nr) <= target:
                deg = next(d for d in range(bot + 1, top + 1) if d == top or err(d, nr) <= target)
                key = (u, deg + 3 * nr)
                if best is None or key < best[0]:
                    best = (key, deg, nr, seeds[deg], err(deg, nr))
                break
    if best is None:
        raise RuntimeError(f"no chain up to degree {DEG_STEPS[-1]} meets {target} on [{lo:.3g}, {hi:.3g}]")
    return best


def smoothstep_cheb(m, k):
    """S(h) = h^m sum_{j<k} C(m+j-1, j) (1-h)^j (S(0) = 0, S(1) = 1, flat to orders m and k there) as a Chebyshev series
    in y = 2 h - 1, degree m + k - 1 (exact)."""
    from numpy.polynomial import chebyshev as C
    def S(y):
        h = 0.5 * (y + 1.0)
        return h ** m * sum(math.comb(m + j - 1, j) * (1.0 - h) ** j for j in range(k))
    return [float(v) for v in C.chebinterpolate(S, m + k - 1)]


def fit_relu(degs, eps_bits, margin, polish=None):
    """polish (m, k): the step s(x) = S(h(x)) (smoothstep_cheb on the composite's output): its ripple flattened to
    ~ripple^min(m, k), none subtracted."""
    from perseus.calibrate.approximations.relu import fit_composite_sign, sign_half
    eps = 2.0 ** -eps_bits
    stages = fit_composite_sign(degs, eps)
    t = np.concatenate([np.linspace(-1, -eps, 20001), np.linspace(eps, 1, 20001)])
    h = sign_half(stages, t)
    ripple = float(max(np.abs(h[t < 0]).max(), np.abs(h[t > 0] - 1).max()))
    out = {"degs": list(degs), "eps": eps, "margin": margin, "ripple": ripple,
           "stages": [[[float(c) for c in coef], float(hh)] for coef, hh in stages], "sites": {}}
    if polish:
        out["polish"] = [int(polish[0]), int(polish[1])]
        out["polish_cheb"] = smoothstep_cheb(*polish)
    return out


def fit_inv_sqrt(lo, hi, align=False, target=1e-6, safety=2.0):
    """z in [lo, hi] (data); c puts c^2 z near [0, 1]."""
    c = 1.0 / math.sqrt(hi * safety)
    blo, bhi = c * c * lo / safety, c * c * hi * safety
    (_d, _), deg, nr, coef, err = _fit_site(blo, bhi, c, target, align)
    return {"c": c, "lo": blo, "hi": bhi, "cheb": [float(v) for v in coef], "nr": int(nr), "fit_err": float(err)}


def fit_recip(lo, hi, target=1e-6, max_iters=40):
    from perseus.calibrate.numerics import chebyshev_gs_init
    a, b = chebyshev_gs_init(lo, hi)
    D = np.geomspace(lo, hi, 4001)
    for it in range(1, max_iters + 1):
        r = goldschmidt(np, D, a, b, it)
        if np.max(np.abs(r * D - 1)) <= target:
            break
    return {"lo": lo, "hi": hi, "alpha": float(a), "beta": float(b), "iters": it,
            "err": float(np.max(np.abs(r * D - 1)))}


def fit_recip_cgs(lo, hi, target=1e-6):
    """1 / x on [lo, hi] by the Chebyshev-scaled Goldschmidt recursion (the shipped SM_CHEB_GS: impl.smcheb,
    poly.goldschmidt_recip with cheb=): k levels for the residual 1 / T_{2^k}(z0) <= target, ~log2(7 sqrt(hi / lo))
    instead of plain Goldschmidt's ~log2(hi / lo)."""
    from perseus.impl import smcheb
    k = smcheb.k_for(lo, hi, target)
    a, b = smcheb.cheb_seed(lo, hi)
    kap, k0, mu = smcheb.step_consts(smcheb.z0_of(lo, hi), k)
    return {"lo": lo, "hi": hi, "cgs": {"alpha": a * k0, "beta": b * k0, "k": int(k), "kap": [float(v) for v in kap],
                                        "mu": float(mu)}, "err": float(target)}


def fit_recip_cheb(lo, hi, target=1e-7, max_deg=63, max_nr=4):
    """1 / x on [lo, hi]: a Chebyshev seed then Newton y <- y (2 - x y), the shallowest (depth) pair meeting `target`
    relative error; None when the band is too wide for a seed (Goldschmidt then)."""
    t = np.cos(np.pi * (np.arange(512) + 0.5) / 512)
    x = (t + 1) / 2 * (hi - lo) + lo
    xs = np.geomspace(lo, hi, 4001)
    ts = (2 * xs - lo - hi) / (hi - lo)
    best = None
    for deg in (6, 14, 28, 60):                     # the series_units breakpoints: the most series per level
        if deg > max_deg:
            break
        c = np.polynomial.chebyshev.chebfit(t, 1.0 / x, deg, w=x)          # relative weighting
        y = np.polynomial.chebyshev.chebval(ts, c)
        for nr in range(max_nr + 1):
            if nr:
                y = y * (2.0 - xs * y)
            err = float(np.abs(y * xs - 1).max())
            if err <= target:
                d = series_units(deg) + 4 * nr
                if best is None or d < best[0]:
                    best = (d, deg, nr, c, err)
                break
    if best is None:
        return None
    d, deg, nr, c, err = best
    return {"lo": lo, "hi": hi, "cheb": [float(v) for v in c], "nr": nr, "depth": d, "err": err}


def softmax_recips(out, site, band0, band, rounds, loose=None, last=1e-5, cgs=False):
    """A softmax's reciprocals sum0 .. sum<rounds> (band0: the exp sum's band, band: the later rounds' sum of p^2).
    With `loose` (the shipped smcheb design): every one but the last to that relative error -- its error is one scale
    per row that the next round's p^2 / sum p^2 cancels -- each band widened by the previous error's square, the last
    to `last`. Without: every one to fit_recip_cheb's default target."""
    eps = 0.0
    for i in range(rounds + 1):
        lo, hi = band0 if i == 0 else band
        lo, hi = lo / (1 + eps) ** 2, hi * (1 + eps) ** 2
        tgt = None if loose is None else (last if i == rounds else loose)
        kw = {} if tgt is None else {"target": tgt}
        fit = fit_recip_cheb(lo, hi, **kw)
        if cgs:                                   # the shallower of the seed + Newton and the scaled recursion
            g = fit_recip_cgs(lo, hi, tgt or 1e-7)
            if fit is None or 2 * (g["cgs"]["k"] + 1) < series_units(len(fit["cheb"]) - 1) + 4 * fit["nr"]:
                fit = g
        out[f"{site}.sum{i}"] = fit or fit_recip(lo, hi, **kw)
        eps = 0.0 if tgt is None else tgt


def fit_exp(lo, hi, c, rounds, target=1e-9, max_deg=63):
    """exp((x / 2 - c) 2^-r) on x in [2 lo, 2 hi]."""
    a, b = 2.0 * lo, 2.0 * hi
    t = np.cos(np.pi * (np.arange(512) + 0.5) / 512)
    x = (t + 1) / 2 * (b - a) + a
    f = np.exp((x / 2 - c) / 2 ** rounds)
    for deg in [d for d in (6, 14, 28, 60) if d <= max_deg] + [max_deg]:   # breakpoints: same levels, more series
        coef = np.polynomial.chebyshev.chebfit(t, f, deg)
        xs = np.linspace(a, b, 4001)
        ex = np.exp((xs / 2 - c) / 2 ** rounds)
        err = float(np.max(np.abs(np.polynomial.chebyshev.chebval((2 * xs - a - b) / (b - a), coef) / ex - 1)))
        if err <= target:
            break
    return {"a": a, "b": b, "c": c, "rounds": rounds, "cheb": [float(v) for v in coef], "err": err}


def fit_silu_site(gmax, safety=1.5, d1=31, d2=27):
    from perseus.calibrate.thor_to_cheb import convert_site
    from perseus.decoder.calibrate import fit_silu
    s = fit_silu(gmax, safety, d1, d2)
    convert_site(s, "silu")
    return s


def fit_cheb_fn(f, a, b, target=1e-7, max_deg=127, rel=False, align=False):
    """The lowest-degree Chebyshev series of f on [a, b] meeting `target` (absolute, or relative with rel); odd
    degrees only unless `align` (series_units steps at even degrees 6 / 14 / 28 / 60: 29 costs a step more than 28)."""
    t = np.cos(np.pi * (np.arange(1024) + 0.5) / 1024)
    x = (t + 1) / 2 * (b - a) + a
    xs = np.linspace(a, b, 8001)
    fx = f(xs)
    for deg in range(3, max_deg + 1, 1 if align else 2):
        coef = np.polynomial.chebyshev.chebfit(t, f(x), deg)
        e = np.abs(np.polynomial.chebyshev.chebval((2 * xs - a - b) / (b - a), coef) - fx)
        err = float((e / np.maximum(np.abs(fx), 1e-300)).max() if rel else e.max())
        if err <= target:
            break
    return {"a": float(a), "b": float(b), "cheb": [float(v) for v in coef], "err": err}


def fit_gelu_clip(xmax, C=10.0, degs=(15, 15, 15, 27), eps_bits=11):
    """GELU(x) = x Phi(clip(x, -C, C)) with clip(x) = (|x + C| - |x - C|) / 2, |y| = y sgn(y) by the composite sign
    on [-B, B], B = xmax + C: a wide range costs the sign's depth, not a long series. Phi (the tanh GELU's gate) is one
    Chebyshev series on [-C, C]."""
    from perseus.calibrate.approximations.relu import fit_composite_sign
    stages = fit_composite_sign(degs, 2.0 ** -eps_bits)
    phi = fit_cheb_fn(lambda x: 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3))), -C, C, 1e-8)
    return {"C": C, "B": float(xmax + C), "stages": [[[float(c) for c in coef], float(h)] for coef, h in stages],
            "phi": phi}


def fit_ln(lo, hi, absmax, align=False, target=1e-6, safety=2.0, margin=1.25):
    c = 1.0 / (margin * absmax)
    blo, bhi = c * c * lo / safety, c * c * hi * safety
    (_d, _), deg, nr, coef, err = _fit_site(blo, bhi, 1.0, target, align)
    return {"method": "remez", "eps": 1e-6, "center_scale": c, "z0": 0.0, "inv_out_scale": 1.0, "Ncoeffs": [],
            "Dcoeffs": [], "lin_alpha": 0.0, "lin_beta": 0.0, "gs_lo": 0.0, "gs_hi": 1.0, "gs_iters": 0,
            "nr_iters": 0, "cheb_coeffs": [float(v) for v in coef], "cheb_lo": blo, "cheb_hi": bhi,
            "cheb_nr_iters": int(nr), "fit_err": float(err)}
