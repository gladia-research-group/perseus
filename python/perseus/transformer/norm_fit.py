"""The LayerNorms' Chebyshev inverse-sqrt seeds (LN_CHEB) fitted to the inputs a model's calibration collects."""
from __future__ import annotations

import importlib.util

import numpy as np


def _fit_module():
    from perseus._paths import ASSETS
    path = ASSETS / "scripts" / "utils" / "refit_norm_cheb.py"
    spec = importlib.util.spec_from_file_location("refit_norm_cheb", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fit_sites(cfgs, z, zh, safety=2.0, target_err=1e-5, max_deg=31, max_nr=4):
    """Each norm site's LN_CHEB seed (cheb_coeffs on [cheb_lo, cheb_hi] + its Newton count) fitted in place on its
    collected inverse-sqrt inputs z[site] (the band widened by `safety` each side), checked on the held-out zh[site].
    Any model: the caller collects z in the runtime's centred, scaled units (`collect`)."""
    from perseus.impl.config import parse_norm
    from perseus.impl.poly import NumpyOps, eval_chebyshev, inv_sqrt_newton_d2
    fit = _fit_module().fit_site
    ops = NumpyOps()
    for site in sorted(cfgs):
        cfg = parse_norm(cfgs[site])
        lo, hi = float(z[site].min()) / safety, float(z[site].max()) * safety
        (d, _), deg, nr, c, err = fit(lo, hi, cfg.inv_out_scale, target_err, max_deg, max_nr)
        h = zh[site]
        y = inv_sqrt_newton_d2(ops, h, eval_chebyshev(ops, h, c, lo, hi), nr, 1.0 / cfg.inv_out_scale ** 2)
        herr = float(np.max(np.abs(y * np.sqrt(h) / cfg.inv_out_scale - 1)))
        oob = int(((h < lo) | (h > hi)).sum())
        print(f"{site:24s} data [{z[site].min():.3g}, {z[site].max():.3g}] deg {deg:2d} + NR{nr} depth {d:2d} "
              f"err {err:.1e} | holdout err {herr:.1e} out-of-band {oob}/{h.size}", flush=True)
        cfgs[site].update(cheb_coeffs=[float(v) for v in c], cheb_lo=lo, cheb_hi=hi, cheb_nr_iters=nr)
