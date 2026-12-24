"""Calibrate the approximation configs of the decoder port (arch.Arch: Llama, Gemma-2) on teacher-forced text windows.

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python -m perseus.decoder.calibrate \
        --out configs/model/approximation/llama31_8b_n32/configs.json
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m perseus.decoder.calibrate --model gemma2_2b --T 512 \
        --sm-kc-max 512 --out configs/model/approximation/gemma2_2b_n32/configs.json

Per site, from every position but 0 (the BOS prefix runs in plaintext): `norm` (RMSNorm inverse sqrt: centering
scale, band widened by --norm-safety, shallowest Chebyshev seed + Newton count meeting --norm-err; the Arch's norm
sites), the MLP activation (section `silu` or `gelu`: its THOR composite, xmax = --act-safety * max|gate|), `softcap`
(an Arch with an attention soft-cap: cap tanh(s / cap) as an odd Chebyshev series on +-(--cap-safety * max|s|), the
lowest degree meeting --cap-err), `softmax` (the THOR softmax fit on the decode queries' score rows, soft-capped).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from perseus.settings import switch
from . import hf


def _sigmoid_composite(S, d1, d2):
    """_fit_thor_composite (perseus/calibrate/approximations/gelu.py) retargeted at SiLU."""
    from perseus.calibrate.approximations.gelu import _thor_wlsq
    k = np.arange(1, 4001)
    cheb = np.cos((2 * k - 1) * np.pi / (2 * 4000))
    t = np.sort(np.concatenate([cheb, np.linspace(-1.0, 1.0, 4000)]))
    x = S * t
    g = x / 2.0
    T_tgt = np.tanh(g) / 2.0
    ref = x / (1.0 + np.exp(-x))
    wgt = 1.0 + 6.0 * np.exp(-0.5 * (g / 2.5) ** 2)
    smax = np.abs(g).max() ** (1.0 / 3.0)
    best = None
    for s_mono in (np.sign(g) * np.abs(g) ** (1.0 / 3.0) / smax, t):
        for gamma in np.linspace(1.0, 14.0, 27):
            p1 = _thor_wlsq(t, np.tanh(gamma * s_mono), d1, wgt)
            y1 = np.polynomial.polynomial.polyval(t, p1)
            p2 = _thor_wlsq(y1, T_tgt, d2, wgt)
            comp = np.polynomial.polynomial.polyval(y1, p2)
            err = np.abs(x * (comp + 0.5) - ref)
            e = float(err.max())
            if best is None or e < best[0]:
                best = (e, float(np.median(err)), p1, p2)
    return best


def fit_silu(gmax, safety, d1, d2):
    S = float(safety * gmax)
    e_max, e_med, p1, p2 = _sigmoid_composite(S, d1, d2)
    # odd p1 / p2: zero the even coefficients the least squares leaves at ~1e-10
    p1 = np.where(np.arange(len(p1)) % 2 == 1, p1, 0.0)
    p2 = np.where(np.arange(len(p2)) % 2 == 1, p2, 0.0)
    return {"method": "thor_composite", "xmax": S, "thor_p1": p1.tolist(), "thor_p2": p2.tolist(),
            "fit_err_max": e_max, "fit_err_med": e_med, "data_max": float(gmax)}


def fit_gelu(gmax, safety, d1, d2):
    """The tanh GELU's THOR composite (perseus/calibrate/approximations/gelu.py, GPT-2's) at xmax = safety * gmax."""
    from perseus.calibrate.approximations.gelu import _fit_thor_composite
    S = float(safety * gmax)
    p1, p2, e_max, e_med = _fit_thor_composite(S, d1, d2)
    p1 = np.where(np.arange(len(p1)) % 2 == 1, p1, 0.0)
    p2 = np.where(np.arange(len(p2)) % 2 == 1, p2, 0.0)
    return {"method": "thor_composite", "xmax": S, "thor_p1": list(map(float, p1)), "thor_p2": list(map(float, p2)),
            "fit_err_max": float(e_max), "fit_err_med": float(e_med), "data_max": float(gmax)}


ACT_FITS = {"silu": fit_silu, "gelu_tanh": fit_gelu}


def fit_act(job):
    """One layer's activation: (kind, site, largest |input|, safety, d1, d2) -> its section, in the Chebyshev basis the
    kernel evaluates: the power basis' coefficients reach ~1e8 on wide ranges (xmax ~50) and CKKS noise through them
    destroys the output."""
    from perseus.calibrate.thor_to_cheb import convert_site
    kind, site, gmax, safety, d1, d2 = job
    s = ACT_FITS[kind](gmax, safety, d1, d2)
    convert_site(s, site)
    return s


def fit_softcap(cap, smax, safety, err, max_deg=63):
    """cap tanh(s / cap) on [-m, m], m = safety * smax: the lowest odd Chebyshev degree whose max error on a dense grid is
    at most `err` (absolute, in score units), even coefficients zeroed (the function is odd)."""
    from numpy.polynomial import chebyshev as C
    m = float(safety * smax)
    f = lambda t: cap * np.tanh(m * t / cap)
    t = np.linspace(-1.0, 1.0, 20001)
    for deg in range(3, max_deg + 1, 2):
        c = C.chebinterpolate(f, deg)
        c[0::2] = 0.0
        e = float(np.abs(C.chebval(t, c) - f(t)).max())
        if e <= err:
            break
    return {"cap": float(cap), "lo": -m, "hi": m, "coeffs": [float(v) for v in c], "degree": deg, "fit_err": e,
            "data_max": float(smax)}


def fit_norm(ms, absmax, eps, a):
    """ms, absmax: per-token mean(x^2) and max|x| over positions >= 1."""
    import sys
    from perseus._paths import ASSETS
    sys.path.insert(0, str(ASSETS / "scripts" / "utils"))
    from refit_norm_cheb import fit_site
    c = a.center_target / float(absmax.max() * a.norm_absmax_margin)
    c2 = c * c
    z = c2 * (ms + eps)
    lo, hi = float(z.min()) / a.norm_safety, float(z.max()) * a.norm_safety
    ios = a.inv_y_max * math.sqrt(lo)
    # max_nr: a private token with massive activations (Granite-3.3-8B: some " the" in layers 3 to 5) widens the band to ~1e4
    (d, _), deg, nr, coef, err = fit_site(lo, hi, ios, a.norm_err, 31, max_nr=8)
    return {"method": "remez", "kind": "rmsnorm", "eps": eps, "z0": 0.0, "center_scale": c,
            "inv_out_scale": ios, "Ncoeffs": [], "Dcoeffs": [], "lin_alpha": 0.0, "lin_beta": 0.0,
            "gs_lo": 0.0, "gs_hi": 1.0, "gs_iters": 0, "nr_iters": 0,
            "cheb_coeffs": [float(v) for v in coef], "cheb_lo": lo, "cheb_hi": hi, "cheb_nr_iters": nr,
            "fit_err": err, "depth": d, "data_lo": float(z.min()), "data_hi": float(z.max())}


def _gs_iters(lo, hi, alpha, beta, target, max_iters):
    """The Goldschmidt count (goldschmidt_inv_ndf) whose worst relative error on [lo, hi] meets
    `target` from the seed F0 = alpha - beta D."""
    from perseus.impl.poly import goldschmidt_inv_ndf
    from perseus.impl.ops import NumpyOps
    D = np.geomspace(lo, hi, 2001)
    for it in range(1, max_iters + 1):
        y = goldschmidt_inv_ndf(NumpyOps(), np.ones_like(D), D, alpha - beta * D, it)
        if np.max(np.abs(y * D - 1)) <= target:
            return it
    return max_iters


def fit_softmax_llama(rows, row_q, T, knobs, safety=2.0, target=1e-5, max_iters=24, kc_max=256):
    """The THOR softmax with every division sized on the data. perseus.calibrate's fit gives the
    clip range, the squaring split and the exp series; its division seeds assume GPT-2's flat
    attention (the per-kc refine shrink, a fixed count), which Llama's attention-sink heads break:
    their first denominators span ~e^(M/d2) and the refine sums sum p^2 do not shrink with kc. Here
    each stage runs the mirror (ref.softmax_ref's arithmetic) on the calibration rows and seeds its
    Goldschmidt on [lo, hi]: lo the smallest measured denominator / `safety`, hi a BOUND, not a
    measurement (a denominator past hi makes the linear seed's D F0 leave (0, 2) and the iteration
    diverge; one below lo only converges slower): the first sum is at most the exp at clip_hi,
    a refine sum 0.5 sqrt(kc) sum p^2 at most 0.5 sqrt(kc_max). The count is the shallowest meeting
    `target` on the band; each stage's actual output feeds the next. The per-kc refine scaling is
    pinned to 1."""
    import torch
    from perseus.calibrate.approximations.softmax import fit_softmax
    from perseus.calibrate.numerics import chebyshev_gs_init
    from perseus.impl.config import parse_softmax
    from perseus.impl.ops import NumpyOps
    from perseus.impl.poly import eval_chebyshev, goldschmidt_inv_ndf
    j = fit_softmax(torch.as_tensor(rows), torch.as_tensor(row_q), T, knobs)
    cfg = parse_softmax(j)
    ops = NumpyOps()
    s = np.asarray(rows, dtype=np.float64)
    valid = np.arange(T)[None, :] <= np.asarray(row_q)[:, None]
    kc = valid.sum(-1, keepdims=True).astype(np.float64)
    mean = (cfg.clip_hi + cfg.clip_lo) / 2.0
    sf = 2.0 ** (-cfg.log2delta1 - cfg.log2delta2)
    z = eval_chebyshev(ops, s - mean, cfg.cheb_coeffs, cfg.cheb_a / sf, cfg.cheb_b / sf)
    for _ in range(cfg.log2delta1):
        z = z * z
    z = np.where(valid, z / kc, 0.0)
    seeds, iters, bands = [], [], []
    for k in range(cfg.log2delta2 + 1):
        if k:
            y = 2.0 * y
            z = (y * y) * (0.5 * np.sqrt(kc) * 0.25)
        tot = z.sum(-1, keepdims=True)
        lo = float(tot.min()) / safety
        if not lo > np.finfo(np.float32).tiny:
            # some row's exponentials all vanish: the scores' common level moves by more than the clip range holds
            # (Qwen2.5: a head whose biases put its scores at +-1500). tune's `centre` step must take key 0's score off
            return {"needs_centre": f"scores in [{cfg.clip_lo:.4g}, {cfg.clip_hi:.4g}]"}
        hi = math.exp((cfg.clip_hi - mean) * sf * 2 ** cfg.log2delta1) if k == 0 else 0.5 * math.sqrt(kc_max)
        hi = max(hi, float(tot.max())) * 1.05
        a, b = chebyshev_gs_init(lo, hi)
        n = _gs_iters(lo, hi, a, b, target, max_iters)
        y = goldschmidt_inv_ndf(ops, z, tot, a - b * tot, n)
        seeds.append((float(a), float(b))); iters.append(n); bands.append((lo, hi))
    j.update(init_alpha=seeds[0][0], init_beta=seeds[0][1], gs_iters_scaled=iters[0], gs_iters_first=iters[0],
             refine_alpha=[a for a, _ in seeds[1:]], refine_beta=[b for _, b in seeds[1:]],
             per_step_refine_iters=iters[1:], gs_iters_refine_scaled=max(iters[1:], default=0),
             sm_kc_r=[1.0] * cfg.log2delta2, den_bands=bands, kc_max=kc_max)
    return j


def softmax_knobs():
    from omegaconf import OmegaConf
    from perseus._paths import PKG
    p = PKG / "configs" / "approximation" / "gpt2.yaml"
    return OmegaConf.load(p).softmax


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None, help="arch.MODELS alias or HF name (default: hf.NAME)")
    ap.add_argument("--tokens", default=None, help="token windows .npy (default: hf.text_windows)")
    ap.add_argument("--nseq", type=int, default=40)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--center-target", type=float, default=12.0)
    ap.add_argument("--norm-absmax-margin", type=float, default=1.25)
    ap.add_argument("--inv-y-max", type=float, default=3.0)
    ap.add_argument("--norm-safety", type=float, default=2.0)
    ap.add_argument("--norm-err", type=float, default=1e-5)
    ap.add_argument("--act-safety", "--silu-safety", type=float, default=1.5)
    ap.add_argument("--act-d1", "--silu-d1", type=int, default=31)
    ap.add_argument("--act-d2", "--silu-d2", type=int, default=27)
    ap.add_argument("--cap-safety", type=float, default=1.5, help="the soft-cap series' range over max |score|")
    ap.add_argument("--cap-err", type=float, default=1e-4, help="the soft-cap series' max error (score units)")
    ap.add_argument("--sm-safety", type=float, default=2.0, help="softmax denominator band widening")
    ap.add_argument("--sm-err", type=float, default=1e-5, help="softmax per-division relative error")
    ap.add_argument("--jobs", type=int, default=8, help="activation fits at a time")
    ap.add_argument("--device", default="cuda", help="where the fp32 model runs (cpu when the GPU is busy)")
    ap.add_argument("--rotate", type=int, default=None, metavar="SEED",
                    help="rotate the residual stream by the seeded randomized Hadamard (weights.residual_rotation)")
    ap.add_argument("--sm-kc-max", type=int, default=256, help="longest cache the softmax seeds cover")
    ap.add_argument("--first", type=int, default=1, help="first position the statistics read (an encoder after a "
                    "public prefix of P tokens: P; --tokens then ragged windows prefix + prompt)")
    ap.add_argument("--sm-margin", type=float, default=0.3, help="clip range margin (fraction of the span)")
    ap.add_argument("--sm-rows", type=int, default=16384, help="score rows sampled per layer")
    a = ap.parse_args(argv)
    hf.select(a.model)

    import torch
    torch.set_num_threads(int(switch("OMP_NUM_THREADS", "16")))
    toks = np.load(a.tokens, allow_pickle=True) if a.tokens else hf.text_windows(a.nseq, a.T)   # ragged: an object array
    ragged = toks.dtype == object
    toks = [np.asarray(x, dtype=np.int64) for x in toks[:a.nseq]] if ragged else toks[:a.nseq, :a.T]
    T_max = max(len(x) for x in toks) if ragged else int(toks.shape[1])
    model = hf.load_model(device=a.device)
    cfg = model.config
    ar = hf.arch()
    L = cfg.num_hidden_layers
    rot = None
    if a.rotate is not None:
        from .weights import residual_rotation
        rot = residual_rotation(cfg.hidden_size, a.rotate)
    st = hf.collect_sites(model, toks, rows_per_layer=a.sm_rows, rot=rot, first=a.first)   # per site: (seq, pos >= first)

    act = ar.act_step                       # the activation's configs.json section (silu, gelu)
    out = {"model": {"name": hf.NAME, "family": ar.family, "n_layers": L, "n_embd": cfg.hidden_size,
                     "n_head": cfg.num_attention_heads, "n_kv_head": cfg.num_key_value_heads, "head_dim": ar.head_dim,
                     "n_inner": cfg.intermediate_size, "vocab": cfg.vocab_size,
                     # the rotary frequencies as HF computes them (llama3 scaling included)
                     "rope_inv_freq": model.model.rotary_emb.inv_freq.double().cpu().tolist(),
                     "rms_norm_eps": cfg.rms_norm_eps, "attn_softcap": ar.attn_softcap,
                     "final_softcap": ar.final_softcap, "residual_rotation": a.rotate},
           "norm": {}, act: {}, **({"softcap": {}} if ar.attn_softcap else {}), "softmax": {},
           "meta": {"calib_windows": len(toks), "T": T_max, "args": vars(a)}}
    eps = float(cfg.rms_norm_eps)
    for name in hf.norm_sites(L):
        out["norm"][name] = fit_norm(st[name + ".ms"], st[name + ".absmax"], eps, a)
        n = out["norm"][name]
        print(f"[norm] {name:12s} c={n['center_scale']:.3g} band [{n['cheb_lo']:.3g},{n['cheb_hi']:.3g}] "
              f"ios={n['inv_out_scale']:.3g} depth={n['depth']} err={n['fit_err']:.1e}", flush=True)
    # the layers' fits are independent and take seconds each
    with ProcessPoolExecutor(min(L, a.jobs), mp_context=multiprocessing.get_context("spawn")) as ex:
        for b, s in enumerate(ex.map(fit_act, [(ar.act, f"layers.{b}.mlp.act", float(st[f"layers.{b}.gate.absmax"].max()),
                                                a.act_safety, a.act_d1, a.act_d2) for b in range(L)])):
            out[act][f"layers.{b}.mlp.act"] = s
            print(f"[{act}] {b:2d} xmax={s['xmax']:.3g} err max={s['fit_err_max']:.2e} med={s['fit_err_med']:.2e}", flush=True)
    for b in range(L if ar.attn_softcap else 0):
        c = fit_softcap(ar.attn_softcap, float(st[f"layers.{b}.logit.absmax"].max()), a.cap_safety, a.cap_err)
        out["softcap"][f"layers.{b}.attn"] = c
        print(f"[softcap] {b:2d} range +-{c['hi']:.3g} degree {c['degree']} err {c['fit_err']:.1e}", flush=True)
    knobs = softmax_knobs()
    knobs.range_margin = a.sm_margin
    # every query of the window: gpt2.yaml's decode_window (160) would fit the clip range on queries < 160 only,
    # so windows past 160 tokens left their later positions' scores outside it
    knobs.decode_window = None
    for b in range(L):
        rows, row_q = st[f"layers.{b}.scores"]
        sm = fit_softmax_llama(rows, row_q, T_max, knobs, a.sm_safety, a.sm_err, kc_max=a.sm_kc_max)
        out["softmax"][f"layers.{b}.attn"] = sm
        if "needs_centre" in sm:
            print(f"[softmax] {b:2d} {sm['needs_centre']}: only centred on key 0 (tune)", flush=True)
            continue
        print(f"[softmax] {b:2d} clip [{sm['clip_lo']:.3g},{sm['clip_hi']:.3g}] d1={sm['delta1']} d2={sm['delta2']} "
              f"gs={sm['gs_iters_scaled']} refine={sm['per_step_refine_iters']}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[write] {a.out}")


if __name__ == "__main__":
    main()
