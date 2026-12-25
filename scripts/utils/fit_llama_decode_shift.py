"""Fit the Llama decode's shifted softmax (SoftmaxCfg.shift_vec / shift_quad / shift_bias / shift_lnkc) to text.

A softmax does not change when a head's whole row of scores moves. Per layer and head the rows' log-sum-exp is fitted by

    q.a + sum_j w_j (q_j^2 + q_(j+64)^2) + g ln kc + b        (q: the rotated query / sqrt(d_head), kc: the keys)

so that the exp of the shifted scores needs one reciprocal and no refine round. The extremes set the band, and only they: a row
sum past its top makes the reciprocal diverge (the residual is a Chebyshev polynomial of degree 2^steps), one below its bottom
converges less (6 % short at half a nat, 21 % at one).

  fit <base.json> <seen.npy> <out.npz>       on a GPU when there is one, one pass over the text a stage:
      1  3/5 of the documents: random rows and the extremes under the base's fit -> fits in p-norms P;
      2  the other documents: the extremes under each of them; every head keeps the p of the least range on all rows -> refitted;
      3  all documents: every row's distance to the final fit -> per document and head its extremes (out.npz)
  measure <out.npz> <ids.npy> <out2.npz>     stage 3 on other documents
  build <base.json> <out.npz> <out.json> [out2.npz ...]     (seconds) the config: every head's highest row of the given files under its
                                             layer's top by SHIFT_SHARE (one number, or one a layer) of what the band of the STEPS steps leaves that head
HALF_FIRST=1: the same for two divisions (SoftmaxCfg.half_first), whose band is about 2 ln sum e^(s / 2)
  check <cfg.json> <ids.npy> <first> <n>     the room every row leaves at both ends of its (first) band, for any config
"""
import json
import math
import os
import sys

import numpy as np
import torch

from perseus.impl import smcheb

T, H, DH = 512, 32, 128
DEV = "cuda" if torch.cuda.is_available() else "cpu"
P, LAM, RAND, EXT = (4, 8, 16, 32), 1e-3, 6, 4
TGT, TOP, DEG, SHARE, LEAST = 1e-3, 1.5, 8, 0.6, 3.0
HALF = int(os.environ.get("HALF_FIRST", "0"))       # SoftmaxCfg.half_first: steps of both divisions, the first one's residual, half_mu, recip_mu
CAP = 14.0 if HALF else 9.0                         # the most room worth giving a head: the noise under a deep row
STEPS, TGT1, MU1, MU = ([int(k) for k in os.environ.get("HALF_STEPS", "10,8").split(",")], 0.3, 1 / 64, 1 / 16) if HALF else ([13], TGT, 1.0, 1 / 16)


def feats(q, lk):
    return torch.cat([q, q[..., :DH // 2] ** 2 + q[..., DH // 2:] ** 2, lk[..., None], torch.ones_like(lk)[..., None]], -1)


def coefs(s):
    col = lambda k, n: torch.tensor(s[k], dtype=torch.float32).view(H, n)
    return torch.cat([col("shift_vec", DH), col("shift_quad", DH // 2), col("shift_lnkc", 1), col("shift_bias", 1)], 1)


def pnorm_fits(x, y):
    """The heads' fits (H, F) in every norm of P, by Newton steps on the p-norm from one p to the next. x (H, n, F), y (H, n)."""
    sd = x[..., :-1].std(1, keepdim=True).clamp(min=1e-9)
    x = torch.cat([x[..., :-1] / sd, x[..., -1:]], -1)
    reg = torch.eye(x.shape[-1], dtype=x.dtype, device=x.device)
    reg[-1, -1] = 0

    def solve(w):
        xw = x * w[..., None]
        A = xw.transpose(1, 2) @ x
        return torch.linalg.solve(A + LAM * A.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * reg, (xw * y[..., None]).sum(1))
    b, out, p = solve(torch.ones_like(y)), [], 2.0
    while p < P[-1]:
        p *= 2 ** 0.5
        for _ in range(5 if p < P[-1] - 0.1 else 10):
            r = (y - (x @ b[..., None])[..., 0]).abs()
            w = (r / r.amax(1, keepdim=True) + 1e-4) ** (p - 2)
            b = b + (solve(w) - b) / (p - 1)
        if any(abs(p - q) < 0.1 for q in P):
            c = b.clone()
            c[:, :-1] /= sd[:, 0]
            out.append(c)
    return torch.stack(out)


def exp_series(W, d1, deg=DEG, deep=11.0):
    """Chebyshev series p with p(s / 2^d1)^(2^d1) = e^s on s in [-W, 0]: relatively accurate where e^s counts in a
    row up to `deep` nats under the top, small below."""
    n, h = 2 ** d1, W / 2 ** d1 / 2
    x = h * np.cos(np.linspace(0, np.pi, 4001))
    s, small = (x - h) * n, math.exp(-deep) * 3e-3
    f = np.exp(s / n)
    w = 1 / np.minimum(np.maximum(np.exp(s), small) / n / np.maximum(f, 1e-9) ** (n - 1), 2 * small ** (1 / n))
    V, ww = np.polynomial.chebyshev.chebvander(x / h, deg), np.ones_like(x)
    for _ in range(60):
        c = np.linalg.lstsq(V * (w * ww)[:, None], f * w * ww, rcond=None)[0]
        r = np.abs(V @ c - f) * w
        ww *= np.sqrt(r / r.max() + 1e-3)
        ww /= ww.max()
    return c, h


def model():
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B", dtype=torch.float32, attn_implementation="eager").eval().to(DEV)


def walk(m, ids, visit):
    """visit(layer, document, q (H, T, DH), scores (H, T, T) with -inf past the diagonal) over the exact model."""
    from transformers.models.llama import modeling_llama as ml
    plain, past, doc = ml.eager_attention_forward, ~torch.tril(torch.ones(T, T, dtype=torch.bool, device=DEV)), 0

    def hook(mod, query, key, value, attention_mask, scaling, **kw):
        q = query[0] * scaling
        visit(mod.layer_idx, doc, q, (q @ ml.repeat_kv(key, mod.num_key_value_groups)[0].transpose(1, 2)).masked_fill(past, -math.inf))
        return plain(mod, query, key, value, attention_mask, scaling, **kw)
    ml.eager_attention_forward = hook
    with torch.no_grad():
        for doc, x in enumerate(ids):
            m.model(torch.as_tensor(np.asarray(x)[None], device=DEV))
    ml.eager_attention_forward = plain


LK = torch.log(torch.arange(1, T + 1, dtype=torch.float32)).expand(H, T).to(DEV)


def lse(s, half=None):
    """What the first division's band is about: ln sum e^s, or 2 ln sum e^(s / 2) with HALF_FIRST=1 (SoftmaxCfg.half_first)."""
    return 2 * torch.logsumexp(s / 2, -1) if (HALF if half is None else half) else torch.logsumexp(s, -1)


def errors(q, L, b):
    """log-sum-exp minus its fits b (P, H, F), every position but the first: (P, H, T - 1)."""
    return (L - torch.einsum("htf,phf->pht", feats(q, LK), b))[..., 1:]


def rows(m, ids, b):
    """[layer] (q, L, ln kc) of random rows and of the extremes under every fit b[l] (P, H, F), on the host."""
    k = RAND + 2 * EXT * b.shape[1]
    Q, R = torch.zeros(32, H, len(ids), k, DH), torch.zeros(32, H, len(ids), k, 2)
    h = torch.arange(H, device=DEV)[:, None]

    def visit(l, d, q, s):
        L = lse(s)
        e = errors(q, L, b[l])
        i = 1 + torch.cat([torch.rand(H, T - 1, device=DEV).topk(RAND, -1).indices,
                           *(e.topk(EXT, -1, largest=t).indices.transpose(0, 1).flatten(1) for t in (True, False))], -1)
        Q[l, :, d], R[l, :, d] = q[h, i].cpu(), torch.stack([L[h, i], LK[h, i]], -1).cpu()
    walk(m, ids, visit)
    return Q.flatten(2, 3), R.flatten(2, 3)


def load(r, l):
    """Layer l of the row sets r: features and log-sum-exp in float64."""
    q = torch.cat([x[0][l] for x in r], 1).to(DEV).double()
    L, lk = torch.cat([x[1][l] for x in r], 1).to(DEV).double().unbind(-1)
    return feats(q, lk), L


def spans(m, ids, b):
    """Per layer, head and document: the most and the least of log-sum-exp minus the fit b (32, H, F), the least score minus the fit."""
    E = np.zeros((32, H, len(ids), 3), np.float32)

    def visit(l, d, q, s):
        f = torch.einsum("htf,hf->ht", feats(q, LK), b[l])
        e = (lse(s) - f)[:, 1:]
        low = (torch.where(torch.isinf(s), math.inf, s).amin(-1) - f)[:, 1:]
        E[l, :, d] = torch.stack([e.amax(1), e.amin(1), low.amin(1)], -1).cpu().numpy()
    walk(m, ids, visit)
    return E


def fit(base, ids, out):
    c, ids, m = json.load(open(base))["softmax"], np.load(ids), model()
    torch.manual_seed(0)
    cut = len(ids) * 3 // 5
    b0 = torch.stack([coefs(c[f"layers.{l}.attn"])[None] for l in range(32)]).to(DEV)
    r = [rows(m, ids[:cut], b0)]
    print("rows 1", flush=True)
    b = torch.stack([pnorm_fits(*load(r, l)) for l in range(32)]).float()
    print("fits 1", flush=True)
    r.append(rows(m, ids[cut:], b))
    print("rows 2", flush=True)
    last = []
    for l in range(32):
        x, L = load(r, l)
        e = L - torch.einsum("htf,phf->pht", x, b[l].double())
        best = (e.amax(-1) - e.amin(-1)).argmin(0)
        new = pnorm_fits(x, L)[best, torch.arange(H)]
        rng = L - (x @ new[..., None])[..., 0]
        rng = rng.amax(-1) - rng.amin(-1)
        print(f"L{l:2d} p {[P[i] for i in best.tolist()]} widest heads {[(int(i), round(float(rng[i]), 1)) for i in rng.topk(4).indices]}", flush=True)
        last.append(new.float())
        del x, L, e
    b = torch.stack(last)
    del r
    np.savez(out, b=b.cpu().numpy(), E=spans(m, ids, b))


def measure(fitted, ids, out):
    np.savez(out, E=spans(model(), np.load(ids), torch.as_tensor(np.load(fitted)["b"]).to(DEV)))


def build(base, fitted, out, *more):
    cfg, z = json.load(open(base)), np.load(fitted)
    b, E = z["b"].astype(np.float64), np.concatenate([z["E"], *(np.load(f)["E"] for f in more)], 2).astype(np.float64)
    r5 = lambda v, n=5: [float(f"%.{n}g" % x) for x in np.asarray(v).ravel().tolist()]
    share = [float(v) for v in os.environ.get("SHIFT_SHARE", str(SHARE)).split(",")]
    share, width = share * (32 // len(share)), 6.0
    while smcheb.resid(1.0, math.exp(width + 0.05), STEPS[0]) <= TGT1:
        width += 0.05                                               # the band the plan's steps reach
    width *= 1 + HALF
    lo = TOP - width
    for l in range(32):
        top, low = E[l, ..., 0].max(1), E[l, ..., 1].min(1)         # each head's highest and lowest row
        most = width - (top - np.quantile(E[l, ..., 1], 0.01, 1))   # the most that keeps 99 % of the documents over the bottom
        over = np.clip(share[l] * (width - (top - low)), np.minimum(LEAST, most), CAP)      # what the band leaves the head: SHARE of it over its rows
        up = TOP - over
        slo = float((E[l, ..., 2].min(1) - top + up).min())         # the lowest shifted score
        clo = slo - 0.1 * (TOP - slo) - 1.0
        s = cfg["softmax"][f"layers.{l}.attn"]
        d1 = int(s["n_squarings"]) if s.get("shift_vec") else 3 if TOP - clo <= 68 else 4      # a shifted base: its plan's squarings
        deg = DEG
        if HALF:                                                    # the same depth, 1e-4 on the lowest rows too
            d1, deg = d1 - 1, 15
        c, h = exp_series(TOP - clo, d1, deg, TOP - lo if HALF else 11.0)
        c, mid = c * math.exp(TOP / 2 ** d1), 0.5 * (TOP + clo)
        band = (math.exp(0.5 * (lo + math.log(2))), math.exp(0.5 * (TOP + math.log(2)))) if HALF else (math.exp(lo), math.exp(TOP))
        a0, b0 = smcheb.cheb_seed(*band)
        for key in ("ref_keys", "gs_num", "gs_num_refresh", "gs_num_first", "note"):
            s.pop(key, None)
        s.update(mid_x=mid, input_scale=float(2 ** d1), squeeze_bound=0.5 * (TOP - clo), clip_lo=clo, clip_hi=TOP, n_squarings=d1,
                 refinement_iters=0, cheb_coeffs=c.tolist(), cheb_a=-h, cheb_b=h, init_alpha=a0, init_beta=b0, refine_alpha=[],
                 refine_beta=[], gs_iters_scaled=STEPS[0], gs_iters_first=STEPS[0], gs_iters_refine_scaled=0, per_step_refine_iters=[], sm_kc_r=[],
                 recip_iters_cheb=STEPS, recip_targets=[TGT1, TGT] if HALF else [TGT], half_first=HALF, half_mu=MU1, delta0=2 * h, delta1=2 ** d1, delta2=1, ref_window=T, exp_mask_fold=2,
                 poly_coeffs=np.polynomial.chebyshev.cheb2poly(c).tolist(), den_bands=[list(band)], probs_refresh=0, recip_mu=MU,
                 shift_vec=r5(b[l, :, :DH]), shift_quad=r5(b[l, :, DH:-2], 4), shift_lnkc=r5(b[l, :, -2], 6),
                 shift_bias=r5(b[l, :, -1] + top - up, 6))
        print(f"L{l:2d} widest head {(top - low).max():.1f} nats, room over the rows {over.min():.1f} .. {over.max():.1f}, under them "
              f"{(width - (top - low) - over).min():.1f}, 2^{d1} squarings over {TOP - clo:.0f} nats", flush=True)
    json.dump(cfg, open(out, "w"), separators=(",", ":"))


def check(cfg, ids, first, n):
    s = json.load(open(cfg))["softmax"]
    s = [s[f"layers.{l}.attn"] for l in range(32)]
    b, room, floor = [coefs(x).to(DEV) if x.get("shift_vec") else None for x in s], np.full(32, 99.0), np.full(32, 99.0)
    over, band = set(), [[math.log(v) for v in smcheb.band_from_seed(x["init_alpha"], x["init_beta"])] for x in s]

    band = [[2 * v - math.log(2) for v in r] if x.get("half_first") else r for r, x in zip(band, s)]

    def visit(l, d, q, sc):
        if b[l] is None:        # the first reciprocal of an unshifted config: the mean of its exp series
            x, n = s[l], 2 ** s[l]["n_squarings"]
            t = sc.double() - (sc[..., :1] if x.get("ref_keys") else 0) - 0.5 * (x["clip_hi"] + x["clip_lo"])
            y = (2 * t.clamp(min=x["clip_lo"] - x["clip_hi"]) / (n * 2 ** x["refinement_iters"]) - x["cheb_a"] - x["cheb_b"]) / (x["cheb_b"] - x["cheb_a"])
            z = sum(c * torch.special.chebyshev_polynomial_t(y, k) for k, c in enumerate(x["cheb_coeffs"])) ** n
            e = (torch.log(torch.where(torch.isinf(sc), 0.0, z).sum(-1)) - LK)[:, 1:]
        else:
            e = (lse(sc, s[l].get("half_first")) - (feats(q, LK) * b[l][:, None]).sum(-1))[:, 1:]
        left = band[l][1] - float(e.max())
        room[l], floor[l] = min(room[l], left), min(floor[l], float(e.min()) - band[l][0])
        if left < 0:
            over.add(d)
    walk(model(), np.load(ids)[int(first):int(first) + int(n)], visit)
    print("room under the band's top, nats:", " ".join(f"L{l}:{v:.1f}" for l, v in enumerate(room)))
    print("room over its bottom, nats:", " ".join(f"L{l}:{v:.1f}" for l, v in enumerate(floor)))
    print(f"{len(over)} of {n} documents with a row over a band: {sorted(over)}")


if __name__ == "__main__":
    {"fit": fit, "measure": measure, "build": build, "check": check}[sys.argv[1]](*sys.argv[2:])
