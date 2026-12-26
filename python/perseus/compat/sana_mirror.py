"""The sampler's transformer passes on the plaintext mirror (the encrypted dataflow on NumpyOps): every block's
kernels with the configs' polynomial maps, the dense linears; per block the error against the float64 dumps, then the
latent and the decoded image against the exact ones. The text side (Gemma, caption projection, the per-block keys /
values) is exact here.

    .venv/bin/python -m perseus.examples.sana.mirror_run [--configs <c>] --prompt 0 --image
"""
from __future__ import annotations

import argparse
import contextlib
import json
import time
import types

import numpy as np

from perseus.dit.cross_attention import xa_scale
from perseus.dit.hidden import Rows
from perseus.dit.nonlinear import PolyNL
from perseus.examples.sana import hf
from perseus.examples.sana import layout as L
from perseus.examples.sana import model as M
from perseus.impl.ops import NumpyOps

from .sana import block, dense_lin, text_keys


class MirrorOps(NumpyOps):
    """NumpyOps plus the members the blocked kernels and Rt's step scopes read."""
    ln_cheb = True
    inf = types.SimpleNamespace(step=lambda label: contextlib.nullcontext())

    def tag_reduce(self, a, stride):
        return a

    def decrypt_slots_complex(self, a):
        return a


def mirror_rt():
    from perseus.impl.rt import Rt
    return Rt(MirrorOps(), L.geometry()[0])


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=hf.CONFIGS)
    ap.add_argument("--dumps", default="ref")
    ap.add_argument("--prompt", type=int, default=0)
    ap.add_argument("--image", action="store_true")
    ap.add_argument("--layers", type=int, default=28)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    from perseus.examples.sana import ref as R
    from perseus.examples.sana.twin import load_prompt
    W = R.SanaWeights()
    nl = PolyNL(json.load(open(hf.data(a.configs))))
    k = hf.scm_constants()
    z, txt = load_prompt(W, a.dumps, a.prompt)
    sel = np.array([0] + list(range(len(z["ids"]) - hf.MAX_SEQ + 1, len(z["ids"]))))
    enc = z["mask"][sel].astype(bool)
    n_key = int(enc.sum())
    enc[0] = False
    x_in = z["noise"].astype(np.float64) * k["c_in"]
    rt = mirror_rt()
    r = nl.resid_scale
    _d, B, ch = L.geometry()
    t0 = time.time()
    for i, t in enumerate(hf.STEPS):
        Wi, s = W.step(i), hf.step_tag(i)
        x0 = L.to_slots(x_in) @ W["patch_embed.proj.weight"][:, :, 0, 0].numpy().T \
            + W["patch_embed.proj.bias"].numpy()
        X = L.encode(x0 / r, 3)
        for b in range(a.layers):
            Kb, Vb = text_keys(W, b, txt[:n_key], enc[:n_key], msc=xa_scale(nl, f"b{b}.xa"))
            X = block(rt, X, M.fold_block(Wi, b, r, nl, s), Kb, Vb, nl, dense_lin, b)
            line = f"[mirror] p{a.prompt} {s}block {b:2d} {time.time() - t0:6.0f}s"
            if f"{s}block{b}" in z.files:
                ref = z[f"{s}block{b}"].astype(np.float64)
                got = L.tokens(L.decode(X, L.D)) * r
                line += f" rel L2 err {np.linalg.norm(got - ref) / np.linalg.norm(ref):.2e}" \
                        f" max {np.abs(got - ref).max() / np.abs(ref).max():.2e}"
            print(line, flush=True)
        if a.layers < W.n_layers:
            return
        N2 = Rows(X).unscale(rt, r, "out.ln").norm(rt, nl.ln("out.ln"), ch, B)
        F = L.from_slots(L.decode(dense_lin(rt, N2, M.out_lin(Wi)), 32))
        if i + 1 < len(hf.STEPS):                    # the next model input (renoise: the client's noise z2)
            rn = hf.renoise(hf.STEPS[i + 1], t)
            x_in = rn["p"] * x_in + rn["q"] * F + rn["r"] * z["z2"].astype(np.float64)
            ref = z["x_in2"].astype(np.float64)
            print(f"[mirror] p{a.prompt} x_in2 rel L2 err {np.linalg.norm(x_in - ref) / np.linalg.norm(ref):.3e}",
                  flush=True)
    kl = hf.scm_constants(hf.STEPS[-1])
    lat = kl["a"] * x_in + kl["b"] * F
    ref_lat = z["latent"].astype(np.float64)
    e = np.linalg.norm(lat - ref_lat) / np.linalg.norm(ref_lat)
    line = f"[mirror] p{a.prompt} latent rel L2 err {e:.3e}"
    if a.image:
        from perseus.examples.sana.image import Decoder, psnr, to_png
        dec = Decoder()
        im = dec(lat)
        to_png(im, hf.scratch("mirror", f"p{a.prompt}.png"))
        line += f" image PSNR {psnr(im, dec(ref_lat)):.1f} dB"
    np.save(hf.scratch("mirror", f"p{a.prompt}_latent.npy"), lat)
    print(line + f" ({time.time() - t0:.0f}s)", flush=True)
