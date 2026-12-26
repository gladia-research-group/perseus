"""GPT-2's prefill in the token layout (lanes t = 32, no channel blocks): PF_LAYOUT unset. `pair_block` runs the decode's
linears on chunk pairs (PF_LINEAR=pairs), `diag_block` dense diagonal ones or PCMMs (PF_LINEAR=diag, pcmm). The shipped
plan runs the channel-blocked block (blocks.py)."""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from perseus.impl.activation import gelu
from perseus.impl.norm import norm_lanes
from perseus.impl.pcmm import PcmmLinear, band_shift
from perseus.impl.pcmm import run as pcmm_run
from perseus.impl.poly import im_cleanse
from perseus.impl.prefill import (Chunks, DiagLinear, Pair, dense_linear, diag_apply, diag_bias, gelu_joint, gelu_pair,
                                  join, lockstep_rt, norm_all, norm_pair, prefill_attention, shift_lanes, split)
from perseus.settings import switch, switch_on

from . import weights as W


# PF_LOCKSTEP=1: the GELU's two halves in lockstep, one refresh per pair
_LOCKSTEP = switch_on("PF_LOCKSTEP", at_import=True)
# PF_NORM_SHARE=1: one LayerNorm inverse-sqrt chain for every chunk (prefill.norm_all)
_NORM_SHARE = switch_on("PF_NORM_SHARE", "1", at_import=True)
# PF_GELU_JOINT=1: one refresh point for both halves between the GELU's P1 and P2 (a THOR block; a Chebyshev
# block's single series has none)
_GELU_JOINT = switch_on("PF_GELU_JOINT", at_import=True)


def pair_block(rt, Xs, w, cfgs, ch: Chunks):
    """One block on the dense complex residual stream Xs (scale 1)."""
    ops, d = rt.ops, rt.dims
    ln1, ln2, sm, ge = cfgs
    tap = getattr(rt, "tap", None) or (lambda name, cts: None)
    skip = Xs
    with rt.step("ln_1"):
        Y = [shift_lanes(rt, norm_pair(rt, X, ln1, ch, c, norm_lanes), w.shift1, ch, c, d.dim, 2.0)
             for c, X in enumerate(Xs)]                                  # 2 (LN + shift)
    tap("ln_1", Y)
    with rt.step("qkv"):
        K, V, Q = dense_linear(rt, Y, [w.k, w.v, w.q], ch, d.t, d.t, 0.5, 0.5)
    tap("q", Q); tap("k", K); tap("v", V)
    with rt.step("attn"):
        O = prefill_attention(rt, Q, K, V, sm, ch)
    tap("attn", O)
    with rt.step("out_proj"):
        (A,) = dense_linear(rt, O, [w.out], ch, d.t, d.t, 1.0, 1.0)
    Xs = [ops.add(a, s) for a, s in zip(A, skip)]
    tap("res1", Xs)
    skip = Xs
    with rt.step("ln_2"):
        Y = [shift_lanes(rt, norm_pair(rt, X, ln2, ch, c, norm_lanes), w.shift2, ch, c, d.dim, 2.0)
             for c, X in enumerate(Xs)]
    with rt.step("up"):
        (H,) = dense_linear(rt, Y, [w.up], ch, d.t, d.tp_E, 0.5, 0.5)
    tap("up", H)
    with rt.step("gelu"):
        G = [gelu_pair(rt, h, ge, gelu) for h in H]                      # 2 gelu
    tap("gelu", G)
    with rt.step("down"):
        (Dn,) = dense_linear(rt, G, [w.down], ch, d.tp_E, d.t, 0.5, 1.0)
    return [ops.add(a, s) for a, s in zip(Dn, skip)]


# PF_PCMM_CALIB=<json>: record every block linear's max |output| (the PCMM band shifts)
_CALIB_PATH = switch("PF_PCMM_CALIB", "", at_import=True)
_calib: dict[str, float] = {}


def _dump_calib():
    with open(_CALIB_PATH, "w") as f:
        json.dump(_calib, f, indent=1, sort_keys=True)


def lin_apply(rt, xs, lin):
    """Bias-free output blocks of one linear on dense blocks xs: PCMM or diagonal BSGS."""
    if isinstance(lin, PcmmLinear):
        return pcmm_run(rt, xs, lin)
    (blocks,) = diag_apply(rt, xs, [lin])
    if _CALIB_PATH and lin.name:
        m = max(float(np.abs(rt.ops.core.decrypt_slots_complex(rt.ops.inf, y)).max()) for y in blocks)
        _calib[lin.name] = max(_calib.get(lin.name, 0.0), m)
        _dump_calib()
    return blocks


def diag_block(rt, Xs, w, cfgs, ch: Chunks):
    """pair_block with the dense diagonal linears (w: diag_linears)."""
    ops, d = rt.ops, rt.dims
    ln1, ln2, sm, ge = cfgs
    tap = getattr(rt, "tap", None) or (lambda name, cts: None)
    skip = Xs
    with rt.step("ln_1"):
        N1 = norm_all(rt, Xs, ln1, ch) if _NORM_SHARE else [norm_pair(rt, X, ln1, ch, c, norm_lanes)
                                                             for c, X in enumerate(Xs)]
        Y = [shift_lanes(rt, n, w["shift1"], ch, c, d.dim, 2.0) for c, n in enumerate(N1)]
    with rt.step("qkv"):
        K, V, Q = [], [], []
        for c, y in enumerate(Y):
            blocks = lin_apply(rt, [y], w["qkv"])
            k, v, q = (diag_bias(rt, blk, w["qkv"], m, ch, c) for m, blk in enumerate(blocks))
            K.append(k); V.append(v); Q.append(q)
    tap("q", Q); tap("k", K); tap("v", V)
    with rt.step("attn"):
        O = prefill_attention(rt, Q, K, V, sm, ch)
    tap("attn", O)
    with rt.step("out_proj"):
        A = [diag_bias(rt, lin_apply(rt, [o], w["out"])[0], w["out"], 0, ch, c) for c, o in enumerate(O)]
    Xs = [ops.add(a, s) for a, s in zip(A, skip)]
    tap("res1", Xs)
    skip = Xs
    with rt.step("ln_2"):
        N2 = norm_all(rt, Xs, ln2, ch) if _NORM_SHARE else [norm_pair(rt, X, ln2, ch, c, norm_lanes)
                                                             for c, X in enumerate(Xs)]
        Y = [shift_lanes(rt, n, w["shift2"], ch, c, d.dim, 2.0) for c, n in enumerate(N2)]
    out = []
    for c, y in enumerate(Y):
        with rt.step("up"):
            H = lin_apply(rt, [y], w["up"])
            H = [diag_bias(rt, h, w["up"], m, ch, c) for m, h in enumerate(H)]
        with rt.step("gelu"):
            G = []
            mask = ("pf.gelu.dense", lambda s: np.full(d.N, s))
            for h in H:
                a, b = split(ops, h)
                if _GELU_JOINT and ge.method == "thor_composite":
                    ga, gb = (im_cleanse(ops, g) for g in gelu_joint(rt, a, b, ge, mask))
                elif _LOCKSTEP:
                    g = gelu(lockstep_rt(rt), Pair(a, b), ge, mask=mask)
                    ga, gb = im_cleanse(ops, g.a), im_cleanse(ops, g.b)
                else:
                    ga = im_cleanse(ops, gelu(rt, a, ge, mask=mask))
                    gb = im_cleanse(ops, gelu(rt, b, ge, mask=mask))
                G.append(join(ops, ga, gb))
        with rt.step("down"):
            Dn = lin_apply(rt, G, w["down"])
            out.append(diag_bias(rt, Dn[0], w["down"], 0, ch, c))
    return [ops.add(a, s) for a, s in zip(out, skip)]


def _coeff_key(model, b):
    """Coefficient-row cache key of block b."""
    st = model.store._zip.filename
    ge = model.cfgs.block(b)[3]
    fold = model.gelu_folded(ge)
    h = hashlib.sha256(f"{os.path.abspath(st)}|{os.path.getmtime(st)}|{model.cfgs.block(b)}|{model.fold}|"
                       f"{fold}|{model.complex_packing}|{model.rt.dims}".encode()).hexdigest()[:20]
    return f"{h}_b{b}"


def _cache_dir(kind, model, b):
    root = Path(switch("HF_HOME", os.path.expanduser("~/.cache/huggingface"))) / "perseus" / kind / _coeff_key(model, b)
    root.mkdir(parents=True, exist_ok=True)
    return root


def pair_linears(model, b):
    """model.block_weights(b) from pinned coefficient rows (cached on disk); PF_STREAM=0 keeps named plaintexts."""
    from perseus.impl.layout import coeff_rows
    w = model.block_weights(b)
    if switch("PF_STREAM", "1") in ("", "0") or not hasattr(model.core, "pinned_empty"):
        return w
    root = _cache_dir("gpt2_coeff", model, b)
    sw = copy.copy(w)
    for f in ("q", "k", "v", "out", "up", "down"):
        lin = getattr(w, f)
        pts = np.ascontiguousarray(lin.pts)
        fr, ft = root / f"{f}.coeff.npy", root / f"{f}.tags.npy"
        if not (fr.exists() and ft.exists()):
            for path, arr in ((fr, coeff_rows(pts)), (ft, model.core.pt_tag_fields(pts))):
                tmp = root / f".{path.stem}.{os.getpid()}.tmp.npy"
                np.save(tmp, arr)
                os.replace(tmp, path)
        src = np.load(fr, mmap_mode="r")
        rows = model.core.pinned_empty(*src.shape)
        rows[:] = src
        setattr(sw, f, dataclasses.replace(lin, name=None, coeffs=rows, tags=np.load(ft)))
    return sw


def diag_linears(model, b):
    """The block's dense diagonal (or PCMM) linears: qkv, out, up, down, plus the LayerNorm shifts."""
    d, ge = model.rt.dims, model.cfgs.block(b)[3]
    if ge.blocks:
        raise ValueError(f"block {b}: a range-split GELU needs PF_LAYOUT=blocked (output blocks of nch units)")
    us = 1.0 / ge.xmax if model.gelu_folded(ge) else 1.0
    m = W.block_matrices(model.store, model.cfgs, b, d, model.fold[0], model.fold[1])
    if switch("PF_LINEAR", "") == "pcmm":
        def enc(name, Wm, sc, bias):
            return PcmmLinear.encode(Wm, d.t, sc, bias, shift=band_shift(f"b{b}.{name}"), name=f"b{b}.{name}")
    else:
        pinned = getattr(model.core, "pinned_empty", None)
        root = None if pinned is None else _cache_dir("gpt2_diag", model, b)

        def enc(name, Wm, sc, bias):
            return DiagLinear.encode(Wm, d.N, d.t, sc, bias, name=f"b{b}.{name}", pinned=pinned, core=model.core,
                                     cache=None if root is None else str(root / name))
    Er, w = d.E_real, model.block_weights(b)
    return {"qkv": enc("qkv", np.hstack([m.K, m.V, m.Q]), 0.25, 2.0 * np.concatenate([m.bk, m.bv, m.bq])),
            "out": enc("out", m.O, 1.0, m.bo),
            "up": enc("up", (m.Up * us)[:, :Er], 0.25, 2.0 * (m.bup * us)[:Er]),
            "down": enc("down", m.Down[:Er], 0.5, 2.0 * m.bdown),
            "shift1": w.shift1, "shift2": w.shift2}


def tap_rows(rt, cts, ch: Chunks, n_feat):
    """(T, n_feat) rows of dense complex hid-layout ciphertexts (decrypted)."""
    d = rt.dims
    out = np.zeros((ch.T, n_feat))
    idx = np.arange(n_feat) * d.t
    for c, X in enumerate(cts):
        v = rt.ops.decrypt_slots_complex(X)
        for half, part in ((0, v.real), (1, v.imag)):
            for lane, p in enumerate(ch.idx(2 * c + half)):
                out[p] = part[idx + lane]
    return out
