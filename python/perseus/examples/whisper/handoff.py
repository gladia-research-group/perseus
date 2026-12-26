"""The hand-off between the encrypted encoder and the decoder: the decoder's cross-attention cache states as the encoder's
last stage leaves them (SpeechEncoder.cross_caches' order). Each side runs in a session of its own, the encoder's in
a spawned process; both sessions' keys come from one client secret, on one chain, so the ciphertexts move as limbs."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from perseus.settings import switch

_ENV0 = dict(os.environ)          # the launch env: the encoder's process starts from it, not from the decoder's switches
XKV_METAS = "xkv_metas.json"


def stage_out_metas(run, b=-1):
    """[(level, deg)] of stage b's outputs as its compiled program leaves them, in the stage's output order."""
    b = b % run.n_stages
    got = {n: (int(lv), int(dg)) for n, lv, dg, _s in run.progs[run.labels[b]].outputs}
    return [got[n] for n in run.recs[b].out_names]


def save_xkv_metas(run, plan, log=print):
    """The cross caches' (level, deg) as the compiled last stage hands them, kept in the plan (`XKV_METAS`): the
    decoder's twin adopts them at these (run_asr --enc-plan), so its plan reads what the encoder gives."""
    metas = stage_out_metas(run)
    path = os.path.join(plan, XKV_METAS)
    old = json.load(open(path)) if os.path.exists(path) else None
    if old != [list(m) for m in metas]:
        with open(path, "w") as f:
            json.dump(metas, f)
        log(f"[whisper] {path}: {len(metas)} cross cache states, (level, deg) {sorted(set(metas))}")
    return metas


def cross_metas(enc_plan):
    """[(level, deg)] the encoder plan hands the cross cache states at (its XKV_METAS, written when it is
    compiled), None without an encoder plan: the decoder's twin adopts them there (its capture and planned run)."""
    from perseus._paths import resolve
    if not enc_plan:
        return None
    path = os.path.join(resolve(enc_plan), XKV_METAS)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path}: compile the encoder plan first (run_encoder --plan {enc_plan} --compile-only)")
    return [tuple(m) for m in json.load(open(path))]


def client_secret():
    """The client's secret (ClientSecret.to_bytes()): the encoder's and the decoder's sessions generate their keys from
    it, so the encoder's ciphertexts are the decoder's (one client, one key)."""
    from perseus import _pc
    return _pc.ClientSecret.generate(chain=switch("CHAIN_PRESET") or "n32").to_bytes()


# ── the encoder's side ──
def export_caches(plan, files, level=None, device=None, sets=(), log=print, work_dir=None, secret=None, graphs=True):
    """The encrypted encoder planned on the device over `files`: per clip its last stage's ciphertexts (the decoder's
    cross caches, SpeechEncoder.cross_caches' order) exported as limbs ({"c0", "c1": (limbs, N) uint32, "level" (top
    limb), "noise_level", "noise_factor"}), each first dropped to `level` (device level) when given; the session
    closed after (`graphs`: each stage replayed as CUDA graphs, as run_encoder --graphs). The decoder imports them into
    its own session on the same chain (run_asr). Run it in a process of its own: the encoder's env (its module-level
    switches) must not reach the decoder's. Returns ({file: limbs}, {file: seconds}): the forward drained (the client's
    input encryption apart, as run_planned's s/clip), the export (device to host) and the narrowing to uint32 (the
    pipe's, apart)."""
    from perseus import _pc

    from . import weights as W
    from .run_encoder import setup
    a = argparse.Namespace(plan=plan, set=list(sets), configs=None, device=device, fake=False, capture=None,
                           structure_only=False, layers=None, profile=False, key_layout="packed")
    from perseus.defaults import apply_card, apply_env
    apply_env("whisper_encoder")
    apply_card("whisper_encoder", a)
    model, _inf, _sess = setup(a)
    # after setup: the prefill modules read the plan's runtime switches (PF_*) when they are imported
    from perseus.runner.planned import plan_config
    from perseus.transformer.planned import EncoderPlanned
    rows = [W.mel_rows(W.log_mel(W.load_audio(f), model.store.path)) for f in files]
    keys = _pc.KeySource.generate([], conj=True, layout="packed", secret=secret)    # the client's (client_secret)
    work = work_dir or os.path.join(switch("PC_WORK_DIR", "/tmp"), f"whisper_enc_{os.getpid()}")
    run = EncoderPlanned(model, a.plan, plan_config(a.plan, graphs), keys, work_dir=work, pt_rows=28, stc_cache=16,
                         log=log)
    run.prepare(rows[0])
    save_xkv_metas(run, a.plan, log)
    run.setup(rows[0])
    out, times = {}, {}
    for f, r in zip(files, rows):
        vals = run.input_values(r)
        t0 = time.time()
        regs = run.run(vals=vals)
        run.fhe.device_sync()
        t1 = time.time()
        res, buf, narrow = [], None, 0.0
        for i, g in enumerate(regs):    # one at a time: run.ct draws on the session's small ciphertext pool
            ct = run.ct(g)
            if level is not None:
                run.fhe.drop_to_level(ct, int(level))
            x = dict(run.fhe.export_limbs(ct))
            del ct
            t2 = time.time()
            if buf is None:             # the clip's limbs in one block (per-state arrays fragment the exports' heap)
                buf = np.empty((len(regs), 2, *x["c0"].shape), dtype=np.uint32)
            buf[i, 0], buf[i, 1] = x["c0"], x["c1"]
            res.append({"c0": buf[i, 0], "c1": buf[i, 1], "level": int(x["level"]),
                        "noise_level": int(x["noise_level"]), "noise_factor": float(x["noise_factor"])})
            narrow += time.time() - t2
        out[f] = res
        times[f] = {"encoder_s": t1 - t0, "export_s": time.time() - t1 - narrow, "narrow_s": narrow}
        log(f"[whisper] {os.path.basename(f)}: encoder {t1 - t0:.2f}s, {len(res)} cache states exported in "
            f"{times[f]['export_s']:.2f}s (narrowing {narrow:.2f}s apart)")
    run.close()
    return out, times


def _export_child(plan, files, device, work_dir, secret):
    return export_caches(plan, files, None, device, log=lambda m: print(m, flush=True), work_dir=work_dir,
                         secret=secret)


def encoder_caches(plan, files, device=None, work_dir=None, secret=None):
    """The encrypted encoder's cross caches of `files` (export_caches) from a spawned process (its env
    and its session apart from the decoder's): ({file: [limbs]}, {file: seconds}), each state as the plan hands it
    (XKV_METAS)."""
    import multiprocessing as mp
    cur = dict(os.environ)
    os.environ.clear()
    os.environ.update(_ENV0)         # a spawned child inherits os.environ at its start: the launch env, not the decoder's
    try:
        with mp.get_context("spawn").Pool(1) as pool:
            return pool.apply(_export_child, (plan, list(files), device, work_dir, secret))
    finally:
        os.environ.clear()
        os.environ.update(cur)


# ── the decoder's side ──
def cross_cts(run, model, b, vecs=None):
    """Block b's cross cache states on the device, {cache key: Ct}: `vecs` (one utterance's cache values in cache_cts'
    order; default the twin's own) encrypted at the twin's (level, deg) (public values: the decoder without the
    encrypted encoder's hand-off)."""
    cts, keys = model.xkv[b].cts(f"impl.b{b}.x")
    vecs = [c.vec for c in cts] if vecs is None else vecs
    return {k: run.fhe.encrypt(np.asarray(v), int(c.level), int(c.noise_deg)) for c, k, v in zip(cts, keys, vecs)}


def import_pool(run, model):
    """The decoder session's ciphertexts the cross cache states are imported into, {(block, cache key): Ct}: one per
    state at the twin's (level, deg), encrypted once per session, overwritten in place for every clip (import_cts)."""
    pool = {}
    for b in range(model.n_layers):
        for c, k in zip(*model.xkv[b].cts(f"impl.b{b}.x")):
            pool[b, k] = run.fhe.encrypt(np.zeros(model.rt.dims.N, dtype=np.complex128), int(c.level),
                                         int(c.noise_deg))
    return pool


def import_cts(run, model, b, limbs, pool):
    """Block b's cross cache states imported into the decoder's session (`pool`'s ciphertexts, import_pool) from the
    encoder's limbs (uint64), {cache key: Ct} (the same chain: the limbs are residues of the same primes)."""
    cts, keys = model.xkv[b].cts(f"impl.b{b}.x")
    out = {}
    for c, k, x in zip(cts, keys, limbs):
        ct = pool[b, k]
        if int(x["noise_level"]) != int(c.noise_deg):      # a level apart, import_limbs refuses the limbs
            raise RuntimeError(f"block {b} {k}: the encoder hands it at deg {x['noise_level']}, the decoder reads it at "
                               f"({c.level}, {c.noise_deg}): re-capture the decoder with --enc-plan")
        run.fhe.import_limbs(ct, x["c0"], x["c1"], x["noise_factor"], x["noise_level"])
        out[k] = ct
    return out
