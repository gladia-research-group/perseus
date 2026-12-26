"""Whisper base.en's encoder, encrypted: a 30-s clip -> log-mel rows (encrypted) -> the front-end and 6 blocks ->
the hidden states, gated against the float64 encoder (per-block max error).

    .venv/bin/python -m perseus.examples.whisper.run_encoder --fake --audio DIR [--n 1] [--layers 6] [--check]
        [--capture graphs/X --structure-only] [--plan bootstrap_placements/X]
    .venv/bin/python -m perseus.examples.whisper.run_encoder --audio DIR --n 2 --plan bootstrap_placements/X --check

The device path runs planned only (transformer.planned.EncoderPlanned): the op stream recorded once on the CPU twin (any clip:
the stream depends on the 30-s window only), every block a compiled Program run in Rust.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

from perseus.runner import whole_input as R

from . import weights as _W

DEFAULT_CONFIGS = f"configs/model/approximation/whisper_base_en_{_W.T}/configs.json"     # per window (T positions)
# ViT's plan runtime (the encoder plans share its planner path), less what is ViT's own
TEMPLATE_PLAN = "bootstrap_placements/vit_b16_224"
TEMPLATE_DROP = ("PF_PCMM_RAISE_OUT",)
TEMPLATE_SET = {"PF_LAST_QUERY": "0"}      # every position's output feeds the decoder's cross-attention


def dims():
    """Whisper base.en's geometry: width 512 (no padding), 8 heads of 64, MLP 2048."""
    from perseus.impl.layout import Dims
    return Dims(1 << 15, 512, 512, 8, 8, 2048, 2048)


def clip_seconds(path):
    import wave
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


def clips(path, n=None, spread=False, max_s=None, log=print):
    """The WAV clips of `path` (a file or a directory, sorted): the first n, or n spread evenly over the directory
    (`spread`); clips longer than `max_s` seconds left out (a window transcribes those it leaves silence after)."""
    fs = sorted(glob.glob(os.path.join(path, "*.wav"))) if os.path.isdir(path) else [path]
    if max_s is not None:
        keep = [f for f in fs if clip_seconds(f) <= max_s + 1e-6]
        if len(keep) < len(fs):
            log(f"[whisper] {len(fs) - len(keep)} of {len(fs)} clip(s) longer than {max_s:g} s left out (the window's "
                f"limit)")
        fs = keep
    if n is not None and spread and len(fs) > n:
        fs = [fs[i] for i in np.linspace(0, len(fs) - 1, n).round().astype(int)]
    return fs[:n]


def runtime_env(plan):
    """The plan's runtime switches; with no plan, the template's (TEMPLATE_PLAN less TEMPLATE_DROP, plus TEMPLATE_SET)."""
    from perseus.runner import env
    if plan:
        return env.plan_runtime(plan, "n32")
    rt = {k: v for k, v in env.plan_runtime(TEMPLATE_PLAN, "n32").items() if k not in TEMPLATE_DROP}
    return {**rt, **TEMPLATE_SET}


def setup(a):
    """The env, the fake session (capture, or the planned run's CPU twin) and the encoder model: (model, inf, sess)."""
    from perseus._paths import resolve
    if a.plan:
        a.plan = resolve(a.plan)
    over = R.arm(a, DEFAULT_CONFIGS, runtime=runtime_env(a.plan))
    from perseus.impl import config, fakecap

    from . import weights as W
    from .encoder import SpeechEncoder
    inf, sess = R.twin(dims(), over)
    model = SpeechEncoder(inf, W.WhisperStore("encoder"), config.load_configs(a.configs), core=fakecap.core,
                           n_layers=a.layers, profile=a.profile)
    R.start_capture(a, model)
    if a.plan and a.fake:
        model.load_plans(a.plan, range(model.n_layers + 1))
    os.environ.setdefault("STEPS_T", "128")
    os.environ["MULTI_T"] = str(W.T)
    t0 = time.time()
    model.preload_prefill()
    R.prepare_engines(model)
    print(f"[whisper] T={W.T} layers={model.n_layers} weights ready {time.time() - t0:.1f}s capture={a.capture} "
          f"plan={a.plan} configs={a.configs}", flush=True)
    return model, inf, sess


def report_block(*args, got=None, ref=None, b=None):
    """report_block(got, ref); the earlier (b, got, ref) too, the block `b` unused."""
    got, ref = [x for x in (*args, got, ref) if x is not None][-2:]
    err = np.abs(got - ref).max(1)
    return f"maxerr={err.max():.3g} (tok {int(err.argmax())}) median={np.median(err):.3g} |x|={np.abs(ref).max():.3g}"


def report_xkv(model, Xs, ref):
    """The xkv stage's caches (decrypted) against their float values (weights.cross_cache_ref) on the real keys' lanes:
    max |err| of the K and V buckets, and their max |value|."""
    dec = model.rt.ops.decrypt_slots_complex
    nk = len(ref) // model.n_dec - model.rt.dims.d_head_real // 2
    err, mag = {"K": 0.0, "V": 0.0}, {"K": 0.0, "V": 0.0}
    for i, (x, (re, im)) in enumerate(zip(Xs, ref)):
        v, kind = dec(x), "K" if i % (len(ref) // model.n_dec) < nk else "V"
        for got, want in ((v.real, re), (v.imag, im)):
            ok = ~np.isnan(want)
            err[kind] = max(err[kind], float(np.abs(got[ok] - want[ok]).max(initial=0.0)))
            mag[kind] = max(mag[kind], float(np.abs(want[ok]).max(initial=0.0)))
    return " ".join(f"{k} maxerr={err[k]:.3g} |x|={mag[k]:.3g}" for k in ("K", "V"))


def run_fake(a, model, inf=None):
    """The clips' forwards on the numpy fake (captures, CPU smokes; --save: the caches the decoder's twin reads). `inf`:
    the model's own, an earlier argument."""
    from . import weights as W
    store, fhe = model.store, model.inf.fhe
    dec = W.WhisperStore("decoder", store.path)
    model.n_dec = dec.n_layers
    for f in clips(a.audio, a.n, max_s=W.MAX_CLIP_S):
        rows = W.mel_rows(W.log_mel(W.load_audio(f), store.path))
        hs, out = W.encoder_ref(store, rows)
        xref = [v for K, V in W.cross_kv(dec, out) for v in W.cross_cache_ref(K, V, W.T, model.rt.dims)]
        x0 = W.stem(store, rows)
        b0 = [int(fhe.total_bootstraps)]
        if a.check:
            model.dbg_embed = lambda h: print(f"[whisper] front-end {report_block(h[:W.T], x0)}", flush=True)

        def on_block(b, Xs, s):
            tb = int(fhe.total_bootstraps)
            line = f"[whisper] block {b} {s:.1f}s bts={tb - b0[0]}"
            b0[0] = tb
            if a.check:
                line += " " + (report_block(model.hidden(Xs, model.last_ch), hs[b]) if b < model.n_layers else
                               report_xkv(model, Xs, xref))
            print(line, flush=True)
        t0 = time.time()
        Xs, ch, _ = model.prefill(rows, on_block=on_block)
        print(f"[whisper] {os.path.basename(f)}: wall {time.time() - t0:.1f}s bts {int(fhe.total_bootstraps)}",
              flush=True)
        if a.save:                         # the decoder's cross caches decrypted, for its twin (run_asr --enc)
            os.makedirs(a.save, exist_ok=True)
            np.save(os.path.join(a.save, os.path.basename(f)[:-4] + ".xkv.npy"),
                    np.stack([model.rt.ops.decrypt_slots_complex(x) for x in Xs]))
    if a.capture:                          # the linears' stamps for the planner (PF_PCMM_STAMPS_OUT -> PLAN_PCMM_STAMPS)
        from perseus.impl.pcmm import PcmmLinear, session_specs
        lins = model.extra_linears() + [w for b in range(model.n_layers) for w in model.diag_weights(b).values()
                                       if isinstance(w, PcmmLinear)]
        session_specs(lins, model.blocks.t)


def run_planned(a, model):
    """PLANNED on the device: record + compile + session once, then one timed forward per clip (block 0's inputs
    encrypted, every block issued, the device drained); s/clip = the median of the clip walls."""
    from perseus.transformer.planned import EncoderPlanned

    from . import weights as W
    from .handoff import save_xkv_metas
    store = model.store
    files = clips(a.audio, a.n, max_s=W.MAX_CLIP_S)
    rows = [W.mel_rows(W.log_mel(W.load_audio(f), store.path)) for f in files]
    args, kw = R.planned_args(a, "whisper_enc")
    run = EncoderPlanned(model, *args, **kw)
    t_set = time.time()
    run.prepare(rows[0])
    save_xkv_metas(run, a.plan)
    n_bts = R.sites(run).total
    print(f"[whisper] compiled {len(run.labels)} stages: record {run.record_s:.1f}s compile {run.compile_s:.1f}s; "
          f"{n_bts} bts", flush=True)
    if a.compile_only:
        return 0
    run.setup(rows[0])
    print(f"[whisper] planned setup {time.time() - t_set:.1f}s; device free {R.free_gb(run):.2f} GB", flush=True)
    walls = []
    for f, r in zip(files, rows):
        fwd = R.forward(run, run.input_values(r))
        walls.append(fwd.wall)
        if a.check:
            hs, _ = W.encoder_ref(store, r)
            for b in range(model.n_layers):
                print(f"[whisper]   block {b} {report_block(run.hidden(b), hs[b])}", flush=True)
        print(f"[whisper] {os.path.basename(f)}: wall={fwd.wall:.2f}s free {fwd.free:.2f} GB", flush=True)
    print(f"[whisper] SUMMARY clips={len(files)} s/clip={np.median(walls):.2f} "
          f"(walls {' '.join(f'{w:.2f}' for w in walls)}) bts/clip={n_bts}", flush=True)
    run.close()
    return 0


def options():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True, help="a WAV file or a directory of them")
    ap.add_argument("--n", type=int, default=None, help="first n clips")
    ap.add_argument("--save", default=None, help="fake: write each clip's cross caches, decrypted (<clip>.xkv.npy), here")
    R.session_options(ap, check="compare every block with the float64 encoder", cpu=False)
    R.planned_options(ap, graphs="planned: replay each stage as CUDA graphs", check_meta=False)
    return ap


def main(argv=None):
    a = options().parse_args(argv)
    if R.no_plan(a) or R.busy(a):
        return 2
    os.environ.setdefault("KV_ARENA_GB", "0")
    from perseus.defaults import apply_card, apply_env
    apply_env("whisper_encoder")
    apply_card("whisper_encoder", a)
    model, _inf, sess = setup(a)
    rc = run_fake(a, model) if a.fake else run_planned(a, model)
    model.close()
    sess.close()
    return rc or 0


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)


if __name__ == "__main__":
    sys.exit(main())
