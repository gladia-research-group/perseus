"""ViT-B/16 encrypted inference: images -> patch rows (encrypted) -> 12 blocks -> CLS logits (final LN + classifier on
the decrypted CLS row), gated against the float64 model (top-1 / top-5 agreement, KL).

    .venv/bin/python -m perseus.examples.vit.run_prefill --fake --images logs/vit/img [--layers 12]
        [--capture graphs/X --structure-only] [--plan bootstrap_placements/X] [--check]
    GPU_JOB_TIMEOUT=7200 tools/gpu.sh <log> .venv/bin/python -m perseus.examples.vit.run_prefill \
        --images <dir of .npy / images> --n 4 [--plan bootstrap_placements/vit_b16_224_n] [--check]

The device path runs planned only (transformer.planned.EncoderPlanned): the op stream recorded once on the CPU
twin (any image: the stream depends on the token count only), every block a compiled Program run in Rust, the PCMM
linears and the CCMM attention `Finish` ops served by the session's matmul services. Inputs: images (PIL) or
pre-normalized (224, 224, 3) .npy arrays.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

from perseus.runner import whole_input as R
from perseus.settings import switch

DEFAULT_CONFIGS = "configs/model/approximation/vit_base_n32/configs.json"


def _pixels(V, path):
    return np.load(path) if path.endswith(".npy") else V.pixels(path)


def verdict(V, store, h, gt, names, path):
    """One image's decrypted hidden rows against the float64 logits gt."""
    from perseus.transformer.report import report
    lg = V.logits(store, h)[0]
    _, s = report([lg], [gt])
    return {"file": os.path.basename(path), "hit": s["top1"] == 1, "kl": s["medianKL"],
            "top5": int(np.argmax(lg)) in set(np.argsort(-gt)[:5].tolist()),
            "ours": names.get(str(int(np.argmax(lg)))), "ref": names.get(str(int(np.argmax(gt))))}


def judged(r):
    return f"ours={r['ours']} ref={r['ref']} top1={'OK' if r['hit'] else 'MISS'} in_top5={r['top5']} KL={r['kl']:.3g}"


def summary(walls, digits, bts, res, tail=""):
    kls = sorted(r["kl"] for r in res)
    mid, top = (kls[len(kls) // 2], kls[-1]) if kls else (float("nan"), float("nan"))
    print(f"[vit] SUMMARY images={len(walls)} s/image={np.median(walls):.{digits}f} (walls "
          f"{' '.join(f'{w:.{digits}f}' for w in walls)}) bts/image={bts} top1={sum(r['hit'] for r in res)}/{len(res)} "
          f"top5={sum(r['top5'] for r in res)}/{len(res)} medianKL={mid:.4g} maxKL={top:.4g}{tail}", flush=True)
    return kls


def _planned(a, model, files, names, results=None):
    """PLANNED on the new runtime: record + compile + session once, then one timed forward per image (block 0's
    inputs encrypted, every block issued, the device drained); s/image = the median of the image walls."""
    from perseus.transformer.planned import EncoderPlanned
    from perseus.transformer.report import max_error

    from . import weights as V
    store = model.store
    args, kw = R.planned_args(a, "m10_vit")
    run = EncoderPlanned(model, *args, **kw, **R.ccmm_points(a))
    rows0 = V.patch_rows(_pixels(V, files[0]))
    t_set = time.time()
    run.prepare(rows0)
    bts = R.sites(run)
    print(f"[vit] compiled {len(run.labels)} blocks: record {run.record_s:.1f}s compile {run.compile_s:.1f}s; "
          f"{bts.refreshes} refresh sites + {bts.outputs} PCMM/CCMM outputs ({bts.finishes} finishes) = {bts.total} bts, "
          f"registers {run.n_regs}", flush=True)
    if a.compile_only:
        return 0
    run.setup(rows0)
    free0 = R.free_gb(run)
    print(f"[vit] planned setup {time.time() - t_set:.1f}s; device free {free0:.2f} GB", flush=True)
    res, walls, frees = [], [], []
    for path in files:
        rows = V.patch_rows(_pixels(V, path))
        vals = run.input_values(rows)
        ref = V.exact_blocks(store, V.embed(store, rows), 12)
        f = R.forward(run, vals)
        walls.append(f.wall)
        frees.append(f.free)
        if switch("PF_GRAPH_VERIFY") and a.graphs:
            run.verify_graphs(vals)     # graph replay vs eager on one encryption, every block's output compared
        if a.check:
            for b in range(model.n_layers):
                print(f"[vit] block {b} {max_error(model.unscale(run.hidden(b)), ref[b])}", flush=True)
        line = f"[vit] {os.path.basename(path)}: wall={f.wall:.2f}s host issue {f.host:.2f}s free {f.free} GB" + \
            (f" metadata mismatches {f.mismatches}" if a.check_meta else "")
        if model.n_layers == 12:
            res.append(verdict(V, store, model.unscale(run.hidden()), V.logits(store, ref[-1])[0], names, path))
            line += " " + judged(res[-1])
        print(line, flush=True)
    print(R.matmul_line(run), flush=True)
    kls = summary(walls, 2, bts.total, res, f" free={frees}GB (setup {free0:.2f})")
    if results is not None:
        results({"walls": walls, "s_per_image": float(np.median(walls)), "top1": sum(r["hit"] for r in res),
                 "top5": sum(r["top5"] for r in res), "n": len(res), "kls": kls, "free_gb": frees,
                 "bts": bts.total})
    run.close()
    return 0


def _set_taps(model, V, x0, ref):
    """VIT_TAPS=<block>: that block's inner values against the float64 model's, and block 0's input."""
    b = model.tap_block = int(os.environ["VIT_TAPS"])
    want = V.block_taps(model.store, x0 if b == 0 else ref[b - 1], b)

    def tap(name, got):
        w = want[name]
        g = np.asarray(got)[:w.shape[0], :w.shape[1]]
        c = float(np.vdot(w, g) / np.vdot(w, w))
        e = np.abs(g / c - w).max(1)
        tk = int(e.argmax())
        print(f"[tap] {name}: tok {tk} err {e[tk]:.3g} |x_tok| {np.abs(w[tk]).max():.3g} | tok18 err {e[18]:.3g} "
              f"|x18| {np.abs(w[18]).max():.3g}", flush=True)
        print(f"[tap] {name}: scale {c:.4g} maxerr {e.max():.3g} (tok {int(e.argmax())}) "
              f"median {np.median(e):.3g} |x| {np.abs(w).max():.3g} (u_max {want['u_max']:.3g})", flush=True)
    model.tap = tap
    model.dbg_embed = lambda h: print(f"[vit] embed maxerr={np.abs(h[:len(x0)] - x0).max():.3g} "
                                      f"|x|={np.abs(x0).max():.3g}", flush=True)


def _fake(a, model, files, names):
    """The forwards on the numpy fake (captures, CPU smokes)."""
    from perseus.transformer.report import max_error

    from . import weights as V
    store, fhe = model.store, model.inf.fhe
    res, walls = [], []
    for path in files:
        rows = V.patch_rows(_pixels(V, path))
        x0 = V.embed(store, rows)
        ref = V.exact_blocks(store, x0, 12)
        seen = [int(fhe.total_bootstraps)]

        def on_block(b, Xs, s, ref=ref, seen=seen):
            seen.append(int(fhe.total_bootstraps))
            line = f"[vit] block {b} {s:.2f}s bts={seen[-1] - seen[-2]}"
            if a.check:
                line += " " + max_error(model.unscale(model.hidden(Xs, model.last_ch)), ref[b])
            print(line, flush=True)
        if a.check and switch("VIT_TAPS"):
            _set_taps(model, V, x0, ref)
        t0 = time.time()
        Xs, ch, _rec = model.prefill(rows, on_block=on_block)
        walls.append(time.time() - t0)
        if model.n_layers == 12:
            r = verdict(V, store, model.unscale(model.hidden(Xs, ch)), V.logits(store, ref[-1])[0], names, path)
            res.append(r)
            print(f"[vit] {r['file']}: {judged(r)} wall={walls[-1]:.1f}s", flush=True)
    ce = getattr(model.rt, "ccmm", None)
    if ce is not None:
        print(f"[ccmm] calls={ce.calls} cap={ce.cap} land={ce.land} in={ce.t_in:.2f}s mm={ce.t_mm:.2f}s "
              f"out={ce.t_out:.2f}s", flush=True)
    pc = getattr(model.rt, "pcmm", None)
    if pc is not None:
        print(f"[pcmm] calls={pc.calls} cap={pc.cap} land={pc.land} | stc_in={pc.t_in:.2f}s pcmm={pc.t_mm:.2f}s "
              f"finish={pc.t_out:.2f}s", flush=True)
    summary(walls, 1, int(fhe.total_bootstraps) // max(1, len(files)), res)
    if a.profile and hasattr(model.rt.ops, "report"):
        print("[vit] time split:\n" + model.rt.ops.report())
        print("[vit] per step:\n" + model.rt.ops.report_steps(1))
    return 0


def main(argv=None, results=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="logs/vit/img")
    ap.add_argument("--n", type=int, default=None, help="first n images")
    R.session_options(ap, check="compare every block with the float64 model")
    R.planned_options(ap)
    R.ccmm_options(ap)
    a = ap.parse_args(argv)
    R.apply_defaults("vit", a)
    if R.no_plan(a, a.capture):
        return 2
    os.environ.setdefault("KV_ARENA_GB", "0")
    if R.busy(a):
        return 2
    from perseus._paths import resolve
    if a.plan:
        a.plan = resolve(a.plan)
    over = R.arm(a, DEFAULT_CONFIGS)
    from perseus.impl import config, fakecap
    from perseus.impl.layout import Dims

    from . import weights as V
    from .model import VitPrefill
    extra = set()
    if switch("PF_ATTN", "") == "ccmm":
        from perseus.impl import sinc_mha
        extra = sinc_mha.rot_steps(2) | {16, -16}
    inf, sess = R.twin(Dims.gpt2(), over, extra=extra)
    store = V.VitStore()
    model = VitPrefill(inf, store, config.load_configs(a.configs), core=fakecap.core, n_layers=a.layers,
                       profile=a.profile)
    R.start_capture(a, model)
    if a.plan and a.fake:
        model.load_plans(a.plan, range(model.n_layers + 1))
    os.environ.setdefault("STEPS_T", "128")
    os.environ["MULTI_T"] = str(V.T)
    files = sorted(glob.glob(os.path.join(a.images, "*")))[:a.n]
    t_pre = time.time()
    model.preload_prefill()
    ce = R.prepare_engines(model)
    if ce is not None:
        print(f"[vit] ccmm keys + calibration c_unit={ce.c_unit} land={ce.land}", flush=True)
    print(f"[vit] T={V.T} layers={model.n_layers} images={len(files)} weights ready {time.time() - t_pre:.1f}s "
          f"capture={a.capture} plan={a.plan}", flush=True)
    names = store.config.get("id2label", {})
    rc = _fake(a, model, files, names) if a.fake else _planned(a, model, files, names, results)
    model.close()
    sess.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
