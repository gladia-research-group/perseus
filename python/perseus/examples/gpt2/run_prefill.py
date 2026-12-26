"""GPT-2 prefill from primitives: T prompt positions through the blocks, logits gated against the oracle.

    .venv/bin/python -m perseus.examples.gpt2.run_prefill --fake --tokens 64 --capture graphs/<name>
    tools/gpu.sh <log> .venv/bin/python -m perseus.examples.gpt2.run_prefill --tokens 128 \
        --plan bootstrap_placements/gpt2_prefill128 --check

The device path runs planned only (impl.prefill.PlannedPrefill): the forward's op stream recorded once on the CPU
twin, every block a compiled Program run in Rust, the PCMM linears served by the session's PCMM engine.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from perseus.runner import whole_input as R
from perseus.settings import switch


def _step_profile_map(work, labels):
    """PC_STEP_PROFILE_MAP=<json> (with PC_STEP_PROFILE=1): write the recorded blocks' {label: {var: step}} there; the
    replay's profile then books time by graph step (diagnostic)."""
    out = switch("PC_STEP_PROFILE_MAP", "")
    if not out:
        return
    import json
    m = {}
    for lab in labels:
        g = os.path.join(work, lab, "graph.json")
        if os.path.exists(g):
            m[lab] = {n["output"]: (n.get("step") or "?").split(".", 1)[-1] for n in json.load(open(g))["nodes"]}
    with open(out, "w") as f:
        json.dump(m, f)


def _verdict(a, logits, gt):
    """(per-position rows, summary) of the decrypted logits: the whole prompt's, the last position's with --tail."""
    from perseus.transformer.report import report
    return report(logits, gt[-1:] if a.tail else gt)


def _passed(a, model, out):
    ok = model.n_layers != 12 or (out["top1"] >= 0.9 * (1 if a.tail else a.tokens) and out["medianKL"] < 0.1)
    print("[prefill] PASS" if ok else "[prefill] FAIL")
    return ok


def _kl_line(rows):
    print("[prefill] per-position KL " + " ".join(f"{r['kl']:.3g}" for r in rows), flush=True)


def _warm_up(a, run, rows, wpe):
    """GPT2_PF_WARMUP (default 1; 0 = time the cold first pass, "same" = warm on the timed prompt): one untimed forward
    of another prompt of the same length first (the same tokens with positions 1.. reversed, the position embeddings
    kept in place)."""
    warm = switch("GPT2_PF_WARMUP", "1")
    if warm not in ("", "0"):
        tok = np.asarray(rows) - wpe
        if warm != "same":
            tok[1:] = tok[1:][::-1].copy()
        t_w = time.time()
        run.run(vals=run.input_values(tok + wpe))
        run.fhe.device_sync()
        print(f"[prefill] warm-up forward (other prompt) {time.time() - t_w:.2f}s", flush=True)
    return warm


def _planned(a, model, store, rows, gt, ref, results=None):
    """PLANNED on the new runtime (impl.prefill.PlannedPrefill): record + compile + session, then `--repeat` timed
    forwards (each: block 0's inputs encrypted, every block issued, the device drained); gated on the last one."""
    from perseus import config as pcfg
    from perseus.impl.prefill import PlannedPrefill
    from perseus.transformer import weights
    from perseus.transformer.report import max_error

    from .prefill import plain_logits
    cfg = pcfg.plan_runtime(a.plan, "n32", base=pcfg.preset("n32_gpt2_prefill"))
    cfg["exec.use_graphs"] = bool(a.graphs)
    args, kw = R.planned_args(a, "m8_prefill", config=cfg)
    run = PlannedPrefill(model, *args, **kw, schedule=a.schedule)
    t_set = time.time()
    if a.compile_only:
        run.prepare(rows)
        progs = [run.progs[lab] for lab in run.labels]
        print(f"[prefill] compiled {len(progs)} blocks: record {run.record_s:.1f}s compile {run.compile_s:.1f}s; "
              f"{sum(p.n_bootstraps for p in progs)} refresh sites, {sum(p.n_launches for p in progs)} launches, "
              f"registers {run.n_regs}", flush=True)
        for lab in run.labels[:2]:
            print(f"[prefill] {lab} refresh batching (k_max, launches, sizes, per route): {run.progs[lab].bts_batches}",
                  flush=True)
        return 0
    run.setup(rows)
    _step_profile_map(kw["work_dir"], run.labels)
    bts = R.sites(run)
    free0 = R.free_gb(run)
    print(f"[prefill] planned setup {time.time() - t_set:.1f}s; {bts.refreshes} refresh sites + {bts.outputs} PCMM outputs "
          f"({bts.finishes} linears) = {bts.total} bts; device free {free0:.2f} GB", flush=True)
    warm = _warm_up(a, run, rows, np.asarray(store.tensor(weights.WPE)[:a.tokens]))
    walls, frees = [], []
    for k in range(max(1, a.repeat)):
        f = R.forward(run)
        walls.append(f.wall)
        frees.append(f.free)
        mm = [(b, i["meta_mismatches"], i["first_mismatches"][:2]) for b, i in enumerate(f.info) if i["meta_mismatches"]]
        if a.check_meta:
            print(f"[prefill] metadata vs compile: {f.mismatches} mismatches {mm[:3]}", flush=True)
        print(f"[prefill] forward {k}: wall {f.wall:.2f}s ({f.wall / a.tokens:.3f} s/tok), host issue {f.host:.2f}s, "
              f"served {''.join(i['served'][0] for i in f.info)}, free {f.free} GB", flush=True)
    wall = sorted(walls)[len(walls) // 2]
    if switch("PF_GRAPH_VERIFY") and a.graphs:
        run.verify_graphs()     # graph replay vs eager on one encryption, every stage's output compared
    if ref is not None:
        for b in range(model.n_layers):
            print(f"[prefill] block {b} {max_error(run.hidden(b), ref[b], 'pos')}", flush=True)
    h = run.hidden()
    out = {"wall": wall}
    if model.n_layers == 12:
        rows_, s = _verdict(a, plain_logits(store, h[-1:] if a.tail else h), gt)
        out.update(s)
        _kl_line(rows_)
    st = run.sess.pcmm_stats() if bts.finishes else {}
    print(f"[pcmm] calls={st.get('calls')} keygen={st.get('keygen_s', 0):.1f}s linears={st.get('linears')} "
          f"missing={st.get('missing')}; planned {run.sess.planned_stats()}", flush=True)
    print(f"[prefill] SUMMARY T={a.tokens} wall={wall:.2f}s per_token={wall / a.tokens:.3f}s bts={bts.total} "
          f"top1={out.get('top1')}/{a.tokens} medianKL={out.get('medianKL', float('nan')):.4g} "
          f"maxKL={out.get('maxKL', float('nan')):.4g} free={frees}GB (setup {free0:.2f}) walls={[round(w, 2) for w in walls]} "
          f"warmup={warm}",
          flush=True)
    ok = _passed(a, model, out)
    if results is not None:
        results({**out, "walls": walls, "free_gb": frees, "bts": bts.total, "pcmm_calls": st.get("calls")})
    run.close()
    return 0 if ok else 1


def _set_taps(a, model, store, rows):
    """--taps: block 0's sub-steps against the float64 model's (the token layout only)."""
    from perseus.impl.prefill import Chunks
    from perseus.transformer.dense import tap_rows

    from .prefill import block0_taps
    d = model.rt.dims
    want = block0_taps(store, rows, d)
    chk, done = Chunks(a.tokens, d.t), set()

    def tap(name, cts):
        if name in want and name not in done:
            done.add(name)
            got = tap_rows(model.rt, cts, chk, want[name].shape[1])
            err = np.abs(got - want[name]).max(1)
            print(f"[tap] {name}: maxerr {err.max():.3g} at pos {int(err.argmax())} |x| {np.abs(want[name]).max():.3g} "
                  f"per-pos {' '.join(f'{e:.2g}' for e in err[:a.tokens])}", flush=True)
    model.rt.tap = tap


def _fake(a, model, store, rows, gt, ref):
    """The forward on the numpy fake (captures, CPU smokes)."""
    from perseus.impl.prefill import Chunks, LockstepOps
    from perseus.transformer.report import max_error

    from .prefill import plain_logits
    fhe, d = model.inf.fhe, model.rt.dims
    seen = [int(fhe.total_bootstraps)]

    def on_block(b, Xs, s):
        seen.append(int(fhe.total_bootstraps))
        line = f"[prefill] block {b} {s:.2f}s bts={seen[-1] - seen[-2]}"
        if ref is not None:
            line += " " + max_error(model.hidden(Xs, Chunks(a.tokens, d.t)), ref[b], "pos")
        print(line, flush=True)

    if a.taps and switch("PF_LAYOUT", "") != "blocked":
        _set_taps(a, model, store, rows)
    t_pre = time.time()
    model.preload_prefill()
    if R.pcmm():
        from perseus.impl.pcmm import engine
        engine(model.rt).prepare(d.dim)
    print(f"[prefill] weights ready {time.time() - t_pre:.1f}s", flush=True)
    t0 = time.time()
    Xs, ch, rec = model.prefill(rows, on_block=on_block)
    wall = time.time() - t0
    out = {"wall": wall, "bts": int(fhe.total_bootstraps)}
    if a.tail:
        from perseus.impl.head import decode_logits, decode_z
        lg = decode_logits(model.rt, model.tail_tiles, model.vocab, model.W_tile)
        rows_, s = _verdict(a, lg[None, :], gt)
        out.update(s)
        print(f"[prefill] tail: position {a.tokens - 1} KL {rows_[0]['kl']:.3g} top1 {int(np.argmax(lg))} "
              f"CutMax {int(np.argmax(decode_z(model.rt, Xs, model.vocab, model.W_tile)))}", flush=True)
    elif model.n_layers == 12:
        rows_, s = _verdict(a, plain_logits(store, model.hidden(Xs, ch)), gt)
        out.update(s)
        _kl_line(rows_)
    o = model.rt.ops
    print(f"[prefill] levels: limit={o.level_limit()} bts_out={o.bts_out()} unit={o.unit} "
          f"joint_refreshes={LockstepOps.total} deliberate={o.n_bootstraps}", flush=True)
    pc = getattr(model.rt, "pcmm", None)
    if pc is not None:
        print(f"[pcmm] calls={pc.calls} cap={pc.cap} land={pc.land} keygen={pc.keygen_s:.1f}s split->out ms: "
              + " ".join(f"{k}={v:.0f}" for k, v in zip(("rescale", "ring_switch", "mlwe", "gemm", "pack", "back"),
                                                        pc.times))
              + f" | stc_in={pc.t_in:.2f}s pcmm={pc.t_mm:.2f}s finish={pc.t_out:.2f}s", flush=True)
    print(f"[prefill] SUMMARY T={a.tokens} wall={wall:.1f}s per_token={wall / a.tokens:.3f}s "
          f"bts={out['bts']} top1={out.get('top1')}/{a.tokens} medianKL={out.get('medianKL', float('nan')):.4g} "
          f"maxKL={out.get('maxKL', float('nan')):.4g} free={rec.get('free_gb')}GB", flush=True)
    if a.profile and hasattr(o, "report"):
        print("[prefill] time split:\n" + o.report())
        print("[prefill] per step:\n" + o.report_steps(1))
    return 0 if _passed(a, model, out) else 1


def _prompt(a, store):
    """(embedding rows, reference logits): the oracle's teacher-forced prompt, or --random-ids'."""
    from perseus.transformer import weights

    from .prefill import exact_blocks, plain_logits
    os.environ.setdefault("STEPS_T", "128")
    os.environ["MULTI_T"] = str(a.tokens)
    if a.random_ids is not None:
        ids = np.random.default_rng(a.random_ids).integers(0, store.shape(weights.WTE)[0], a.tokens)
        rows = store.tensor(weights.WTE)[ids] + store.tensor(weights.WPE)[:a.tokens]
        return rows, plain_logits(store, exact_blocks(store, rows, 12)[-1])
    from . import oracle_io
    rc = oracle_io.RunConfig.from_env()
    return (np.asarray(oracle_io.read_teacher_forced_inputs(rc)[:a.tokens]),
            np.asarray(oracle_io.read_lm_head_steps(rc).logits)[:a.tokens])


def options():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--weights", default=switch("WEIGHTS_PATH"))
    ap.add_argument("--cpp-bootstrap", action="store_true")
    ap.add_argument("--taps", action="store_true", help="compare block 0's sub-steps with the float64 reference")
    ap.add_argument("--random-ids", type=int, default=None, metavar="SEED",
                    help="a random prompt (wte[ids] + wpe), gated against the float64 model instead of the oracle "
                         "(any T up to the 1024 positions)")
    ap.add_argument("--tail", action="store_true", help="the last position's encrypted tail as two more stages (ln_f + "
                                                        "LM head, then CutMax), gated on its decrypted logits")
    ap.add_argument("--repeat", type=int, default=1, help="planned: run the forward this many times (wall = median)")
    ap.add_argument("--schedule", choices=("siblings", "program", "lockstep"), default="siblings",
                    help="planned: op order before K-batching (siblings: refresh pairs (PC_BTS_PAIR) and pulled sibling "
                         "batches; lockstep: more batched refreshes)")
    R.session_options(ap, check="also compare every block with the float64 reference",
                      fake="capture on the numpy fake (perseus.impl.fakecap): no GPU")
    R.planned_options(ap, graphs="planned: capture each block as CUDA graphs (exec.use_graphs; a one-shot forward only "
                                 "pays the capture)")
    ap.set_defaults(configs=switch("CONFIGS_PATH"))
    return ap


def main(argv=None, results=None):
    a = options().parse_args(argv)
    R.apply_defaults("gpt2_prefill", a, a.tokens)
    # prefill K / V stay on the device: a pinned KV arena would only lock host memory
    os.environ.setdefault("KV_ARENA_GB", "0")
    if R.busy(a):
        return 2
    from perseus.runner import env
    # the prefill keeps the composite GELU its plans were cut for
    over = R.arm(a, env.CONFIGS_N32_LEGACY, keep_visible=False)
    if R.no_plan(a, a.capture):
        return 2
    from perseus.impl import config, fakecap
    from perseus.impl.layout import Dims
    from perseus.transformer import weights

    from .prefill import Gpt2Prefill, exact_blocks
    d = Dims.gpt2()
    inf, sess = R.twin(d, over, blocked=switch("PF_LAYOUT", "") == "blocked")
    store = weights.RawStore(a.weights)
    model = Gpt2Prefill(inf, store, config.load_configs(a.configs), core=fakecap.core, n_layers=a.layers,
                        profile=a.profile)
    model.with_tail = a.tail
    R.start_capture(a, model)
    if a.plan and a.fake:
        model.load_plans(a.plan, argmax_blocks=False)
    rows, gt = _prompt(a, store)
    ref = exact_blocks(store, rows, model.n_layers) if a.check else None
    print(f"[prefill] T={a.tokens} layers={model.n_layers} cts={(a.tokens + 2 * d.t - 1) // (2 * d.t)} "
          f"capture={a.capture} plan={a.plan}", flush=True)
    rc = (_fake(a, model, store, rows, gt, ref) if a.fake
          else _planned(a, model, store, rows, gt, ref, results))
    model.close()
    sess.close()
    return rc


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)


if __name__ == "__main__":
    sys.exit(main())
