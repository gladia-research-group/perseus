"""Teacher-forced Llama decode from primitives: one encrypted forward per position after the BOS
prefix, logits decrypted and gated against the exact fp32 model.

    .venv/bin/python -m perseus.decoder.run_decode --tokens 8 \
        [--capture graphs/llama31_8b_decode] [--plan bootstrap_placements/llama31_8b_decode]

The GPU must be free of other processes (the run refuses otherwise; --force)."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from perseus.settings import switch, switch_on
from . import env

DEFAULT_CONFIGS = "configs/model/approximation/llama31_8b_n32/configs.json"

def plan_config(plan):
    """The session Config of a planned run: the Llama decode preset, the plan's stamp, its runtime= switches the
    Config has fields for (the rest is listed: old-stack levers without meaning here)."""
    import shlex
    from perseus import _pc, config as pcfg
    cfg = pcfg.preset("n32_llama_decode")
    stamp = pcfg._plan_stamp(plan)
    if stamp is not None:
        cfg = cfg.overlay(stamp)
    line = pcfg._plan_cmd(plan).get("runtime", "")
    rt, _pl, rest = _pc.Config.split_legacy_env(dict(kv.split("=", 1) for kv in shlex.split(line)))
    if rest:
        print(f"[llama] runtime switches without a Config field (not applied): {' '.join(sorted(rest))}", flush=True)
    # PC_BTS_EM_LOW binds no plan (landings, levels and keys stay): the process environment sets it over the plan's
    low = os.environ.get("PC_BTS_EM_LOW")
    return cfg.overlay(rt) if low is None else cfg.overlay(rt).overlay(_pc.Config.split_legacy_env({"PC_BTS_EM_LOW": low})[0])


def logits_of(fhe, tiles, dims, vocab):
    """The LM head tiles (complex: two vocab tiles on the real / imaginary axis) decrypted into logits."""
    import numpy as np
    from perseus.impl.layout import decode_linear_output
    N, out = dims.N, []
    for t in tiles:
        cv = np.asarray(fhe.decrypt_slots_complex(t))
        out += [decode_linear_output(cv.real, N, dims.hid, N), decode_linear_output(cv.imag, N, dims.hid, N)]
    return np.concatenate(out)[:vocab]


def write_results(path, res, **shared):
    """A line per position: its verdict against the plaintext model, its time, and what the run had in common."""
    import json
    from perseus.verify.receipt import switches
    with open(path, "w") as f:
        for r in res:
            row = {k: r[k] for k in ("pos", "top1", "ref", "ref_rank", "cutmax", "token_s") if k in r}
            f.write(json.dumps({**row, "kl": float(r["kl"]), "hit": bool(r["hit"]), **shared, "switches": switches()}) + "\n")


FB_VARIANT = "block_0_feedback"      # block 0 for a fed-back token (its plan: make_plan.sh's feedback stage)


def server_token(run, t, rows, **entry):
    """Token t on the server: the forward, and the encrypted argmax when the run has it, drained on the device. Returns
    (the logits' registers, the one-hot's or None, host times + `token_s`): `token_s` is the time every generative model
    reports, without the client's encryption of a teacher-forced input, its decryptions and the next token's lookup."""
    tt = time.time()
    regs, info = run.token(t, rows, **entry)
    z = run.argmax(t) if run.argmax_stage else None
    run.fhe.device_sync()
    return regs, z, {**info, "token_s": time.time() - tt - info["enc_s"]}


def streamed_run(a, twin, lw, plan, *, log=print):
    """The planned run on the new runtime (impl.driver.StreamedPlannedRun) of the twin's model: streamed weights
    (every linear's float32 coefficient rows pinned on the host, one block's in a device frame), K/V in pinned units
    from the BOS prefix, one program class per stream structure."""
    from perseus import _pc
    from perseus.impl.driver import Recorder, StreamedPlannedRun
    n = twin.n_layers
    n_total = int(lw.store.config["num_hidden_layers"])
    # the server's loop: `argmax` runs the encrypted argmax after the tail, `generate` its token's embedding fed back too
    generate = getattr(a, "generate", False)
    argmax = generate or getattr(a, "argmax", False)
    if generate:
        from perseus.transformer.generate import GenRecorder as Recorder
    rec = Recorder(twin, n)
    rec.first = 1
    labels = [f"block_{b}" for b in range(n)] + [f"block_{n_total + i}" for i in range(1 + argmax + generate)]
    names = [x for x in lw.linear_names(n_total) if not x.startswith("b") or int(x[1:].split(".")[0]) < n]
    for b in range(n):      # the slot cache entries the streams below mmap: built here on a fresh cache
        lw.block(b)
    lw.lm_tiles(paired=lw.packing == "cachemir_complex")
    if generate:
        from .argmax import embed_names, embed_tiles
        embed_tiles(lw, attach=lambda lin, _name: lin)
        names += embed_names(lw)
    streams = {x: int(np.load(lw.dir / f"{x}.npy", mmap_mode="r").shape[0]) for x in names}

    def prefix(b):
        pk = twin.prefix_caches()[b]
        out = {f"kb.{j}": v for j, v in enumerate(pk.k_buckets)}
        out.update({f"kp.{j}": v for j, v in enumerate(pk.k_pend)})
        out.update({f"vb.{j}": v for j, v in enumerate(pk.v_buckets) if v is not None})
        if pk.k_ref is not None:
            out["kref"] = pk.k_ref
        return out

    def routes_for(pos):
        r = twin.routes_for(pos)
        return set() if r is None else set(r[1])
    cfg = plan_config(plan)
    cfg["exec.use_graphs"] = bool(a.graphs)
    keys = _pc.KeySource.generate([], conj=True, layout=a.key_layout)
    work = a.work_dir or os.path.join(switch("PC_WORK_DIR", "/tmp"), f"m9e_decode_{os.getpid()}")
    d = twin.rt.dims
    size = {"hidDim": d.hid, "dim": d.dim, "numHeads": d.H, "numHeadsReal": d.H_real, "expDim": d.E,
            "expanded": d.E_real, "seqLen": 1024}
    windows = getattr(a, "windows", None)
    run = StreamedPlannedRun(rec, plan, cfg, labels, keys, work_dir=work, streams=streams, stream_rows=lw.coeff_rows,
                             prefix=prefix, input_vec=lw.embedding, routes_for=routes_for, stc_cache=a.stc_cache,
                             size=size, base_routes=(d.tH, 1), slim=not (a.debug_blocks or a.tap_block is not None), log=log,
                             schedule=getattr(a, "schedule", "siblings"), plan_windows=windows,
                             pt_cache=bool(getattr(a, "pt_cache", 0)), argmax=argmax,
                             variants={FB_VARIANT: 0} if generate else None)
    run.debug = a.debug_blocks or a.tap_block is not None
    run.tail = n == n_total
    if a.tap_block is not None:
        run.tap = (a.tap_token, a.tap_block)
        run.tap_steps = {x for x in a.tap_steps.split(",") if x}
    return run


def _planned(a, toks, gt, lw, cfgs, dims, store):
    """PLANNED on the new runtime: setup (record every token, compile the classes, session, weights, prefix), then
    the decode loop, logits decrypted per token."""
    from perseus._paths import resolve
    from perseus.impl import fakecap
    from . import argmax as AM
    from .model import LlamaModel, dist_report
    plan = resolve(a.plan)
    _, tinf = fakecap.make_session(dims, set(env.rot_steps(dims)))
    twin = LlamaModel(tinf, lw, cfgs, core=fakecap.core, n_layers=a.layers, packing=a.packing, kv_offload=False)
    twin.stream_twin()
    first = 1
    if a.plain_prefix:
        # the plain prefix: positions 0 .. N-1 from the exact model (K / V encrypted as public values), the encrypted
        # decode from N; only the program classes of positions >= N are recorded
        first = a.plain_prefix
        twin.plain_prompt = a.plain_kv
        print(f"[llama] plain prefix: positions 0..{first - 1} computed in plaintext (exact fp32 model, pre-RoPE "
              f"K / V pushed into the caches and encrypted as public values); encrypted decode from position {first}",
              flush=True)
    run = streamed_run(a, twin, lw, plan, log=lambda m: print(m, flush=True))
    run.rec.first = first
    rows = [int(x) for x in toks[first:]]
    t0 = time.time()
    if a.compile_only:
        run.prepare(rows)
        print(f"[llama] compiled {len(rows)} positions, {len(run.classes)} classes in {time.time() - t0:.0f}s", flush=True)
        return []
    run.setup(rows)
    print(f"[llama] planned setup {time.time() - t0:.0f}s", flush=True)
    vocab = int(store.config["vocab_size"])
    full = twin.n_layers == int(store.config["num_hidden_layers"])
    res = []
    b0 = run.sess.stream_stats()["bytes"]
    for t in range(len(rows)):
        pos = t + first
        regs, z, info = server_token(run, t, rows)
        td = time.time()
        lg = twin.post_logits(logits_of(run.fhe, [run.ct(r) for r in regs], dims, vocab)) if run.tail \
            else np.zeros(vocab)
        # dec_s: the client's decryption of the logits
        r = {"pos": pos, **info, "dec_s": round(time.time() - td, 3),
             "top1": int(np.argmax(lg)), "logits": lg}
        if z is not None:
            zdec = AM.decode(run.fhe, [run.ct(x) for x in z], dims, vocab)
            r.update(cutmax=int(np.argmax(zdec)), z_mass=float(zdec.max()))
        st = run.sess.stream_stats()
        r["pcie_gb"] = (st["bytes"] - b0) / 2**30
        b0 = st["bytes"]
        if gt is not None and full and pos < len(gt):
            r.update(dist_report(lg, np.asarray(gt[pos])))
        res.append(r)
        if run.tap and run.tap[0] == t:
            for nm, err, den in run.tap_report():
                print(f"[llama:tap] {nm}: rel {err:.3g} (max {den:.3g})", flush=True)
        line = (f"[llama] pos{pos} top1={r['top1']} token={r['token_s']:.2f}s (record {r['record_s']} patch "
                f"{r['patch_s']} issue {r['issue_s']} enc {r.get('enc_s')} dec {r['dec_s']}) class={r['class']} "
                f"staged={r['staged']} pcie={r['pcie_gb']:.2f}GB")
        if z is not None:
            line += f" cutmax={r['cutmax']} {'OK' if r['cutmax'] == r['top1'] else 'MISS'} z_mass={r['z_mass']:.4f}"
        if "kl" in r:
            line += f" ref={r['ref']} rank={r['ref_rank']} KL={r['kl']:.4g} {'OK' if r['hit'] else 'MISS'}"
        print(line, flush=True)
    if a.results:
        free, total = run.fhe.mem_info()
        c0 = run.classes[0]
        write_results(a.results, res, plan=[d for _b, d in run.plan_windows or []] or [plan], keys=run.key_manifest(),
                      gpu_gb=(total - free) / 2**30, bts=sum(p.n_bootstraps for k, p in c0["progs"].items()
                                                              if k not in run.variants and k != run.n + 2))
    st = run.sess.stream_stats()
    print(f"[llama] planned stats {run.sess.planned_stats()} stream {st}", flush=True)
    run.close()
    return res


def main(argv=None):
    from perseus.runner.env import gpu_busy
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=8, help="encrypted positions after the BOS prefix")
    ap.add_argument("--plain-prefix", type=int, default=0, metavar="N",
                    help="planned: positions 0..N-1 computed in plaintext (exact fp32 model), their K / V pushed into "
                         "the caches and encrypted as public values; the encrypted decode runs positions N..--tokens")
    ap.add_argument("--window", default="0", help="openwebtext window index (or a .npy of token ids)")
    ap.add_argument("--window-tokens", type=int, default=128, help="the length of the indexed --window")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--device", type=int, default=None,
                    help="GPU index (default: the first of CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--configs", default=None, help="default: the plan's configs= line, else the model's (arch.MODELS)")
    ap.add_argument("--model", default=None,
                    help="arch.MODELS alias (llama31_8b, gemma2_2b) or HF name (default $PERSEUS_DECODER, else Llama-3.1-8B)")
    ap.add_argument("--capture", default=None, help="graph dir: capture block graphs at the first position")
    ap.add_argument("--argmax", action="store_true",
                    help="the server's encrypted argmax after every token, in its time (captures: the feedback stage too)")
    ap.add_argument("--structure-only", action="store_true",
                    help="capture without the per-node magnitude decrypts; fill them with capture_mags.py")
    ap.add_argument("--plan", default=None, help="plan dir: run under block_<b>_placement.json")
    ap.add_argument("--legacy-plan", action="store_true",
                    help="keep the previous Llama decode plan on one RTX PRO 6000 Blackwell Server Edition")
    ap.add_argument("--plan-windows", default=None, metavar="B1:DIR1,B2:DIR2,...",
                    help="planned: a plan per position window (DIRi serves the positions below Bi), the plans sharing "
                         "one runtime (only their magnitudes differ); --plan defaults to the first window's")
    ap.add_argument("--packing", choices=("cachemir", "cachemir_complex"), default="cachemir_complex")
    ap.add_argument("--cpp-bootstrap", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--kv-offload", action=argparse.BooleanOptionalAction, default=True,
                    help="park K/V caches in the pinned KV arena (default: resident K/V leave ~16 GB free and the "
                         "decode turns host-bound, ~2.5x slower)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fake", action="store_true", help="capture on the numpy fake (perseus.impl.fakecap): no GPU")
    ap.add_argument("--cpu", action="store_true", help="the encrypted run on the host device (PERSEUS_DEVICE=cpu): the GPU kernels' results, on the CPU")
    ap.add_argument("--fake-kl", action="store_true",
                    help="with --fake: compute the fp32 oracle on the CPU when not cached (KL / top-1 per position)")
    ap.add_argument("--tap-blocks", default="", help="blocks whose sub-steps are tapped too (comma list)")
    ap.add_argument("--taps", default=None, help="decrypt every block output; save {pos_block: vec} to this .npz")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--no-coeff-rows", action="store_true",
                    help="encode the weight plaintexts from their slot vectors (not the pinned coefficient rows)")
    ap.add_argument("--graphs", action="store_true", help="planned: CUDA graphs per block (default eager replay)")
    ap.add_argument("--key-layout", default=None, choices=("dense", "packed"), help="default by card: defaults.apply_card")
    ap.add_argument("--stc-cache", type=int, default=None, help="default by model and card: defaults.apply_card")
    ap.add_argument("--schedule", choices=("siblings", "program", "lockstep"), default="siblings",
                    help="planned: op order before K-batching (siblings, as the prefills: refresh pairs (PC_BTS_PAIR) "
                         "and independent rotate-sum / relinearization siblings in one K-batch)")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--pt-cache", type=int, default=int(switch("PC_PT_CACHE", "1") or 0),
                    help="planned: every position's plaintexts staged at setup, none encoded in a token (default 1; 0 = off)")
    ap.add_argument("--compile-only", action="store_true", help="planned: record and compile every position, no GPU")
    ap.add_argument("--results", default=None, help="one JSON line per position here (`perseus run` reads them)")
    ap.add_argument("--debug-blocks", action="store_true", help="planned: decrypt every block output vs the twin")
    ap.add_argument("--tap-block", type=int, default=None, help="planned debug: block whose intermediates (token 0) are compared with the twin")
    ap.add_argument("--tap-steps", default="", help="with --tap-block: every output of these steps (comma list)")
    ap.add_argument("--tap-token", type=int, default=0,
                    help="with --tap-block: the token (position - 1) tapped; the first token of its program class")
    a = ap.parse_args(argv)
    if a.cpu:
        os.environ["PERSEUS_DEVICE"] = "cpu"
    from . import hf
    from .arch import model_entry
    hf.select(a.model)
    entry = model_entry(hf.NAME)
    from perseus._paths import resolve
    from perseus.defaults import apply_card, apply_env, decode_windows, LLAMA_SINGLE_REFRESH
    apply_env(entry.windows if entry else "llama_decode")
    apply_card(entry.windows if entry else "llama_decode", a)
    a.windows = None
    if a.plan_windows:
        from perseus.impl.driver import parse_plan_windows
        a.windows = [(b, resolve(d)) for b, d in parse_plan_windows(a.plan_windows)]
    elif a.plan is None and not (a.fake or a.capture):
        a.windows = [(b, resolve(d)) for b, d in (decode_windows(entry.windows, a) if entry else None) or []] or None
    if a.windows and a.plan is None:
        a.plan = a.windows[0][1]
    if a.plan:
        plans = {os.path.realpath(resolve(d)) for d in [a.plan, *(d for _, d in a.windows or [])]}
        if os.path.realpath(resolve(LLAMA_SINGLE_REFRESH)) in plans:
            if len(plans) != 1:
                ap.error("the single-refresh plan cannot share a V cache with other plans")
            print("[llama] single-refresh decode, folded V cache", flush=True)
    if not a.configs:
        if entry is None:
            print(f"{hf.NAME}: no shipped configs (arch.MODELS); pass --configs", file=sys.stderr)
            return 2
        a.configs = entry.configs
        from perseus._paths import resolve
        cmd = os.path.join(resolve(a.plan), "PLAN_CMD.txt") if a.plan else ""
        if cmd and os.path.exists(cmd):
            for line in open(cmd).read().splitlines():
                if line.startswith("configs="):
                    a.configs = line[len("configs="):].split()[0]
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)    # kill -USR1 <pid>: a stack dump

    busy = None if a.fake or a.compile_only else gpu_busy(a.device)
    if busy and not a.force:
        print(f"GPU {a.device} has other processes: {busy}; refusing (use --force)", file=sys.stderr)
        return 2
    from . import env
    from . import weights as W
    from .config import load_configs

    if a.argmax and a.plan and not a.fake:
        stage = f"block_{int(W.SafetensorsStore(hf.NAME).config['num_hidden_layers']) + 1}_placement.json"
        lack = [d for d in dict.fromkeys([a.plan] + [d for _, d in a.windows or []])
                if not os.path.exists(os.path.join(resolve(d), stage))]
        if lack:
            print(f"--argmax: no argmax stage ({stage}) in {', '.join(map(str, lack))}", file=sys.stderr)
            return 2

    if a.window.endswith(".npy"):
        toks = np.load(a.window)
        toks = toks if toks.ndim == 1 else toks[0]
    else:
        toks = hf.text_windows(int(a.window) + 1, a.window_tokens)[int(a.window)]
    toks = toks[:a.tokens + 1]
    store = W.SafetensorsStore(hf.NAME)
    cache = os.path.join(switch("HF_HOME", "."), "perseus", "llama_oracle",
                         f"{store.fingerprint()}_{abs(hash(tuple(int(t) for t in toks))) % 10**12}.npy")
    dev = env.gpt2_env.physical_device(a.device)
    if switch("PC_REMOTE_DEVICE"):   # the remote refresh device (an ordinal after `dev`) stays visible
        dev = ",".join([dev] + [d for d in switch("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip() and d.strip() != dev])
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if a.fake or a.compile_only else dev
    if a.compile_only:
        gt = None
    elif not a.fake:
        gt = hf.oracle_logits(toks, cache)   # before the session: the fp32 model needs the GPU
    else:   # the fake's approximation error: against a cached oracle, or one --fake-kl computes on the CPU
        gt = hf.oracle_logits(toks, cache, device="cpu") if a.fake_kl or os.path.exists(cache) else None
    a.plain_kv = None
    if a.plain_prefix:
        # a fake run from a plain prefix decodes (and captures) its first position alone: the magnitudes of a late
        # position at the cost of one
        if not (a.fake or a.plan):
            print("--plain-prefix: planned device runs or fake runs only", file=sys.stderr)
            return 2
        a.plain_kv = hf.prompt_kv(toks, a.plain_prefix, cache[:-4] + f"_pkv{a.plain_prefix}.npz",
                                  device="cpu" if a.fake or a.compile_only else "cuda")

    over = {**env.plan_runtime(a.plan, "n32"), "LLAMA_PACKING": a.packing,
            **dict(kv.split("=", 1) for kv in a.set)}
    if a.kv_offload and "KV_ARENA_GB" not in over:
        over["KV_ARENA_GB"] = switch("LLAMA_KV_ARENA_GB", "56")     # the offloaded K/V of 32 layers
    if a.capture:
        os.environ["FHE_GRAPH_DIR"] = a.capture
        # the first encrypted position is 1 (the BOS prefix is plaintext), or the plain prefix's length
        os.environ.setdefault("FHE_GRAPH_CAPTURE_TOKEN", str(a.plain_prefix or 1))
    cfgs = load_configs(a.configs)
    dims = W.llama_dims(store.config)
    for k, v in env.dims_env(dims).items():        # the plan's runtime= line and --set win
        over.setdefault(k, v)
    t0 = time.time()
    if not a.fake:
        # the new runtime runs planned only: every block a compiled Program, its per-position stream recorded on
        # the CPU twin (impl.driver.StreamedPlannedRun)
        if not a.plan or a.capture:
            print("the device path runs planned (--plan); capture with --fake", file=sys.stderr)
            return 2
        from perseus.impl import fakecap
        env.export_env(a.device, chain="n32", **{"CKKS_COMPLEX": "1", **over})
        fakecap.session_env(env.ENV, {"CKKS_COMPLEX": "1", **over})
        lw = W.LlamaWeights(store, cfgs, a.configs, dims, a.packing)
        res = _planned(a, toks, gt, lw, cfgs, dims, store)
        if a.compile_only:
            return 0
        kls = sorted(r["kl"] for r in res if "kl" in r)
        hits = sum(1 for r in res if r.get("hit"))
        tok_s = sorted(r["token_s"] for r in res)
        steady = sorted(r["token_s"] for r in res[1:]) or tok_s
        print(f"[llama] SUMMARY positions={len(res)} top1={hits}/{len(res)} "
              f"medianKL={kls[len(kls) // 2] if kls else float('nan'):.4g} maxKL={kls[-1] if kls else float('nan'):.4g} "
              f"median_token_s={tok_s[len(tok_s) // 2]:.3f} steady_median_s={steady[len(steady) // 2]:.3f} "
              f"pcie_gb_per_token={sorted(r['pcie_gb'] for r in res)[len(res) // 2]:.2f} wall={sum(r['token_s'] for r in res):.0f}s")
        if a.argmax:
            med = float(np.median([r["token_s"] for r in res[1:] or res]))
            print(f"[llama] ARGMAX same as the decrypted top-1 {sum(r['cutmax'] == r['top1'] for r in res)}/{len(res)} "
                  f"min z_mass={min(r['z_mass'] for r in res):.4f} steady median token={med:.3f}")
        return 0
    if a.fake:
        from perseus.impl import fakecap
        env.export_env(a.device, chain="n32", **{"CKKS_COMPLEX": "1", **over})
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        fakecap.session_env(env.ENV, {"CKKS_COMPLEX": "1", **over})
        _, inf = fakecap.make_session(dims, set(env.rot_steps(dims)))      # the GPU session's keys exactly
        sess = fakecap.FakeSession(inf)
    else:
        sess = env.open_session(dims, a.device, complex_payload=True, **over)
        inf = sess.inf
        env.bootstrap_setup(inf.fhe, over, cpp_bootstrap=a.cpp_bootstrap)
    print(f"[llama] session {time.time() - t0:.0f}s", flush=True)
    missing = [] if a.fake else env.rotation_audit(inf.fhe, dims)
    if missing:
        print(f"rotation keys missing: {missing}", file=sys.stderr)
        return 3
    from perseus import _pc as _core
    from .model import LlamaModel
    lw = W.LlamaWeights(store, cfgs, a.configs, dims, a.packing,
                        pinned=None if (a.no_coeff_rows or a.fake) else _core.pinned_empty)
    model = LlamaModel(inf, lw, cfgs, core=fakecap.core if a.fake else _core, n_layers=a.layers,
                       packing=a.packing, profile=a.profile, kv_offload=a.kv_offload)
    print(f"[llama] model {time.time() - t0:.0f}s", flush=True)
    model.preload()
    print(f"[llama] session+weights {time.time() - t0:.0f}s; decode {len(toks) - 1} positions, "
          f"layers={model.n_layers} packing={a.packing} capture={a.capture} plan={a.plan}", flush=True)
    if a.capture:
        model.set_capture(a.capture)
        if a.structure_only:
            inf.fhe.magnitude_suppressed = True
    if a.plan:
        model.load_plans(a.plan)
    if switch_on("LLAMA_GC_FREEZE"):
        import gc
        gc.collect(); gc.freeze(); gc.disable()
    if a.taps:
        model.taps = {}
        model.tap_blocks = tuple(int(b) for b in a.tap_blocks.split(",")) if a.tap_blocks else ()

    def _cuda_profile_range(pos):
        """CUDA_PROFILE_POS=p: the cudaProfiler range covers position p + 1 (for nsys --capture-range)."""
        p = int(switch("CUDA_PROFILE_POS", "0") or 0)
        if p and pos in (p, p + 1):
            import ctypes
            rt = ctypes.CDLL("libcudart.so")
            (rt.cudaProfilerStart if pos == p else rt.cudaProfilerStop)()

    def on_token(r):
        line = (f"[llama] pos{r['pos']} top1={r['top1']} decode={r['decode_s']:.1f}s bts={r['bootstraps']}")
        if "kl" in r:
            line += f" ref={r['ref']} rank={r['ref_rank']} KL={r['kl']:.4g} {'OK' if r['hit'] else 'MISS'}"
        for k in ("free_gb", "rss_gb", "cpu_s"):
            if k in r:
                line += f" {k}={r[k]}"
        if switch_on("LLAMA_KV_LEVELS"):
            cts, _ = model.kv[0].cts("")
            line += f" kv0={sorted({(model.rt.ops.level(c), model.rt.ops.noise_deg(c)) for c in cts})}"
        if r.get("masks"):
            m = r["masks"]
            line += f" masks={m.get('adopted', 0)}/{m.get('evicted', 0)}/{m.get('misses', 0)}"
        if switch("FIDESLIB_POOL_TRACE") and hasattr(_core, "gpu_pool_trace"):
            for site, nb in _core.gpu_pool_trace(6)[:8]:
                line += f"\n  [trace] {nb / 2**30:.2f} GB  {site[:260]}"
        print(line, flush=True)
        _cuda_profile_range(r["pos"])
        if a.profile and hasattr(model.rt.ops, "report_steps"):
            print("[llama] steps: " + " | ".join(t.split("%")[0].strip() for t in model.rt.ops.report_steps(1).split("\n")[:8]), flush=True)
            print("[llama] primitives: " + " | ".join(t.split("%")[0].strip() for t in model.rt.ops.report(10).split("\n")[:10]), flush=True)
            if switch("LLAMA_PROFILE_STEPS"):
                for st in sorted(model.rt.ops.t_step, key=lambda k: -model.rt.ops.t_step[k]):
                    print(f"[llama] step {st}: " + model.rt.ops.report_step_split(st, 1, 6), flush=True)
            model.rt.ops.reset()

    t1 = time.time()
    start = None
    if a.plain_kv is not None:
        model.plain_prompt = a.plain_kv
        model.start()
        start = a.plain_prefix
    res = model.run_decode(toks, gt if model.n_layers == int(store.config["num_hidden_layers"]) else None,
                           on_token=on_token, start=start, argmax=a.argmax)
    if a.results:
        write_results(a.results, res)
    kls = sorted(r["kl"] for r in res if "kl" in r)
    hits = sum(1 for r in res if r.get("hit"))
    print(f"[llama] SUMMARY positions={len(res)} top1={hits}/{len(res)} "
          f"medianKL={kls[len(kls) // 2] if kls else float('nan'):.4g} maxKL={kls[-1] if kls else float('nan'):.4g} "
          f"deliberate_bts={model.rt.ops.n_bootstraps} total_bts={getattr(inf.fhe, 'total_bootstraps', None)} "
          f"wall={time.time() - t1:.0f}s")
    if a.profile:
        print("[llama] time split:\n" + model.rt.ops.report())
    if a.taps:
        np.savez(a.taps, **{f"p{p}_b{b}": v for (p, b), v in model.taps.items()})   # b: block or "<b>.<site>"
    model.close()
    sess.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
