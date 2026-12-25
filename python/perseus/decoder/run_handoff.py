"""Encrypted prefill of T prompt tokens, its K / V handed to the decode's caches (perseus.impl.handoff), then N
decoded positions, logits gated against the fp32 model.

    .venv/bin/python -m perseus.decoder.run_handoff --tokens 127 --generate --decode 16

--generate is non-interactive inference: the client encrypts the prompt and decrypts the answer, and the server chooses
every token itself (encrypted argmax) and feeds its embedding back. Without it the decode is teacher-forced on the window.

prefill128 exports K at (38, 1), V at (36, 1) on its chain (n32a4), the decode's (n32sph) imports them at (40, 1) /
(38, 1) (import_level: an exact modulus switch, handoff.chain_switch). The hand-off refreshes them once
(handoff.refresh_kv), so they enter the decode where its own cache writes do and its shipped window plans run.
--handoff-only checks the hand-off itself.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from perseus.settings import switch, switch_on


def handoff_keys(dims):
    """Rotation steps the hand-off's moves decompose over (impl.handoff.rot_any: one key, else two): every shift
    8g - 1 - 64c + 32m - 128b of the blocked prefill's chunks lies in [-208, 240] and is 16q + r, |r| < 16."""
    return sorted({16 * q for q in range(-13, 16) if q} | {r for r in range(-15, 16) if r})


def _setup_line(hstate, log):
    """The hand-off's one-offs (kv_init), timed apart from it, and its per-block times."""
    su, per = hstate.get("setup", {}), hstate.get("per", [])
    log(f"[handoff] hand-off setup {sum(su.values()):.2f}s (one-off, not in the hand-off): decode-side model "
        f"{su.get('model', 0.0):.2f}s, pooled import containers {su.get('containers', 0.0):.2f}s, torch CUDA + cuBLAS "
        f"{su.get('torch', 0.0):.2f}s; the hand-off per block: block 0 {per[0] if per else 0.0:.3f}s, the others' median "
        f"{float(np.median(per[1:])) if len(per) > 1 else 0.0:.3f}s")


def _handoff_check(a, dims, n, T, pending, dec, kv_init, run, log, prefill_s, hstate):
    """--handoff-only: the hand-off on a session without the decode's programs, every handed state decrypted against the
    decode twin's (the twin ran the same hand-off on the twin prefill's K / V). Reports TTFT = prefill + hand-off."""
    from perseus import _pc
    size = {"hidDim": dims.hid, "dim": dims.dim, "numHeads": dims.H, "numHeadsReal": dims.H_real, "expDim": dims.E,
            "expanded": dims.E_real, "seqLen": 1024}
    run._compile_refreshes()
    progs, run.reg_refresh = [run.refreshes[k] for k in sorted(run.refreshes)], 0
    sess = _pc.Session(run.cfg, run.keys, size=size, pool=320, pt_slots=1024,
                       **({"programs": progs, "regs": 1} if progs else {}))
    for p in progs:
        p.bind(sess, sess.pt_store)
    sess.complete_setup()
    run.sess, run.fhe = sess, sess.fhe
    errs = []
    for b in range(n):
        got = kv_init(run, b)
        cts, keys = dec.kv[b].cts("")
        want = dict(zip(keys, cts))
        e = 0.0
        for k, ct in got.items():
            w = np.asarray(want[k].vec)
            g = np.asarray(sess.fhe.decrypt_slots_complex(ct))
            e = max(e, float(np.abs(g[:w.shape[0]] - w).max() / max(np.abs(w).max(), 1e-30)))
            if (int(ct.level), int(ct.deg)) != (int(want[k].level), int(want[k].noise_deg)):
                raise RuntimeError(f"block {b} {k}: device ({ct.level}, {ct.deg}) vs twin ({want[k].level}, {want[k].noise_deg})")
        errs.append(e)
        del got
    _setup_line(hstate, log)
    ttft = prefill_s + hstate.get("s", 0.0)
    log(f"[handoff] handed K/V vs the twin: max rel err per block {[f'{x:.2g}' for x in errs]} (max {max(errs):.3g})")
    log(f"[handoff] SUMMARY T={T} ttft={ttft:.1f}s = prefill {prefill_s:.1f}s + hand-off {hstate.get('s', 0.0):.1f}s; decode "
        f"not run (--handoff-only)")
    sess.close()
    return 0


def _planned(a, toks, gt, store, dims, over, cfgs_path, dcfgs_path, log=print):
    """PLANNED on the device: the planned paged prefill (LlamaPlannedPrefill) with its K / V kept
    as outputs and exported per block; the prefill session closed; the streamed decode session
    (StreamedPlannedRun) whose K / V units start from the hand-off (impl.handoff.to_decode_cache on the device's
    imported K / V); `--decode` positions decoded from T + 1. The CPU twin runs the same: the prefill twin's K / V
    handed to the decode twin's caches (a fakecap session per plan's runtime)."""
    import gc
    import math
    from fractions import Fraction
    from perseus import _pc
    from perseus._paths import resolve
    from perseus.impl import fakecap
    from perseus.impl.driver import record_refresh
    from perseus.impl.handoff import chain_switch, to_decode_cache
    from . import argmax as AM, env, prefix as PX, weights as W
    from .config import load_configs
    from .model import LlamaModel, dist_report
    from .planned import LlamaPlannedPrefill
    from .prefill import LlamaPrefill
    from .run_decode import FB_VARIANT, logits_of, plan_config as decode_config, server_token, streamed_run
    from .run_prefill import _plan_config as prefill_config
    T, D = a.tokens, a.decode
    cfgs, dcfgs = load_configs(cfgs_path), load_configs(dcfgs_path)
    keys_h = set(handoff_keys(dims))
    # the plans' merged runtime: the device sessions take each plan's own Config (prefill_config, decode_config)
    cvd = switch("CUDA_VISIBLE_DEVICES", "")
    env.export_env(a.device, chain="n32", **{"CKKS_COMPLEX": "1", **over})
    os.environ["CUDA_VISIBLE_DEVICES"] = cvd
    fakecap.session_env(env.ENV, {"CKKS_COMPLEX": "1", **over})
    from perseus.impl.blocked import Blocks, blocked_rot_steps
    from perseus.impl.layout import ladder_radix_bits, ladder_radix_steps
    from perseus.impl.pcmm import rot_steps as pcmm_rot_steps
    from perseus.impl.prefill import prefill_rot_steps
    from perseus.impl.sinc import rot_steps as sinc_rot_steps
    rot = (prefill_rot_steps(dims) | pcmm_rot_steps() | ladder_radix_steps(dims, ladder_radix_bits()) | sinc_rot_steps()
           | {16, -16} | blocked_rot_steps(Blocks(dims, 512), ladder_radix_bits()) | set(env.rot_steps(dims)) | keys_h)
    # each twin on a fake session of its own, built, recorded and run under its own plan's runtime (`use`): the merged
    # env carries the other plan's chain, refresh ceilings and EvalMod table, which its session Config and ops read
    rt_p, rt_d = env.plan_runtime(a.prefill_plan, "n32"), env.plan_runtime(a.decode_plan, "n32")
    merged = dict(os.environ)
    env_p = {k: v for k, v in merged.items() if k not in rt_d or k in rt_p}
    env_d = {**{k: v for k, v in merged.items() if (k not in rt_p or k in rt_d) and not k.startswith("PF_")
                and k != "FIDESLIB_BTS_STC_FIRST_STAGED_ONLY"}, **rt_d}

    def use(e):
        os.environ.clear()
        os.environ.update(e)
    lw_p = W.LlamaWeights(store, cfgs, cfgs_path, dims, "cachemir_complex")
    lw_d = W.LlamaWeights(store, dcfgs, dcfgs_path, dims, "cachemir_complex")
    use(env_d)
    _, tinf_d = fakecap.make_session(dims, rot)
    dec = LlamaModel(tinf_d, lw_d, dcfgs, core=fakecap.core, n_layers=a.layers, packing="cachemir_complex",
                     kv_offload=False)
    kref = [pk.k_ref for pk in dec.prefix_caches()]       # a centred cache's key 0 (the BOS push's), else None
    use(env_p)
    _, tinf = fakecap.make_session(dims, rot)
    pre = LlamaPrefill(tinf, lw_p, cfgs, core=fakecap.core, n_layers=a.layers, packing="cachemir_complex")
    # the decode keeps its own Chebyshev-GS switch (the merged runtime carries the prefill plan's)
    dec.rt.ops.sm_cheb_gs = env.plan_runtime(a.decode_plan, "n32").get("SM_CHEB_GS", "0") not in ("", "0")
    n = pre.n_layers
    bos = lw_p.bos_kv(n)
    dh = dims.d_head_real

    def bos_vec(f):
        x = np.zeros(dims.N)
        x[np.arange(dims.hid) * dims.t] = PX.expanded_heads(f, pre.H, pre.H_kv, dh)
        return x

    refresh_ops = {}            # the twin's K / V refreshes by input metadata: programs of the decode session

    def hand(rt, K, V, b, bases, scale=(1.0, 1.0), refresh=None):
        """Block b's hand-off (to_decode_cache): every state at one (level, deg), the decode plans' KV_ENTRY_LEVEL /
        KV_ENTRY_DEG."""
        return to_decode_cache(rt, K, V, T, bos_vec(bos[b][0]), bos_vec(bos[b][1]), keys=keys_h, layer=b,
                               bases=bases, scale=scale, k_ref=kref[b], refresh=refresh if a.kv_refresh else None)

    def import_level(level, deg):
        """The decode chain's level (degree 1) a state the prefill exports at (level, deg) is imported at: its
        pending rescale paid, and on another chain one level deeper (fewer primes than it holds: the decode chain's
        grid, finer than the prefill's, has none at some of its tops, and the value's scale lands under the
        container's own, so the factor the first masks undo is <= 1)."""
        return level + 2 * (deg - 1) + (2 if pcfg["chain.preset"] != dcfg_chain else 0)
    # the prefill twin's K / V, gathered over the pages (the hand-off runs after the compile, on its exports' metadata)
    orig_pp = pre.prefill_paged
    acc = {}

    def prefill_paged(tokens, on_block=None, on_kv=None):
        from perseus.impl.ccmm_paged import page_tokens
        n_pages, cov = 0, 0
        while cov < T:
            cov += page_tokens(n_pages)
            n_pages += 1

        def kv(p, b, K, V):
            if on_kv is not None:
                on_kv(p, b, K, V)
            Ks, Vs, bs = acc.setdefault(b, ([[] for _ in K], [[] for _ in V], []))
            for i in range(len(K)):
                Ks[i] += K[i]
                Vs[i] += V[i]
            base = 1 if p == 0 else 128 * p
            bs += [base, base + 64]
        return orig_pp(tokens, on_block=on_block, on_kv=kv)
    pre.prefill_paged = prefill_paged
    pcfg = prefill_config(resolve(a.prefill_plan))
    pcfg["exec.use_graphs"] = False     # the one-shot prefill runs eager (run_prefill's default)
    dcfg_chain = decode_config(resolve(a.decode_plan))["chain.preset"]
    seed = int.from_bytes(os.urandom(8), "little")
    keys_p = _pc.KeySource.generate([], conj=True, layout="packed", seed=seed)
    work = os.path.join(switch("PC_WORK_DIR", "/tmp"), f"m9e_handoff_{os.getpid()}")
    pp = LlamaPlannedPrefill(pre, resolve(a.prefill_plan), pcfg, keys_p, kv_out=True, work_dir=os.path.join(work, "prefill"),
                             pt_rows=28, stc_cache=8, ccmm_kappa=(256.0, 16.0), log=log)
    t0 = time.time()
    pp.prepare(toks[:T + 1])
    # the twin's hand-off, as the device's: each K / V at the compiled prefill's export metadata, imported on the decode
    # twin at import_level, re-laid there
    use(env_d)

    def on_dec(S, names, got):
        return [[dec.rt.ops.level_drop(dec._encrypt_public(x.vec if np.size(x.vec) == dims.N else np.zeros(dims.N)),
                                       import_level(*got[nm])) for x, nm in zip(ch, nc)] for ch, nc in zip(S, names)]
    for b in range(n):
        got = {nm: (int(lv), int(dg)) for nm, lv, dg, _s in pp.progs[pp.labels[b]].outputs}
        Ks, Vs, bs = acc[b]
        Kn, Vn = pp.kv_names[b]
        with dec.rt.step("handoff"):
            dec.adopt_cache(b, hand(dec.rt, on_dec(Ks, Kn, got), on_dec(Vs, Vn, got), b, bs,
                                    refresh=lambda ct: record_refresh(dec, refresh_ops, ct)))
        if b == 0:
            def meta(cs):
                return sorted({(int(c.level), int(c.noise_deg)) for c in cs})
            log(f"[handoff] block 0: K exported at {sorted({got[x] for ch in Kn for x in ch})}, V at "
                f"{sorted({got[x] for ch in Vn for x in ch})} (the prefill's chain); handed at "
                f"{meta(dec.kv[b].cts('')[0])} (level, deg)")
    use(env_p)
    warm_vals = None
    if a.warmup:
        # packed now: the decode twin below shares the fake session and changes its packing state
        from . import hf
        wtoks = [int(t) for t in hf.text_windows(2, 512)[1][:T + 1]]
        if wtoks[0] != int(toks[0]) or wtoks == [int(t) for t in toks[:T + 1]]:
            raise RuntimeError("warm-up prompt: expected a different document with the same BOS")
        warm_vals = pp.input_values(wtoks)
    pre.prefill_paged = orig_pp
    log(f"[handoff] prefill twin + programs {time.time() - t0:.0f}s ({len(acc)} layers handed to the decode twin)")
    # the decode twin from the handed caches: positions T + 1 .. T + D
    use(env_d)
    dec.stream_twin()
    dcfg_ns = argparse.Namespace(graphs=False, key_layout="packed", stc_cache=8, work_dir=os.path.join(work, "decode"),
                                 debug_blocks=a.debug_blocks, tap_block=a.tap_block, tap_steps="", windows=a.windows,
                                 argmax=a.argmax, generate=a.generate)
    rows = [int(x) for x in toks[T + 1:T + 1 + D]]
    pending = {}

    hstate = {}

    def kv_init(run, b):
        """The hand-off of block b on the decode session: the prefill's exported K / V switched to the decode's chain
        (chain_switch: the prefill plan's chain may not be the decode plan's), imported into the session's containers
        (one per K / V chunk and (level, deg), reused over the blocks) and re-laid by to_decode_cache with the
        session's eager ops, the chain switch's factor undone by its first masks; {key suffix: Ct}. The session's
        one-offs run before the hand-off's timer, into hstate["setup"]: the decode-side model, the pooled containers
        and their moduli, torch's CUDA context and cuBLAS on each chain switch's shapes."""
        t0 = time.time()
        if "rt" not in hstate:
            dm = LlamaModel(run.fhe, lw_d, dcfgs, core=_pc, n_layers=n, packing="cachemir_complex", kv_offload=False)
            hstate.update(rt=dm.rt, s=0.0, imp_s=0.0, pool={}, moduli={}, top=_pc.chain_limbs(pcfg["chain.preset"]) - 1,
                          warm=set(), per=[], setup={"model": time.time() - t0, "containers": 0.0, "torch": 0.0})
        rt, fhe, pool, setup = hstate["rt"], run.fhe, hstate["pool"], hstate["setup"]
        K, V, bs = pending.pop(b)
        level = lambda x: import_level(hstate["top"] - int(x["level"]), int(x["noise_level"]))  # the prefill chain's
        items = [((kind, i, j), x) for kind, S in (("k", K), ("v", V)) for i, ch in enumerate(S) for j, x in enumerate(ch)]
        t0 = time.time()
        for key, x in items:
            if (key, level(x)) not in pool:
                pool[key, level(x)] = fhe.encrypt(np.zeros(dims.N, dtype=np.complex128), level(x), 1)
            if level(x) not in hstate["moduli"]:
                hstate["moduli"][level(x)] = [int(q) for q in dict(fhe.export_limbs(pool[key, level(x)]))["moduli"]]
        fhe.device_sync()
        setup["containers"] += time.time() - t0
        t0 = time.time()
        for _key, x in items:
            sd = (tuple(int(q) for q in x["moduli"]), tuple(hstate["moduli"][level(x)]))
            if sd not in hstate["warm"]:
                hstate["warm"].add(sd)
                chain_switch(np.zeros_like(x["c0"]), *sd)
        setup["torch"] += time.time() - t0
        t1 = time.time()

        def imp(key, x):
            """(x's limbs on the decode's chain in the container `key` at import_level, the factor its value carries
            over the container's own scale)."""
            ct = pool[key, level(x)]
            src, dst = [int(q) for q in x["moduli"]], hstate["moduli"][level(x)]
            fhe.import_limbs(ct, chain_switch(x["c0"], src, dst), chain_switch(x["c1"], src, dst), float(ct.nf), 1)
            return ct, float(x["noise_factor"]) * float(Fraction(math.prod(dst), math.prod(src))) / float(ct.nf)

        def factor(fs, kind):
            if max(fs) - min(fs) > 1e-12 * max(fs):
                raise RuntimeError(f"block {b}: the {kind} chunks carry different factors {sorted(set(fs))}")
            return 1.0 / fs[0]
        K = [[imp(("k", i, j), x) for j, x in enumerate(ch)] for i, ch in enumerate(K)]
        V = [[imp(("v", i, j), x) for j, x in enumerate(ch)] for i, ch in enumerate(V)]
        sc = (factor([f for ch in K for _c, f in ch], "K"), factor([f for ch in V for _c, f in ch], "V"))
        fhe.device_sync()
        hstate["imp_s"] += time.time() - t1
        K = [[c for c, _f in ch] for ch in K]
        V = [[c for c, _f in ch] for ch in V]
        kv = hand(rt, K, V, b, bs, sc, refresh=run.refresh)
        cts, ks = kv.cts("")
        fhe.device_sync()
        hstate["per"].append(time.time() - t1)
        hstate["s"] += hstate["per"][-1]
        return dict(zip(ks, cts))
    run = streamed_run(dcfg_ns, dec, lw_d, resolve(a.decode_plan), log=log)
    run.rec.first, run.rec.restart = T + 1, False
    run.refresh_ops = refresh_ops
    run.prefix, run.kv_init = None, kv_init
    # SM_PERIODIC=2: positions T + 1 .. read a cache of T + 2 .. entries; the softmax values outgrow the planned
    # 256-slot refreshes and run on the class's Gp x tH route (8192 past 128 entries)
    def routes_for(pos):
        r = dec.routes_for(pos)
        return set() if r is None else set(r[1])
    run.routes_for = routes_for
    run.dense_fallback = False
    run.extra_pt_slots = 1024
    run.pool = 256                      # the hand-off's eager ciphertexts (one layer's at a time)
    run.cfg = decode_config(resolve(a.decode_plan))
    run.cfg["exec.use_graphs"] = False  # eager replay, as run_decode (per-token constants would pin the ring)
    run.keys = _pc.KeySource.generate(sorted(keys_h), conj=True, layout="packed", seed=seed)
    run.check_meta = a.check_meta
    t0 = time.time()
    if not a.handoff_only:
        run.prepare(rows)
        log(f"[handoff] decode twin + classes {time.time() - t0:.0f}s")
    if a.compile_only:
        return 0
    # the device prefill: its K / V exported per block (the registers ping-pong over blocks); every device object of
    # the prefill session dies with this function (the decode session needs the memory)
    def device_prefill():
        pp.setup(toks[:T + 1])
        kv_regs = {}
        for b in range(n):
            reg_of = {pp.recs[b].out_names[j]: r for j, (_o, r) in enumerate(pp.reg[b])}
            Kn, Vn = pp.kv_names[b]
            kv_regs[b] = ([[reg_of[x] for x in ch] for ch in Kn], [[reg_of[x] for x in ch] for ch in Vn])
        if warm_vals is not None:
            # warm: one untimed prefill of another document of the same length (same BOS) in this session first
            t_w = time.time()
            pp.run(vals=warm_vals)
            pp.fhe.device_sync()
            log(f"[handoff] warm-up prefill (other prompt) {time.time() - t_w:.1f}s")
        t_pre = time.time()

        def on_block(b, info):
            K, V = kv_regs[b]
            exp = lambda r: dict(pp.fhe.export_limbs(pp.ct(r)))
            pending[b] = ([[exp(r) for r in ch] for ch in K], [[exp(r) for r in ch] for ch in V], acc[b][2])
        pp.run(on_block=on_block)
        pp.fhe.device_sync()
        s_ = time.time() - t_pre
        pp.sess.close()
        return s_
    use(env_p)
    prefill_s = device_prefill()
    use(env_d)
    log(f"[handoff] device prefill {prefill_s:.1f}s ({prefill_s / T:.3f} s/tok) incl. the K / V export")
    pp = None
    gc.collect()
    if a.handoff_only:
        return _handoff_check(a, dims, n, T, pending, dec, kv_init, run, log, prefill_s, hstate)
    # the decode session; its setup runs the hand-off (kv_init)
    run.setup(rows)
    _setup_line(hstate, log)
    handoff_s = hstate.get("s", 0.0)
    ttft = prefill_s + handoff_s
    log(f"[handoff] TTFT {ttft:.1f}s = prefill {prefill_s:.1f}s + hand-off {handoff_s:.1f}s (its chain switch and imports "
        f"{hstate.get('imp_s', 0.0):.1f}s; sessions' setup excluded)")
    vocab = int(store.config["vocab_size"])
    full = n == int(store.config["num_hidden_layers"])
    res = []
    for t in range(len(rows)):
        pos = T + 1 + t
        # generation: the prompt's last token (rows[0]) is the client's; every later input is the embedding of the token
        # the encrypted argmax chose, looked up and refreshed on the server
        fed = {"entry": x_next, "variant": FB_VARIANT} if a.generate and t else {}
        regs, z, info = server_token(run, t, rows, **fed)
        if a.generate and t + 1 < len(rows):
            tl = time.time()
            x_next = run.feedback(t)
            run.fhe.device_sync()
            info["lookup_s"] = time.time() - tl
        # checks: the logits and the one-hot decrypted (the client decrypts the one-hots only)
        lg = logits_of(run.fhe, [run.ct(r) for r in regs], dims, vocab)
        r = {"pos": pos, "top1": int(np.argmax(lg)), **info}
        if z is not None:
            zdec = AM.decode(run.fhe, [run.ct(c) for c in z], dims, vocab)
            r.update(cutmax=int(np.argmax(zdec)), z_mass=float(zdec.max()))
        if run.tap and run.tap[0] == t:
            for nm, err, den in run.tap_report():
                log(f"[handoff:tap] {nm}: rel {err:.3g} (max {den:.3g})")
        if gt is not None and full and not (a.generate and t):      # the window's logits: the prompt's positions only
            r.update(dist_report(lg, np.asarray(gt[pos])))
        res.append(r)
        log(f"[handoff] pos{pos} top1={r['top1']} token={r['token_s']:.2f}s class={r['class']}"
            + (f" cutmax={r['cutmax']} {'OK' if r['cutmax'] == r['top1'] else 'MISS'} z_mass={r['z_mass']:.4f}"
               if z is not None else "") + (f" lookup={r['lookup_s']:.2f}s" if "lookup_s" in r else "")
            + (f" ref={r['ref']} KL={r['kl']:.4g} {'OK' if r['hit'] else 'MISS'}" if "kl" in r else ""))
    ttft_tok = ttft + res[0]["token_s"] if res else float("nan")
    log(f"[handoff] TTFT incl. the first decoded token {ttft_tok:.1f}s = prefill + K/V export {prefill_s:.1f}s + hand-off "
        f"{handoff_s:.1f}s + position {T + 1} {res[0]['token_s'] if res else float('nan'):.1f}s ({'warm' if a.warmup else 'cold'})")
    kls = sorted(r["kl"] for r in res if "kl" in r)
    hits = sum(1 for r in res if r.get("hit"))
    dec_s = sum(r["token_s"] for r in res)
    log(f"[handoff] e2e {prefill_s + handoff_s + dec_s:.2f}s = prefill {prefill_s:.2f} (incl. the K / V export) + "
        f"hand-off {handoff_s:.2f} + {len(res)} positions {dec_s:.2f} ({T + 1}..{T + len(res)}; sessions' setup apart)")
    log(f"[handoff] SUMMARY T={T} ttft={ttft:.1f}s decode={len(res)} top1={hits}/{len(res)} "
        f"medianKL={kls[len(kls) // 2] if kls else float('nan'):.4g} maxKL={kls[-1] if kls else float('nan'):.4g} "
        f"median_token_s={sorted(r['token_s'] for r in res)[len(res) // 2]:.2f}")
    run.close()
    if a.generate and full:
        return _generation_check(toks[:T + 2], res, dec_s, prefill_s + handoff_s, log)
    return 0


def _generation_check(prompt, res, dec_s, ttft, log):
    """The generated tokens against greedy decoding by the exact fp32 model: they are its tokens if at every position its
    argmax over the prompt and the tokens before is the one chosen."""
    from . import hf
    got = [r["cutmax"] for r in res]
    lg = hf.oracle_logits(np.asarray([int(t) for t in prompt] + got[:-1]), device="cpu")
    want = [int(np.argmax(v)) for v in lg[len(prompt) - 1:]]
    same = next((i for i, (g, w) in enumerate(zip(got, want)) if g != w), len(got))
    lookup = sum(r.get("lookup_s", 0.0) for r in res)
    log(f"[generate] {len(prompt)}-token prompt, {len(got)} tokens {'IDENTICAL to' if same == len(got) else 'DIFFER from'} "
        f"the fp32 model's greedy ones ({same}/{len(got)} before the first difference): {got}")
    log(f"[generate] server: {ttft + dec_s:.2f}s = prefill + hand-off {ttft:.2f} + {len(got)} tokens {dec_s:.2f} (blocks, LM "
        f"head, encrypted argmax); apart: the chosen tokens' lookups {lookup:.2f}s, sessions' setup, client crypto")
    return 0 if same == len(got) else 1


def main(argv=None):
    from perseus.runner.env import gpu_busy
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=120)
    ap.add_argument("--decode", type=int, default=8)
    ap.add_argument("--argmax", action="store_true", help="the encrypted argmax after every token, in its time")
    ap.add_argument("--generate", action="store_true",
                    help="non-interactive generation: --decode tokens after a prompt of --tokens + 2 (BOS included), each the "
                         "encrypted argmax's, fed back encrypted; the plans need the argmax and feedback stages")
    ap.add_argument("--window", default="0")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--device", type=int, default=None,
                    help="GPU index (default: the first of CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--prefill-plan", default=None)
    ap.add_argument("--decode-plan", default=None)
    ap.add_argument("--plan-windows", default=None, metavar="B1:DIR1,B2:DIR2,...",
                    help="the decode's plan per position window (run_decode's), each cut for the hand-off")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="the encrypted run on the host device (PERSEUS_DEVICE=cpu): the GPU kernels' results, on the CPU")
    ap.add_argument("--no-handoff", action="store_true", help="decode every position from the BOS prefix (control)")
    ap.add_argument("--keys", choices=("all", "plan"), default="all", help="plan: the prefill plan's keys only (diag)")
    ap.add_argument("--prefill-only", action="store_true", help="no decode model (diag)")
    ap.add_argument("--cache-level", type=int, default=None, help="drop the handed K / V to this level")
    ap.add_argument("--taps", action="store_true", help="decoded block outputs vs the float model (diag)")
    ap.add_argument("--set", action="append", default=[], help="KEY=VAL over the plans' runtime")
    ap.add_argument("--launder", action="store_true", help="re-encrypt the handed cts from their values (diag)")
    ap.add_argument("--cleanse", action="store_true", help="drop the imaginary part of the prefill K / V first")
    ap.add_argument("--old-path", action="store_true", help="the eager device path of the old port (no planned run)")
    ap.add_argument("--warmup", type=int, default=0, choices=(0, 1),
                    help="1: an untimed prefill of another 128-token window in the prefill session first")
    ap.add_argument("--compile-only", action="store_true", help="planned: the twins and the programs only (CPU)")
    ap.add_argument("--debug-blocks", action="store_true", help="planned decode: every block output vs the twin (diag)")
    ap.add_argument("--tap-block", type=int, default=None, help="planned decode: block whose intermediates (first "
                    "decoded position) are compared with the twin (diag)")
    ap.add_argument("--check-meta", action="store_true", help="planned decode: device vs compiled metadata per op (diag)")
    ap.add_argument("--kv-refresh", action=argparse.BooleanOptionalAction, default=True,
                    help="planned: refresh the prefill's K / V once in the hand-off, so the decode's own plans run after it "
                         "(--no-kv-refresh: plans cut for the deep states, KV_ENTRY_LEVEL)")
    ap.add_argument("--handoff-only", action="store_true",
                    help="planned: prefill + hand-off on the device, the handed K/V checked against the twin (no decode)")
    a = ap.parse_args(argv)
    if a.cpu:
        os.environ["PERSEUS_DEVICE"] = "cpu"
    from perseus.examples.defaults import PLANS_HANDOFF, default_plan, default_windows
    from . import hf
    from .arch import model_entry
    entry = model_entry(hf.NAME)
    if a.prefill_plan is None and a.decode_plan is None and not (a.fake or a.old_path):
        # BOS + tokens = the prefill's T; the plan the hand-off was run with
        name = entry.prefill if entry else "llama_prefill"
        a.prefill_plan = PLANS_HANDOFF.get(name, {}).get(a.tokens + 1) or default_plan(name, a.tokens + 1)
    a.windows = None
    if a.plan_windows:
        from perseus._paths import resolve
        from perseus.impl.driver import parse_plan_windows
        a.windows = [(b, resolve(d)) for b, d in parse_plan_windows(a.plan_windows)]
        a.decode_plan = a.decode_plan or a.windows[0][1]
    elif a.prefill_plan and a.decode_plan is None:
        from perseus._paths import resolve
        a.windows = [(b, resolve(d)) for b, d in default_windows(entry.windows if entry else "llama_decode")]
        a.decode_plan = a.windows[0][1]
    os.environ["KV_ARENA_GB"] = switch("LLAMA_KV_ARENA_GB", "72")
    busy = None if a.fake else gpu_busy(a.device)
    if busy and not a.force:
        print(f"GPU {a.device} has other processes: {busy}; refusing (use --force)", file=sys.stderr)
        return 2
    from . import env, hf
    from . import weights as W
    from .config import load_configs
    from .run_prefill import DEFAULT_CONFIGS
    n = a.tokens + 1 + a.decode
    if a.window.endswith(".npy"):
        toks = np.load(a.window)
        toks = (toks if toks.ndim == 1 else toks[0])[:n]
    else:
        toks = hf.text_windows(int(a.window) + 1, n)[int(a.window)][:n]
    store = W.SafetensorsStore(hf.NAME)
    cache = os.path.join(switch("HF_HOME", "."), "perseus", "llama_oracle",
                         f"{store.fingerprint()}_{abs(hash(tuple(int(t) for t in toks))) % 10**12}.npy")
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if a.fake else env.gpt2_env.physical_device(a.device)
    gt = None if (a.fake or a.compile_only) else hf.oracle_logits(toks, cache)
    over = {"FIDESLIB_ENCODE_NOSYNC": "0", **env.plan_runtime(a.decode_plan, "n32"),
            **env.plan_runtime(a.prefill_plan, "n32"), "LLAMA_PACKING": "cachemir_complex"}
    for k, v in over.items():
        if k.startswith("PF_"):
            os.environ.setdefault(k, str(v))
    over = {"FIDESLIB_BTS_STC_FIRST": "2", "FIDESLIB_BTS_STC_FIRST_ROUTES": "dense",
            "FIDESLIB_BTS_STC_FIRST_STAGED_ONLY": "1", "KV_ARENA_GB": os.environ["KV_ARENA_GB"], **over,
            **dict(kv.split("=", 1) for kv in a.set)}
    cal = os.path.join(a.prefill_plan or "", "pcmm_calib.json")
    if a.prefill_plan and os.path.exists(cal):
        os.environ.setdefault("PF_PCMM_CALIB_IN", cal)
    if not (a.fake or a.old_path):
        # the new runtime: planned prefill -> hand-off -> streamed planned decode (two sessions, one secret)
        from perseus._paths import resolve
        if not (a.prefill_plan and a.decode_plan):
            print("the device path runs planned (--prefill-plan, --decode-plan)", file=sys.stderr)
            return 2
        cal = os.path.join(resolve(a.prefill_plan), "pcmm_calib.json")
        if os.path.exists(cal):
            os.environ["PF_PCMM_CALIB_IN"] = cal

        def plan_cfgs(plan):
            for line in open(os.path.join(resolve(plan), "PLAN_CMD.txt")).read().splitlines():
                if line.startswith("configs="):
                    return line[len("configs="):].split()[0]
            return DEFAULT_CONFIGS
        dims = W.llama_dims(store.config)
        return _planned(a, toks, gt, store, dims, over, plan_cfgs(a.prefill_plan), plan_cfgs(a.decode_plan),
                        log=lambda m: print(m, flush=True))
    def plan_configs(plan):
        for line in open(os.path.join(plan, "PLAN_CMD.txt")).read().splitlines() if plan else []:
            if line.startswith("configs="):
                return line[len("configs="):].split()[0]
        return DEFAULT_CONFIGS
    cfgs_path, dcfgs_path = plan_configs(a.prefill_plan), plan_configs(a.decode_plan)
    cfgs, dcfgs = load_configs(cfgs_path), load_configs(dcfgs_path)
    dims = W.llama_dims(store.config)
    from perseus.impl.blocked import Blocks, blocked_rot_steps
    from perseus.impl.layout import ladder_radix_bits
    from perseus.impl.magtape import plan_rot_steps
    from perseus.impl.pcmm import rot_steps as pcmm_rot_steps
    rot = set() if a.keys == "plan" else set(env.rot_steps(dims)) | pcmm_rot_steps() | {-64, -128, 64, 128}
    if a.prefill_plan:
        rot |= plan_rot_steps(a.prefill_plan)
    # the hand-off's lane / group moves decompose over the blocked layout's keys (a CCMM plan's graph has none)
    rot |= blocked_rot_steps(Blocks(dims, 512), ladder_radix_bits())
    t0 = time.time()
    if a.fake:
        from perseus.impl import fakecap
        env.export_env(a.device, chain="n32", **{"CKKS_COMPLEX": "1", **over})
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        fakecap.session_env(env.ENV, {"CKKS_COMPLEX": "1", **over})
        _, inf = fakecap.make_session(dims, rot)
        sess = fakecap.FakeSession(inf)
    else:
        sess = env.open_session(dims, a.device, complex_payload=True, extra_rot_steps=rot, base=a.keys == "all", **over)
        inf = sess.inf
        env.bootstrap_setup(inf.fhe, over, cpp_bootstrap=False)
    keys = {int(s) for s in inf.fhe.loaded_rot_steps}
    from perseus import _pc as _core
    from perseus.impl import fakecap as FC
    from perseus.impl.handoff import to_decode_cache
    from . import prefix as PX
    from .model import LlamaModel
    from .prefill import LlamaPrefill, report
    core = FC.core if a.fake else _core
    pre = LlamaPrefill(inf, W.LlamaWeights(store, cfgs, cfgs_path, dims, "cachemir_complex", pinned=None), cfgs,
                       core=core, n_layers=a.layers, packing="cachemir_complex")
    dec = None if a.prefill_only else LlamaModel(inf, W.LlamaWeights(store, dcfgs, dcfgs_path, dims, "cachemir_complex",
                                         pinned=None if a.fake else _core.pinned_empty),
                     dcfgs, core=core, n_layers=a.layers, packing="cachemir_complex", kv_offload=not a.fake)
    if dec is not None and a.decode_plan:
        dec.rt.ops.sm_cheb_gs = env.plan_runtime(a.decode_plan, "n32").get("SM_CHEB_GS", "0") not in ("", "0")
    if a.prefill_plan and not a.fake:
        pre.load_plans(a.prefill_plan)
    print(f"[handoff] session {time.time() - t0:.0f}s T={a.tokens} decode={a.decode} keys={len(keys)}", flush=True)
    from perseus.impl.pcmm import engine
    for b in range(pre.n_layers):
        pre.pcmm_weights(b)
    engine(pre.rt).prepare(dims.dim)
    bos = pre.w.bos_kv(pre.n_layers)
    dh = dims.d_head_real

    def bos_vec(f):
        x = np.zeros(dims.N)
        x[np.arange(dims.hid) * dims.t] = PX.expanded_heads(f, pre.H, pre.H_kv, dh)
        return x
    t_ho = [0.0]

    def on_kv(b, K, V, bases=None):
        t = time.time()
        with pre.rt.step("handoff"):
            if b == 0 and not a.fake:
                for nm, S in (("K", K), ("V", V)):
                    z = pre.rt.ops.decrypt_slots_complex(S[0][0])
                    print(f"[handoff] layer 0 {nm}[0][0] max|re|={np.abs(z.real).max():.3g} "
                          f"max|im|={np.abs(z.imag).max():.3g}", flush=True)
            kv = to_decode_cache(pre.rt, K, V, a.tokens, bos_vec(bos[b][0]), bos_vec(bos[b][1]), keys=keys, layer=b,
                                 cleanse=a.cleanse, bases=bases)
            if a.launder:
                ops = pre.rt.ops

                def fresh(c):
                    y = ops.add_pt(core.encode_token_input(inf, np.zeros(dims.dim)), ops.decrypt_slots_complex(c))
                    return ops.level_drop(y, a.cache_level or 34)
                kv.k_buckets = [fresh(c) for c in kv.k_buckets]
                kv.k_pend = [fresh(c) for c in kv.k_pend]
                kv.v_buckets = [None if c is None else fresh(c) for c in kv.v_buckets]
            cts, _ = kv.cts("")
            if a.cache_level is not None:
                for c in cts:
                    pre.rt.ops.level_drop(c, a.cache_level)
            if b == 0 and not a.fake:
                lv = sorted({(pre.rt.ops.level(c), pre.rt.ops.noise_deg(c)) for c in cts})
                from perseus._pc import bts as BT
                dl = sorted({BT.device(inf.fhe, c).level for c in cts})
                print(f"[handoff] layer 0 cache cts={len(cts)} (level, deg)={lv} device levels={dl}", flush=True)
        dec.adopt_cache(b, kv)
        t_ho[0] += time.time() - t

    def on_block(b, Xs, s):
        print(f"[handoff] prefill block {b} {s:.2f}s bts={int(inf.fhe.total_bootstraps)}", flush=True)
    t1 = time.time()
    paged = switch_on("PF_PAGED")
    if paged:
        # PF_PAGED=1: each layer's K / V chunks gathered over the pages, handed off after the last page
        from perseus.impl.ccmm_paged import page_tokens
        n_pages, cov = 0, 0
        while cov < a.tokens:
            cov += page_tokens(n_pages)
            n_pages += 1
        acc = {}

        def on_kv_paged(p, b, K, V):
            Ks, Vs, bs = acc.setdefault(b, ([[] for _ in K], [[] for _ in V], []))
            for i in range(len(K)):
                Ks[i] += K[i]
                Vs[i] += V[i]
            base = 1 if p == 0 else 128 * p
            bs += [base, base + 64]
            if p == n_pages - 1:
                on_kv(b, Ks, Vs, bases=bs)
                del acc[b]
        pages, _ = pre.prefill_paged(toks[:a.tokens + 1], on_block=lambda p, b, X, c, s: on_block(b, X, s),
                                     on_kv=None if (a.no_handoff or dec is None) else on_kv_paged)
        hid = np.concatenate([pre.hidden_rows(X, c) for X, c in pages])[:a.tokens]
        Xs = None
    else:
        Xs, ch, _ = pre.prefill(toks[:a.tokens + 1], on_block=on_block,
                                on_kv=None if (a.no_handoff or dec is None) else on_kv)
        hid = None
    ttft = time.time() - t1
    from .prefill import plain_logits
    if gt is not None and pre.n_layers == int(store.config["num_hidden_layers"]):
        rows, out = report(plain_logits(pre, pre.hidden_rows(Xs, ch) if hid is None else hid), gt[1:a.tokens + 1])
        print(f"[handoff] prefill top1={out.get('top1')}/{a.tokens} medianKL={out.get('medianKL', float('nan')):.4g}",
              flush=True)
    print(f"[handoff] prefill+handoff {ttft:.1f}s (handoff {t_ho[0]:.1f}s) bts={int(inf.fhe.total_bootstraps)}",
          flush=True)
    if dec is None:
        sess.close()
        return 0
    del Xs
    if paged:
        del pages
    pre.__dict__.pop("_pcmm_w", None)
    if hasattr(_core, "gpu_pool_trim") and not a.fake:
        _core.gpu_pool_trim()
    dec.preload()
    if a.decode_plan and not a.fake:
        dec.load_plans(a.decode_plan)
        if a.layers:
            dec.plans.pop(dec.n_layers, None)
    b0 = int(inf.fhe.total_bootstraps)

    def on_token(r):
        line = f"[handoff] pos{r['pos']} top1={r['top1']} decode={r['decode_s']:.1f}s bts={r['bootstraps'] - b0}"
        if "kl" in r:
            line += f" ref={r['ref']} KL={r['kl']:.4g} {'OK' if r['hit'] else 'MISS'}"
        print(line, flush=True)
    if a.fake or a.taps:
        dec.taps, dec.tap_blocks = {}, ()
    t2 = time.time()
    try:
        res = dec.run_decode(toks, gt, on_token=on_token, start=None if a.no_handoff else a.tokens + 1)
    except Exception as e:
        if not a.taps:
            raise
        print(f"[handoff] decode stopped: {str(e)[:160]}", flush=True)
        res = []
    kls = sorted(r["kl"] for r in res if "kl" in r)
    hits = sum(1 for r in res if r.get("hit"))
    print(f"[handoff] SUMMARY T={a.tokens} ttft={ttft:.1f}s decode={len(res)} top1={hits}/{len(res)} "
          f"medianKL={kls[len(kls) // 2] if kls else float('nan'):.4g} maxKL={kls[-1] if kls else float('nan'):.4g} "
          f"decode_wall={time.time() - t2:.0f}s", flush=True)
    if a.fake or a.taps:
        from .prefill import exact_hidden
        ref = exact_hidden(pre, toks, pre.n_layers)
        for (pos, b), h in sorted(dec.taps.items(), key=lambda kv: str(kv[0])):
            if isinstance(b, int):
                r = ref[b][pos - 1]
                print(f"[handoff] fake pos{pos} blk{b} maxerr={np.abs(np.asarray(h)[:r.size] - r).max():.3g} "
                      f"|x|={np.abs(r).max():.3g}", flush=True)
    dec.close()
    sess.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
