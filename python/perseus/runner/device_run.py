"""A runner's planned device run on a StagedPlannedPrefill: compile, timed forwards, then one checked stage by stage."""
from __future__ import annotations

import os
import time

from perseus.settings import switch, switch_on

from .stages import StagedPlannedPrefill


def device_run(a, model, check, tag):
    """A runner's planned device run (its --plan, --graphs, --key-layout, --work-dir, --compile-only, --repeat), as
    decoder/run_prefill.py runs one: record + compile on the twin, the planned Session, `--repeat` timed
    forwards (each: stage 0's inputs encrypted, every stage issued, the device drained), then the checking forward
    (`check(b, slot vectors)` -> a line or ""). Returns {run, out (the last stage's slot vectors), walls, lines
    ({stage: check line}), bts, free (GB after the last forward)}, or None with --compile-only."""
    from perseus import _pc
    from perseus._paths import resolve
    from perseus.runner.planned import plan_config
    plan = resolve(a.plan)
    keys = _pc.KeySource.generate([], conj=True, layout=a.key_layout)
    work = a.work_dir or os.path.join(switch("PC_WORK_DIR", "/tmp"), f"{tag}_{os.getpid()}")
    run = StagedPlannedPrefill(model, plan, plan_config(plan, a.graphs), keys, work_dir=work,
                               log=lambda m: print(m, flush=True))
    t0 = time.time()
    if a.graphs and switch_on("PC_STC_CACHE_PER_PROGRAM", "") and not a.compile_only:
        # the session refuses it only at its open, after record + compile (~77 min at 768 px): fail before them.
        # A captured graph needs every StC-first key resident (~25 GB at 768 px) and every PCMM weight (~16.7 GB):
        # ~112 GB with the rest, past a 96 GB card (11-11)
        raise SystemExit("--graphs with PC_STC_CACHE_PER_PROGRAM=1: a captured graph needs every key resident "
                         "(the session refuses it at its open); set PC_STC_CACHE_PER_PROGRAM=0 if the memory fits")
    run.prepare()
    progs = [run.progs[lab] for lab in run.labels]
    bts = sum(p.n_bootstraps for p in progs) + sum(p.n_finishes[1] for p in progs)
    print(f"[{tag}] compiled {len(progs)} stages ({run.n_loaded} loaded from the plan): "
          f"record {run.record_s:.1f}s compile {run.compile_s:.1f}s; "
          f"{sum(p.n_bootstraps for p in progs)} refresh sites + {sum(p.n_finishes[1] for p in progs)} PCMM outputs = "
          f"{bts} bts, slots {max(p.mem[1] for p in progs)}, registers {run.n_regs}, distinct plaintexts "
          f"{len(run.pt_vals)}", flush=True)
    if a.compile_only:
        return None
    if getattr(a, "wait_free", False):                 # record + compile overlapped with another run on the GPU
        from perseus.runner.env import gpu_busy
        while gpu_busy(a.device):
            time.sleep(30)
        print(f"[{tag}] GPU {a.device} free, setup starts", flush=True)
    if a.graphs and switch_on("PC_PCMM_WEIGHTS_PER_PROGRAM", ""):
        # a captured PCMM finish bakes its weight buffer: with CUDA graphs every linear stays resident (the session
        # refuses pooled weights; ~16.7 GB of weights at 768 px instead of the most one stage finishes)
        os.environ["PC_PCMM_WEIGHTS_PER_PROGRAM"] = "0"
        print(f"[{tag}] --graphs: PCMM weights resident (PC_PCMM_WEIGHTS_PER_PROGRAM=0)", flush=True)
    run.setup()
    print(f"[{tag}] planned setup {time.time() - t0:.1f}s; device free {run.fhe.mem_info()[0] / 2 ** 30:.2f} GB",
          flush=True)
    vals = run.input_values()
    walls, graphs = [], bool(a.graphs)
    for k in range(max(1, a.repeat)):
        info = []
        t1 = time.time()
        try:
            run.run(vals=vals, on_block=lambda b, i: info.append(i))
            run.fhe.device_sync()
        except Exception as e:  # noqa: BLE001 -- a graph capture that does not fit: the same session, eager
            if not graphs:
                raise
            print(f"[{tag}] forward {k} with CUDA graphs failed ({type(e).__name__}: {e}); eager from here "
                  f"(set_graphs(False), the same session)", flush=True)
            run.sess.set_graphs(False)
            graphs = False
            info = []
            t1 = time.time()
            run.run(vals=vals, on_block=lambda b, i: info.append(i))
            run.fhe.device_sync()
        walls.append(time.time() - t1)
        print(f"[{tag}] forward {k}: wall {walls[-1]:.2f}s, host issue {sum(i['host_us'] for i in info) / 1e6:.2f}s, "
              f"served {''.join(i['served'][0] for i in info)}, free {run.fhe.mem_info()[0] / 2 ** 30:.2f} GB"
              + (f", graphs {dict(run.sess.planned_stats())}" if a.graphs else ""), flush=True)
    # the checking forward: the device synced after each stage (its seconds, the decryption excluded) and its outputs
    # checked before the register sets reuse them
    secs, lines, t = [], {}, [0.0]

    def on(b, _info):
        run.fhe.device_sync()
        secs.append(time.time() - t[0])
        line = check(b, run.decrypt([reg for _j, reg in run.reg[b]])).strip()
        if line:
            lines[b] = line
        t[0] = time.time()
    t[0] = time.time()
    out = run.decrypt(run.run(vals=vals, on_block=on))
    print(f"[{tag}] per stage (synced): {' '.join(f'{s:.2f}' for s in secs)}", flush=True)
    for b, line in sorted(lines.items()):
        print(f"[{tag}] stage {b}: {line}", flush=True)
    return {"run": run, "out": out, "walls": walls, "lines": lines, "bts": bts,
            "free": round(run.fhe.mem_info()[0] / 2 ** 30, 3)}


def summary(tag, res, err):
    """The run's SUMMARY line (decoder/run_prefill.py's): the median wall, the refreshes, the gate."""
    w = res["walls"]
    print(f"[{tag}] SUMMARY wall={sorted(w)[len(w) // 2]:.2f}s bts={res['bts']} {err} free={res['free']}GB "
          f"walls={[round(x, 2) for x in w]}", flush=True)
