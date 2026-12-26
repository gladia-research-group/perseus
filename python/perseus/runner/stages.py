"""The planned run of a pipeline of unlike stages (text to image: the text encoder's layers, the caption, the image
transformer's blocks and heads): one compiled `Program` per stage, run in Rust, on impl.prefill.PlannedPrefill: the op
stream recorded once on the CPU twin, its plaintexts kept once per distinct value, the stage outputs in two register
sets, the PCMM linears served by the session.

The stages' plans bind input by input (the planner's PLAN_ENTRY_MAP), so stage b compiles against stage b - 1's compiled
exit, and only what a stage reads (plaintexts, PCMM weights) is on the device while it runs."""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

from perseus.settings import switch, switch_on
from perseus.impl.pcmm import deferred_planes, session_specs
from perseus.impl.prefill import PlannedPrefill
from perseus.impl.pt_classes import stage_levels, store_spare

from .record_cache import RecordCache


def record_workers():
    """PERSEUS_RECORD_WORKERS, else the process's CPUs less two (at most 32): the threads encoding PCMM weights
    while a record runs."""
    if switch("PERSEUS_RECORD_WORKERS"):
        return int(os.environ["PERSEUS_RECORD_WORKERS"])
    return max(1, min(32, len(os.sched_getaffinity(0)) - 2))


def _key(v):
    return "v/" + hashlib.blake2b(np.ascontiguousarray(v).tobytes(), digest_size=12).hexdigest()


def program_digest(nodes, placement, live_out, metas, schedule):
    """What a stage's compiled program is a function of: its op stream (the capture's magnitude statistics left out:
    a recorded stream has none), its placement, the outputs kept, the inputs' entry metadata and the schedule.
    bind_plan saves each program with this digest (<plan>/programs/); a run whose recorded stage gives the same one
    loads the program instead of compiling it."""
    h = hashlib.blake2b(digest_size=16)
    for nd in nodes:
        h.update(json.dumps({k: v for k, v in nd.items() if not k.startswith("output_m")}, sort_keys=True).encode())
    with open(placement, "rb") as f:
        h.update(hashlib.blake2b(f.read(), digest_size=16).digest())
    h.update(json.dumps([list(live_out), sorted((n, list(m)) for n, m in metas.items()), schedule]).encode())
    return h.hexdigest()


class StagedPlannedPrefill(RecordCache, PlannedPrefill):
    """`PlannedPrefill` for a model whose `stages()` lists [(label, fn)] over flat ciphertext lists, its linears in a
    dit.linear.Pcmms (`model.lin`); `model.input_values()` gives stage 0's slot vectors for its set prompt."""
    progress = None                 # progress(phase, i, n) after each recorded / compiled stage (a CLI's bar)
    save_programs = False           # keep each compiled program in the plan for the next run
    n_loaded = 0                    # programs loaded from the plan instead of compiled

    def __init__(self, model, plan_dir, config, keys, **kw):
        super().__init__(model, plan_dir, config, keys, **kw)
        if switch("SANA_PCMM_BATCH"):         # finish group size (runtime only; the plan's is 4): 2 measured 4% faster per output
            self.cfg["model.prefill.pcmm_batch"] = int(os.environ["SANA_PCMM_BATCH"])
        self.n_stages = len(model.stages())
        self.labels = [f"block_{b}" for b in range(self.n_stages)]

    # ── setup (CPU) ──
    def record(self, rows=None):
        """The forward's per-stage streams on the CPU twin (the model's set prompt; `rows` unused). Plaintext values
        are kept once per distinct value (`self.pt_vals`); a stage's record maps its plaintext names to those keys and
        drops its ciphertext objects (a SANA block makes ~76k). The twin runs on one slot per ciphertext
        (fakecap.CapCt.novec, as the Llama and GPT-2 planned drivers record): the op stream and the plaintexts do not
        depend on the message."""
        from perseus.impl import fakecap
        from perseus.impl.driver import Recorder
        t0 = time.time()
        m = self.model
        rec = Recorder(m, self.n_stages)
        orig = m.prefill_stages
        io, self.pt_vals = {}, {}

        def stages(ch):
            out = []
            for i, (lab, pre, fn) in enumerate(orig(ch)):
                def wrap(x, i=i, fn=fn):
                    metas = [(int(c.level), int(c.noise_deg)) for c in x]
                    y = fn(x)
                    # graph names as this stage's capture wrote them (the next stage renames what it reads)
                    entry = getattr(m, "_entry_names", {}).get(i)
                    names_in = [e if e else c.name for e, c in zip(entry, x)] if entry else [c.name for c in x]
                    io[i] = (names_in, [c.name for c in y], metas)
                    r = rec.blocks[i]
                    for nm, v in list(r.pts.items()):
                        r.pts[nm] = k = _key(v)
                        self.pt_vals.setdefault(k, np.ascontiguousarray(v))
                    r.objs = {}
                    if self.progress is not None:
                        self.progress("record", i + 1, self.n_stages)
                    return y
                out.append((lab, pre, wrap))
            return out
        m.prefill_stages = stages
        fakecap.CapCt.novec = True
        try:
            # the PCMM weights' digit planes (most of a record's time) on worker threads, beside the op stream
            with deferred_planes(record_workers()):
                m.prefill()
        finally:
            del m.prefill_stages
            fakecap.CapCt.novec = False
        self.in_metas, self.in_names = {}, {}
        for i, r in rec.blocks.items():
            names_in, names_out, metas = io[i]
            r.out_names = names_out
            self.in_names[i] = names_in
            self.in_metas[i] = metas
        self.in_vals = [np.asarray(v) for v in m.input_values()]
        self.recs = rec.blocks
        self.record_s = time.time() - t0
        return self.recs

    def prepare(self, rows=None):
        """`record` + the programs compiled stage by stage: stage b > 0 enters at stage b - 1's compiled exit. The
        registers ping-pong between two sets (Llama's): stage b writes set b % 2 and reads set (b - 1) % 2, so its
        outputs live until stage b + 2 overwrites them (per-stage checks decrypt in `on_block`)."""
        from perseus import _pc
        if not hasattr(self, "recs"):
            self.record(rows)
        t0 = time.time()
        os.makedirs(self.work_dir, exist_ok=True)
        # Program.compile compiles every block of the graph dir and keeps `blocks`: stage b compiles from a dir that
        # holds only its own graph (a link), else stage b recompiles stages 0..b (quadratic: hours at 87 stages)
        one = os.path.join(self.work_dir, "_one")
        os.makedirs(one, exist_ok=True)
        # ... and reads every placement of the plan dir on each call (4 passes over 247 MB of JSON at 87 stages: 9 s
        # a call, 13 min a run): stage b compiles from a plan dir that holds only its own placement (links)
        plan1 = os.path.join(self.work_dir, "_plan1")
        os.makedirs(plan1, exist_ok=True)
        shared = [f for f in os.listdir(self.plan_dir) if not f.endswith("_placement.json")]
        self.progs, self.in_pos = {}, {}
        for b in range(self.n_stages):
            r, lab = self.recs[b], self.labels[b]
            d = os.path.join(self.work_dir, lab)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "graph.json"), "w") as f:
                json.dump({"version": 2, "nodes": r.nodes}, f)
            for x in os.listdir(one):
                os.unlink(os.path.join(one, x))
            os.symlink(os.path.join("..", lab), os.path.join(one, lab))
            for x in os.listdir(plan1):
                os.unlink(os.path.join(plan1, x))
            for f in shared + [f"{lab}_placement.json"]:
                os.symlink(os.path.join(os.path.abspath(self.plan_dir), f), os.path.join(plan1, f))
            names, ins = self.in_names[b], r.inputs()
            missing = [n for n in ins if n not in names]
            if missing:
                raise RuntimeError(f"stage {b}: inputs {missing} are not the stage's input ciphertexts {names}")
            self.in_pos[b] = [names.index(n) for n in ins]          # program input i = stage input in_pos[i]
            if b:                                                   # stage input i = stage b - 1's output i
                got = {n: (int(lv), int(dg)) for n, lv, dg, _s in self.progs[self.labels[b - 1]].outputs}
                self.in_metas[b] = [got[n] for n in self.recs[b - 1].out_names]
            metas = {lab: {n: self.in_metas[b][names.index(n)] for n in ins}}
            saved = os.path.join(self.plan_dir, "programs", lab + ".json")
            dg = program_digest(r.nodes, os.path.join(plan1, f"{lab}_placement.json"), r.out_names, metas[lab],
                                self.schedule)
            if os.path.exists(saved + ".digest") and open(saved + ".digest").read() == dg:
                self.progs[lab] = _pc.Program.load(saved, plan1)       # bind_plan's (the same compile)
                self.n_loaded = self.n_loaded + 1
            else:
                self.progs.update(_pc.Program.compile(one, plan1, config=self.cfg, blocks=[lab],
                                                      live_out={lab: list(r.out_names)}, input_metas=metas,
                                                      schedule=self.schedule))
                if self.save_programs:                              # as bind_plan saves
                    os.makedirs(os.path.dirname(saved), exist_ok=True)
                    self.progs[lab].save(saved + ".tmp")
                    os.replace(saved + ".tmp", saved)
                    with open(saved + ".digest.tmp", "w") as f:
                        f.write(dg)
                    os.replace(saved + ".digest.tmp", saved + ".digest")
            r.nodes, r.metas = None, None                           # compiled (graph.json keeps them)
            if self.progress is not None:
                self.progress("compile", b + 1, self.n_stages)
        width = max(len(self.recs[b].out_names) for b in range(self.n_stages))
        self.reg = {b: [(self.progs[self.labels[b]].output_index(o), (b % 2) * width + k)
                        for k, o in enumerate(self.recs[b].out_names)] for b in range(self.n_stages)}
        self.n_regs = min(self.n_stages, 2) * width
        self.compile_s = time.time() - t0
        return self

    def linears(self):
        """The model's linears, and its text encoder's (`text_linears`) when that side runs encrypted."""
        extra = self.model.text_linears() if hasattr(self.model, "text_linears") else {}
        return {**self.model.lin.linears(), **extra}

    def planes(self, nm):
        """Linear `nm`'s digit planes as the bytes `pcmm_upload` takes, made once: pooled weights upload every stage
        of every forward (16.7 GB a forward at 768 px), so the copy is not repeated (host memory: the planes twice)."""
        if nm not in self._planes:
            self._planes[nm] = np.ascontiguousarray(self.linears()[nm].Wd, dtype=np.int8).tobytes()
        return self._planes[nm]

    def session_kwargs(self):
        """The planned Session's arguments after (config, keys); keeps the plaintext aliases, the distinct
        (value, level) plaintexts (`self.uniq`) and each stage's (`self.stage_keys`). The store holds the most one
        stage reads (+ 64), its slot classes the most keys of each size one stage reads."""
        from perseus import _pc
        from perseus.impl.driver import register_levels
        progs = [self.progs[lab] for lab in self.labels]
        self.alias, self.uniq, self.stage_keys = {}, {}, []
        for b, p in enumerate(progs):
            r, lab = self.recs[b], self.labels[b]
            keys = set()
            for nm, lv, _d, form in p.pt_refs:
                key = r.pts[nm]
                store = f"{lab}/{nm}" if (form == "at_use" or nm.startswith("pt_")) else nm
                self.alias.setdefault(lab, {})[store] = key
                self.uniq.setdefault((key, lv), self.pt_vals[key])
                keys.add((key, lv))
            self.stage_keys.append(keys)
        nq = _pc.chain_limbs(self.cfg["chain.preset"])
        pt_rows = self.pt_rows and max(self.pt_rows, nq - min(lv for _k, lv in self.uniq))
        specs = session_specs(self.linears().values(), self.model.rt.dims.t)
        writes = [(progs[b], j, r) for b in range(self.n_stages) for j, r in self.reg[b]]
        reg_levels = register_levels(self.n_regs, writes)
        pt_levels = stage_levels(self.stage_keys, nq)
        # the full-height slots a replay of the staging needs (+ 64): 64 alone ran out at 768 px (11-11)
        self.pt_spare = store_spare(self.stage_keys, nq, pt_levels)
        return dict(pool=self.pool, pt_slots=len(pt_levels) + self.pt_spare + 64, programs=progs, regs=self.n_regs, pt_rows=pt_rows,
                    stc_cache=self.stc_cache, pcmm=specs or None, pcmm_cf=self.pcmm_cf, check_meta=self.check_meta,
                    reg_levels=reg_levels, pt_levels=pt_levels)

    def setup(self, rows=None):
        """`prepare` (CPU) + the planned Session: routes, keys (+ the PCMM keys, then the secret is dropped), slab,
        registers, the PCMM service; every stage bound, stage 0's plaintexts staged (`run` stages each stage's before
        it issues). The PCMM weights: every linear resident, or pooled per stage (PC_PCMM_WEIGHTS_PER_PROGRAM=1: the
        session holds the most one stage finishes; `run` uploads each stage's before it issues)."""
        if not hasattr(self, "progs"):
            self.prepare(rows)
        t0 = time.time()
        kw = self.session_kwargs()
        progs, lins, specs = kw["programs"], self.linears(), kw["pcmm"] or []
        from perseus.impl.driver import plan_rot_scope
        self.rot_keys = plan_rot_scope(self.plan_dir, progs)
        self.sess = self.open_session(kw)
        self.store = self.sess.pt_store
        for b, p in enumerate(progs):
            p.bind(self.sess, self.store)
            p.alias_pts(self.alias.get(self.labels[b], {}))
        self.sess.complete_setup()
        self.pooled = bool(specs) and bool(self.sess.pcmm_stats()["pooled"])
        self.stage_lins = [set(p.pcmm_linears) for p in progs]
        self._planes = {}
        if not self.pooled:
            for lin in lins.values():
                self.sess.pcmm_upload(lin.name, np.ascontiguousarray(lin.Wd, dtype=np.int8).tobytes())
        self.sess.drop_secret()
        self.fhe = self.sess.fhe
        self._resident, self._wres = set(), set()
        self.stage_pts(0)
        self.stage_weights(0)
        n_refs = sum(len({(nm, lv) for nm, lv, _d, _f in p.pt_refs}) for p in progs)
        peak = max(range(self.n_stages), key=lambda b: len(self.stage_keys[b]))
        pool = f" (weights per stage: the most one finishes {max(map(len, self.stage_lins))})" if self.pooled else ""
        self.setup_s = time.time() - t0
        self.log(f"[planned] {len(progs)} programs, {self.n_regs} registers, {n_refs} plaintext keys = "
                 f"{len(self.uniq)} distinct (values, level), staged per stage (the most one reads: "
                 f"{len(self.stage_keys[peak])}, stage {peak}; {kw['pt_slots']} slots, {self.pt_spare} + 64 full-height), "
                 f"{len(specs)} PCMM linears"
                 f"{pool}, "
                 f"rotation keys {self.rot_keys[0]} (plan_rot_steps.json {self.rot_keys[1]}); record "
                 f"{self.record_s:.1f} s, compile {self.compile_s:.1f} s, session {self.sess.setup_seconds()[0]:.1f} s "
                 f"(keygen {self.sess.setup_seconds()[1]:.1f}), setup total {self.setup_s:.1f} s")
        self.log("[planned] " + self.sess.mem_report.replace("\n", " | "))
        return self

    def stage_pts(self, b):
        """Stage b's plaintexts (Llama decode's `_patch`): evict what it does not read, then stage what is not
        resident (the device encodes in stream order, after the stages issued before). Returns the number staged."""
        need = self.stage_keys[b]
        gone = [k for k in self._resident if k not in need]
        if gone:
            self.store.evict(gone)
        new = [(key, lv) for key, lv in need if (key, lv) not in self._resident]
        if new and switch_on("SANA_PT_PINNED", ""):
            # SANA_PT_PINNED=1: the session keeps each plaintext's values pinned (copied the first time its key is
            # staged) and encodes from there: no host copy and no lane wait per plaintext
            seen = self.__dict__.setdefault("_pt_pinned", set())
            self.store.stage_pinned([(key, lv, None if key in seen else self.uniq[(key, lv)]) for key, lv in new])
            seen.update(key for key, _lv in new)
            self._resident = need
            return len(new)
        items = [(key, lv, self.uniq[(key, lv)]) for key, lv in new]
        if items:
            self.store.stage(items)
        self._resident = need
        return len(items)

    def stage_weights(self, b):
        """Pooled PCMM weights: evict the linears stage b does not finish, then upload those it does that are not
        resident (synchronous on the compute lane: after the stages issued before). Returns the number uploaded."""
        if not self.pooled:
            return 0
        need = self.stage_lins[b]
        gone = sorted(self._wres - need)
        if gone:
            self.sess.pcmm_evict(gone)
        new = sorted(need - self._wres)
        pin = switch_on("SANA_PCMM_PINNED", "")
        for nm in new:
            if pin:     # SANA_PCMM_PINNED=1: the session keeps the planes pinned and uploads without a lane sync
                seen = self.__dict__.setdefault("_pinned", set())
                self.sess.pcmm_upload(nm, b"" if nm in seen else np.ascontiguousarray(
                    self.linears()[nm].Wd, dtype=np.int8).tobytes(), True)
                seen.add(nm)
            else:
                self.sess.pcmm_upload(nm, self.planes(nm))
        self._wres = set(need)
        return len(new)

    # ── the device run ──
    def run(self, on_block=None, vals=None, x0=None):
        """`PlannedPrefill.run` with each stage's plaintexts (and pooled PCMM weights) staged before it issues."""
        if x0 is None:
            vals = self.in_vals if vals is None else vals
            x0 = [self.fhe.encrypt(v, lv, dg) for v, (lv, dg) in zip(vals, self.in_metas[0])]
        times = [] if switch_on("PC_STAGE_TIMES", "") else None
        for b in range(self.n_stages):
            t0 = time.perf_counter()
            n_pts = self.stage_pts(b)
            t1 = time.perf_counter()
            n_w = self.stage_weights(b)
            t2 = time.perf_counter()
            src = x0 if b == 0 else [reg for _j, reg in self.reg[b - 1]]
            info = self.progs[self.labels[b]].run([src[j] for j in self.in_pos[b]], list(self.reg[b]))
            if times is not None:       # PC_STAGE_TIMES=1: the host's seconds per stage (staging, weights, issue)
                times.append((b, n_pts, n_w, t1 - t0, t2 - t1, time.perf_counter() - t2))
            if on_block is not None:
                on_block(b, info)
        if times is not None:
            self.stage_times = times
            print(f"[stages] {len(times)} stages: plaintexts {sum(t[3] for t in times):.1f} s, weights "
                  f"{sum(t[4] for t in times):.1f} s, issue {sum(t[5] for t in times):.1f} s (host)", flush=True)
        return [reg for _j, reg in self.reg[self.n_stages - 1]]

    def input_values(self, x_in=None, txt_rows=None):
        """Stage 0's input slot vectors for another prompt of the recorded length (the model's packing); the model's
        own prompt checked once against the recorded inputs."""
        if not hasattr(self, "_vals_ok"):
            mine = self.model.input_values()
            ok = [np.allclose(a, b, atol=1e-9) for a, b in zip(mine, self.in_vals)]
            same = len(mine) == len(self.in_vals) and all(ok)
            if not same:
                raise RuntimeError("input_values: the packing does not reproduce the recorded stage-0 inputs")
            self._vals_ok = True
        return self.model.input_values(x_in, txt_rows)
