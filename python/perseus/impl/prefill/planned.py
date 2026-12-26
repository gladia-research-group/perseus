"""The planned prefill on the runtime: one Program per block, PCMM finishes served in Rust.

The prefill is one forward: its op stream depends on T and the layout, never on the prompt's values. `PlannedPrefill`
records that stream once on the model's CPU twin (impl.driver.Recorder: the fakecap model, structure + plaintext
values), compiles every block against the plan (pc-program; the PCMM linears are `Finish` ops whose descriptor is
the capture's `args.external` dict), and binds them on one planned Session that also holds the PCMM service: its
keys made at setup from the secret (dropped afterwards), every linear's digit planes resident (GPT-2: 48 linears,
~250 MB at t = 32). The device run encrypts block 0's inputs at their compiled level and runs the blocks
(`Program.run`, GIL released, eager: a one-shot forward gains nothing from a CUDA-graph capture), carrying the
block outputs in registers."""
from __future__ import annotations

import os

import numpy as np

from perseus import settings
from perseus.settings import switch

from ..pcmm import session_specs
from .chunks import decrypt_prompt, prompt_slots


def planned_exit(plan_dir, label) -> tuple[int, int]:
    """(level, deg) a block's plan says it exits at (its placement summary)."""
    import json
    s = json.load(open(os.path.join(plan_dir, f"{label}_placement.json")))["summary"]
    return int(s["exit_level"]), int(s.get("exit_deg") or 1)


def compile_blocks(work_dir, plan_dir, cfg, schedule, jobs, workers=None, log=print):
    """`Program.compile` of the blocks of `jobs` = {label: (live_out names, {input name: (level, deg)})} at once, one
    thread each (the compile drops the GIL): each block's graph at `work_dir/<label>/<label>/graph.json`, its own graph
    dir (Program.compile builds every block of the plan its graph dir holds, then keeps the ones asked for: one shared
    dir compiled block by block is quadratic). A Program is bound to the thread that made it (unsendable): the workers
    save theirs next to the graph, named by everything the compile reads (the graph, the block's plan files, the
    Config, the entry metas, the live outputs, the compiler build), and the caller's thread loads them; a save with
    that name is a compile done. {label: Program}."""
    import hashlib
    import json
    import time
    from concurrent.futures import ThreadPoolExecutor

    from perseus import _pc
    shared = sorted(f for f in os.listdir(plan_dir) if not f.endswith("_placement.json"))
    so = os.stat(_pc.__file__)
    salt = json.dumps([cfg.to_json(), schedule, so.st_size, so.st_mtime_ns])

    def one(lab):
        t0 = time.time()
        live, metas = jobs[lab]
        gdir = os.path.join(work_dir, lab)
        h = hashlib.sha1(salt.encode())
        for f in [os.path.join(gdir, lab, "graph.json"), os.path.join(plan_dir, f"{lab}_placement.json")] + \
                 [os.path.join(plan_dir, f) for f in shared]:
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
        h.update(json.dumps([live, sorted(metas.items())]).encode())
        path = os.path.join(gdir, f"program_{h.hexdigest()[:20]}.json")
        if os.path.exists(path):
            log(f"[planned] {lab}: compiled program cached ({os.path.basename(path)})")
            return path
        settings.check()
        progs = _pc.Program.compile(gdir, plan_dir, config=cfg, blocks=[lab], live_out={lab: live},
                                    input_metas={lab: metas}, schedule=schedule)
        progs[lab].save(path + ".tmp")
        del progs                       # dropped on the thread that made it
        os.replace(path + ".tmp", path)
        log(f"[planned] {lab} compiled in {time.time() - t0:.0f} s")
        return path
    with ThreadPoolExecutor(max_workers=workers or len(jobs)) as ex:
        paths = dict(zip(jobs, ex.map(one, jobs)))
    return {lab: _pc.Program.load(p, plan_dir) for lab, p in paths.items()}


class PlannedPrefill:
    """PLANNED prefill on the new runtime (see above). `model`: the prefill model on the CPU twin (fakecap session);
    `plan_dir`: the block plans; `config`: the session Config (plan_runtime over the prefill preset)."""

    def __init__(self, model, plan_dir, config, keys, *, work_dir, pt_rows=28, stc_cache=8, pool=16, pcmm_cf=6,
                 check_meta=False, log=print, schedule="siblings"):
        self.model, self.plan_dir, self.cfg, self.keys = model, str(plan_dir), config, keys
        self.work_dir, self.pt_rows, self.stc_cache, self.pool = work_dir, pt_rows, stc_cache, pool
        self.pcmm_cf, self.check_meta, self.log = pcmm_cf, check_meta, log
        self.schedule = schedule
        self.n_layers = model.n_layers
        self.n_stages = self.n_layers               # record sets it from the model's stages
        self.labels = [f"block_{b}" for b in range(self.n_layers)]

    # ── setup (CPU) ──
    def record(self, rows):
        """The forward's per-block streams on the CPU twin: {b: BlockRec} (`out_names`: the stage outputs' graph
        names); `self.in_names[b]` the stage inputs' graph names, `self.in_metas[b]` [(level, deg)] of the inputs when the stage starts, `self.in_vals` block
        0's input slot vectors."""
        import time

        from ..driver import Recorder
        t0 = time.time()
        m = self.model
        rec = Recorder(m, self.n_layers)
        rec.values = False                          # Recorder.stage: one slot per ciphertext
        orig = m.prefill_stages
        io = {}

        def stages(ch):
            out = []
            for i, (lab, pre, fn) in enumerate(orig(ch)):
                def wrap(x, i=i, fn=fn):
                    metas = [(int(c.level), int(c.noise_deg)) for c in x]
                    vals = [np.array(c.vec) for c in x] if i == 0 else None
                    y = rec.stage(fn, x)
                    # graph names as this block's capture wrote them (the next block renames what it reads)
                    io[i] = ([c.name for c in x], [c.name for c in y], metas, vals)
                    return y
                out.append((lab, pre, wrap))
            return out
        m.prefill_stages = stages
        self.rows = np.asarray(rows, dtype=np.float64)
        try:
            _xs, self.ch, _ = m.prefill(rows)
        finally:
            del m.prefill_stages
        self.in_metas = {}
        self.in_names = {}
        for i, r in rec.blocks.items():
            names_in, names_out, metas, vals = io[i]
            r.out_names = names_out
            self.in_names[i] = names_in
            self.in_metas[i] = metas
            if i == 0:
                self.in_vals = vals
        self.recs = rec.blocks
        self.n_stages = len(self.recs)             # the blocks, plus the model's extra stages (GPT-2: with_tail)
        self.labels = [f"block_{b}" for b in range(self.n_stages)]
        self.record_s = time.time() - t0
        return self.recs

    def prepare(self, rows):
        """`record` + the programs compiled from the recorded streams against the plan."""
        import json
        import time

        from perseus import _pc
        if not hasattr(self, "recs"):
            self.record(rows)
        t0 = time.time()
        os.makedirs(self.work_dir, exist_ok=True)
        live, metas, self.in_pos = {}, {}, {}
        for b in range(self.n_stages):
            r, lab = self.recs[b], self.labels[b]
            d = os.path.join(self.work_dir, f"block_{b}")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "graph.json"), "w") as f:
                json.dump({"version": 2, "nodes": r.nodes}, f)
            names = self.in_names[b]
            ins = r.inputs()
            missing = [n for n in ins if n not in names]
            if missing:
                raise RuntimeError(f"block {b}: inputs {missing} are not the stage's input ciphertexts {names}")
            self.in_pos[b] = [names.index(n) for n in ins]          # program input i = stage input in_pos[i]
            # the twin knows the entries up to the first extra stage; past it (GPT-2's CutMax after the tail, which the
            # twin ran unplanned) a stage enters at the previous stage's compiled exit. `entry_compiled`: every stage
            # past the first does (a block whose exit the plan moves: Gemma-2's post norm ends it after the last
            # refresh landing, where the unplanned twin's levels are not the plan's)
            if b <= self.n_layers and (b == 0 or not getattr(self, "entry_compiled", False)):
                metas[lab] = {n: self.in_metas[b][names.index(n)] for n in ins}
            live[lab] = list(r.out_names)
        settings.check()
        self.progs = _pc.Program.compile(self.work_dir, self.plan_dir, config=self.cfg, blocks=self.labels,
                                         live_out=live, input_metas=metas, schedule=self.schedule)
        # registers: every block's outputs (the stage order), kept to the end (the per-block check reads them)
        self.reg, n = {}, 0
        for b in range(self.n_stages):
            p = self.progs[self.labels[b]]
            self.reg[b] = []
            for o in self.recs[b].out_names:
                self.reg[b].append((p.output_index(o), n))
                n += 1
        self.n_regs = n
        self.compile_s = time.time() - t0
        return self

    def linears(self):
        """The PCMM linears the blocks' finishes name: {name: PcmmLinear} (the model's encoded weights)."""
        from ..pcmm import PcmmLinear
        out = {}
        for b in range(self.n_layers):
            for lin in self.model.diag_weights(b).values():
                if isinstance(lin, PcmmLinear):
                    out[lin.name] = lin
        return out

    def session_kwargs(self):
        """The planned Session's arguments after (config, keys), which `Session.key_manifest` and `from_bundle` take
        too; records the plaintext aliases `setup` binds."""
        import hashlib

        from perseus import _pc

        from ..driver import register_levels
        progs = [self.progs[lab] for lab in self.labels]
        # plaintexts by value: the blocks' masks repeat (one resident slot per distinct (values, level))
        self.alias, uniq = {}, {}
        for b, p in enumerate(progs):
            r, lab = self.recs[b], self.labels[b]
            for nm, lv, _d, form in p.pt_refs:
                v = np.ascontiguousarray(r.pts[nm])
                key = "v/" + hashlib.blake2b(v.tobytes(), digest_size=12).hexdigest()
                # bind's store name: the block's own `pt_N` namespaced, a shared name as is
                store = f"{lab}/{nm}" if (form == "at_use" or nm.startswith("pt_")) else nm
                self.alias.setdefault(lab, {})[store] = key
                uniq.setdefault((key, lv), v)
        self.uniq = uniq
        # a compact plaintext slot holds the rows of its level (the chain's Q primes less the level); the deepest
        # plaintext sizes it
        pt_rows = self.pt_rows and max(self.pt_rows, _pc.chain_limbs(self.cfg["chain.preset"]) - min(lv for _k, lv in uniq))
        t = self.model.rt.dims.t
        specs = session_specs(self.linears().values(), t)
        reg_levels = register_levels(self.n_regs, [(progs[b], j, r) for b in range(self.n_stages) for j, r in self.reg[b]])
        return dict(pool=self.pool, pt_slots=len(uniq) + 8, programs=progs, regs=self.n_regs, pt_rows=pt_rows,
                    stc_cache=self.stc_cache, pcmm=specs or None, pcmm_cf=self.pcmm_cf, check_meta=self.check_meta,
                    reg_levels=reg_levels, pt_levels=[lv for _k, lv in uniq])

    def open_session(self, kw):
        from perseus import _pc
        self.session_args = kw
        return _pc.Session(self.cfg, self.keys, **kw)

    def key_manifest(self) -> str:
        """The key request of the opened session (`Session.key_manifest` on its own arguments): what `perseus run`
        checks the security of."""
        from perseus import _pc
        if self.session_args.get("tfhe"):
            raise NotImplementedError("Session.key_manifest does not list the TFHE keys")
        return _pc.Session.key_manifest(self.cfg, self.keys, **self.session_args)

    def setup(self, rows):
        """`prepare` (CPU) + the planned Session: routes, keys (+ the PCMM keys, then the secret is dropped), slab,
        registers, the PCMM service with every linear resident; every block bound, its plaintexts staged."""
        import time
        if not hasattr(self, "progs"):
            self.prepare(rows)
        t0 = time.time()
        kw = self.session_kwargs()
        progs, uniq, lins, specs = kw["programs"], self.uniq, self.linears(), kw["pcmm"] or []
        n_pts = len(uniq)
        from ..driver import plan_rot_scope
        self.rot_keys = plan_rot_scope(self.plan_dir, progs)
        self.sess = self.open_session(kw)
        self.store = self.sess.pt_store
        for b, p in enumerate(progs):
            p.bind(self.sess, self.store)
            p.alias_pts(self.alias.get(self.labels[b], {}))
        self.sess.complete_setup()
        if specs:
            for lin in lins.values():
                self.sess.pcmm_upload(lin.name, np.ascontiguousarray(lin.Wd, dtype=np.int8).tobytes())
        self.sess.drop_secret()
        staged = self.store.stage([(key, lv, v) for (key, lv), v in uniq.items()])
        n_refs = sum(len({(nm, lv) for nm, lv, _d, _f in p.pt_refs}) for p in progs)
        self.fhe = self.sess.fhe
        self.setup_s = time.time() - t0
        self.log(f"[planned] {len(progs)} programs, {self.n_regs} registers, {n_refs} plaintext keys = {n_pts} distinct "
                 f"(values, level) ({staged} staged), "
                 f"{len(specs)} PCMM linears, rotation keys {self.rot_keys[0]} (plan_rot_steps.json {self.rot_keys[1]}); "
                 f"record {self.record_s:.1f} s, compile {self.compile_s:.1f} s, "
                 f"session {self.sess.setup_seconds()[0]:.1f} s (keygen {self.sess.setup_seconds()[1]:.1f}), "
                 f"setup total {self.setup_s:.1f} s")
        self.log("[planned] " + self.sess.mem_report.replace("\n", " | "))
        return self

    def input_values(self, rows):
        """Block 0's input slot vectors for another prompt of the recorded length (the warm-up runners: GPT2_PF_WARMUP
        semantics), packed as the model's prefill packs them; checked against the recorded prompt's own."""
        from ..blocked import blocked_slots

        def pack(r):
            if switch("PF_LAYOUT", "") == "blocked":
                return [v for row in blocked_slots(r, self.ch, self.model.blocks) for v in row]
            return prompt_slots(r, self.ch, self.model.rt.dims)
        if not hasattr(self, "_rows_ok"):
            mine = pack(self.rows)
            if len(mine) != len(self.in_vals) or not all(np.allclose(a, b, atol=1e-9) for a, b in zip(mine, self.in_vals)):
                raise RuntimeError("PlannedPrefill.input_values: the packing does not reproduce the recorded block-0 inputs")
            self._rows_ok = True
        if np.asarray(rows).shape != np.asarray(self.rows).shape:
            raise ValueError(f"warm-up rows {np.asarray(rows).shape}: the programs were compiled for {np.asarray(self.rows).shape}")
        return pack(rows)

    # ── the device run ──
    def run(self, on_block=None, vals=None, x0=None):
        """The forward on the device (asynchronous until the caller decrypts); `on_block(b, info)` after each block's
        issue; `vals`: block 0's input slot vectors (default: the recorded prompt's; `input_values` for another);
        `x0`: block 0's inputs already encrypted (a client's) instead. Returns the last stage's output registers."""
        if x0 is None:
            x0 = self.encrypt_inputs(self.in_vals if vals is None else vals)
        info = []
        for b in range(self.n_stages):
            p = self.progs[self.labels[b]]
            if b == 0:
                ins = [x0[j] for j in self.in_pos[0]]
            else:
                prev = [reg for _j, reg in self.reg[b - 1]]
                ins = [prev[j] for j in self.in_pos[b]]
            info.append(p.run(ins, list(self.reg[b])))
            if on_block is not None:
                on_block(b, info[-1])
        return [reg for _j, reg in self.reg[self.n_stages - 1]]

    def encrypt_inputs(self, vals):
        """Block 0's input slot vectors encrypted by `Fhe.encrypt_many` (the same ciphertexts as one `encrypt` after
        another, the encodings in parallel beside the error draws); PC_ENC_MANY=0: one `encrypt` after another."""
        if switch("PC_ENC_MANY", "1") != "0" and hasattr(self.fhe, "encrypt_many"):
            return self.fhe.encrypt_many(list(vals), [(int(lv), int(dg)) for lv, dg in self.in_metas[0]])
        return [self.fhe.encrypt(v, lv, dg) for v, (lv, dg) in zip(vals, self.in_metas[0])]

    def verify_graphs(self, vals=None):
        """Graph replay against eager issue on one set of ciphertexts (the runners' PF_GRAPH_VERIFY=1, after a forward
        that captured the graphs): block 0's inputs encrypted once, the forward replayed from the graphs, then issued
        eager (`Session.set_graphs(False)`), every stage's output decrypted after its issue and compared; then one
        timed forward each way without decryptions. Returns {"worst", "exact", "stages": [(max|graph - eager|,
        max|eager|)], "served": {mode: per-stage letters}, "eager_s", "graph_s"}; exact = worst 0, every stage
        replayed."""
        import time
        vals = self.in_vals if vals is None else vals
        x0 = [self.fhe.encrypt(v, lv, dg) for v, (lv, dg) in zip(vals, self.in_metas[0])]
        outs, served, times = {}, {}, {}
        try:
            for mode in ("graph", "eager"):
                self.sess.set_graphs(mode == "graph")
                dumps, letters = [], []
                t = time.time()
                self.run(x0=x0, on_block=lambda b, i: (letters.append(i["served"][0]), dumps.append(
                    np.stack(self.decrypt([r for _j, r in self.reg[b]])))))
                self.fhe.device_sync()
                outs[mode], served[mode] = dumps, "".join(letters)
                self.log(f"[verify] {mode} forward {time.time() - t:.2f}s (with per-stage decryptions), "
                         f"served {served[mode]}")
            for mode in ("eager", "graph"):
                self.sess.set_graphs(mode == "graph")
                t = time.time()
                self.run(x0=x0)
                self.fhe.device_sync()
                times[mode] = time.time() - t
                self.log(f"[verify] timed {mode} forward {times[mode]:.2f}s")
        finally:
            self.sess.set_graphs(True)
        stages = [(float(np.abs(g - e).max()), float(np.abs(e).max())) for g, e in zip(outs["graph"], outs["eager"])]
        for b, (d, m) in enumerate(stages):
            self.log(f"[verify] stage {b}: max|graph - eager| = {d:.3g} (max|eager| {m:.3g})")
        worst = max(d for d, _m in stages)
        exact = worst == 0.0 and set(served["graph"]) == {"r"}
        self.log(f"[verify] {'BIT-EXACT' if exact else 'DIFFERS'}: worst {worst:.3g}, graph forward served "
                 f"{served['graph']}; timed eager {times['eager']:.2f}s, graph {times['graph']:.2f}s")
        return {"worst": worst, "exact": exact, "stages": stages, "served": served, "eager_s": times["eager"],
                "graph_s": times["graph"]}

    def ct(self, reg):
        from perseus import _pc
        return _pc.Program.reg_ct(self.sess, reg)

    def decrypt(self, regs):
        """Slot vectors (complex) of the registers (synchronous)."""
        return [np.asarray(self.fhe.decrypt_slots_complex(self.ct(r))) for r in regs]

    def hidden(self, b=None):
        """(T, dim) rows of block b's output (default: the last), decrypted and unpacked like `model.hidden`."""
        import types
        b = self.n_layers - 1 if b is None else b
        vals = self.decrypt([reg for _j, reg in self.reg[b]])
        shim = types.SimpleNamespace(ops=types.SimpleNamespace(decrypt_slots_complex=lambda v: v),
                                     dims=self.model.rt.dims)
        if switch("PF_LAYOUT", "") == "blocked":
            from ..blocked import decrypt_blocked
            B = self.model.blocks
            return decrypt_blocked(shim, [vals[g * B.Kh:(g + 1) * B.Kh] for g in range(len(vals) // B.Kh)], self.ch, B,
                                   self.model.rt.dims.dim)
        return decrypt_prompt(shim, vals, self.ch, self.model.rt.dims.dim)

    def close(self):
        self.sess.close()
