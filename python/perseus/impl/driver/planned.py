"""Planned mode on the compiled runtime: one Program.run per stage, the weights resident (GPT-2 decode)."""
from __future__ import annotations

import json
import os
import threading
import time

import numpy as np

from perseus import settings

from .diff import diff_block
from .plans import plan_rot_scope
from .programs import register_levels

# ── planned mode on the new runtime: per-stage Program.run ─────────────────────────────────────────────────────────
#
# A compiled block program fixes the op stream; what changes with the position is public and data-independent: a
# few scalars (the LayerNorm centering constant, the softmax's kc-dependent constants), the K/V lane rotations
# (rot(-pos)), the per-step masks, and, at the first tokens, the K/V push into an empty cache (`x + 0` instead of
# `x + cache`, a rotation by 0 written as `x + 0`). `Recorder` runs the model on the CPU recorder (fakecap) one
# token ahead and gives, per block, the op stream, the plaintext values by graph name and which ciphertext objects
# were read as inputs. `PlannedRun` compiles the blocks once from the reference token's stream (a token whose K/V
# push reads a non-empty cache), keeps the K/V states live out, binds them on a planned Session, and per token:
# checks the token's stream against the reference (strict, like the old runtime's plan binding), sets the dynamic
# scalars / rotations, re-encodes the plaintexts whose values changed (in place: the graphs stay valid), and runs
# every block in Rust (Program.run: graphs between the dynamic steps, GIL released).


class PlannedRun:
    """PLANNED on the new runtime (see above). `recorder`: a Recorder on the model's CPU twin; `labels[i]`: the
    program label of stage i (+ CutMax after the stages). `variants` {label: stage}: more programs compiled from a
    stage's stream under the plan's `block_<b>_<variant>_placement.json` (e.g. block 0 for a token fed back by
    generation); they share the stage's registers, dynamic steps and plaintext values. `pt_cache`: `precompute`
    encodes every position's plaintexts once into a device cache, and a token copies its position's into their
    slots instead of encoding them (a few positions: GPT-2's 16 hold 1550 distinct values, 7.4 GB). `schedule`: the
    compile's K-batching order (`Program.compile(schedule=)`: "program", "siblings", "lockstep")."""

    def __init__(self, recorder, plan_dir, config, labels, keys, *, ref_token=2, probe=4, work_dir, pt_rows=0,
                 dyn_rot=None, stc_cache=8, pool=16, log=print, variants=None, schedule="program",
                 pt_cache=False):
        self.rec, self.plan_dir, self.cfg, self.labels, self.keys = recorder, plan_dir, config, labels, keys
        self.variants = dict(variants or {})
        self.schedule = schedule          # Program.compile's op order (siblings: refresh pairs)
        self.ref_token, self.probe, self.work_dir, self.pt_rows = ref_token, probe, work_dir, pt_rows
        self.pt_cache = pt_cache
        self.dyn_rot = list(dyn_rot) if dyn_rot is not None else [-i for i in range(-1, 32)]
        self.stc_cache, self.pool, self.log = stc_cache, pool, log
        self.debug = False
        self.records, self._next = {}, None
        self._twin = None                  # the position the CPU twin recorded last (its sequence runs from 0 up to it)
        self.stats = []
        self._pre, self._staged, self._keys, self._alias = {}, None, {}, {}
        self._ahead = None
        self.kv_first = {}                 # {block: {input index: Ct}}: its fixed states (`give_kv`)

    # ── setup ──
    def _record(self, t, rows, argmax):
        if t not in self.records:
            self.records[t] = self.rec.token(t, rows[t], argmax)
            self._twin = t
        return self.records[t]

    def _twin_entry(self):
        """On the alternating chain n32sp the CPU twin must take StC-first's entry where the plan's runtime does (its
        FAKECAP_STC_ENTRY = the recipe's PLAN_STC_FIRST_ENTRY): from n32's (46) it captures a deliberate dense refresh
        whose input sits past it at the shipped order's landing, which the compile could reach only by a dense raise
        drop into the user region (refused there: compile::user_region_sites)."""
        if self.cfg["chain.preset"] not in ("n32sp", "n32sph"):
            return
        cmd = os.path.join(self.plan_dir, "PLAN_CMD.txt")
        want = None
        for line in open(cmd).read().splitlines() if os.path.exists(cmd) else []:
            if line.startswith("recipe="):
                for kv in line[len("recipe="):].split():
                    if kv.startswith("PLAN_STC_FIRST_ENTRY="):
                        want = int(kv.split("=", 1)[1])
        got = getattr(self.rec.model.inf.fhe, "stc_entry", None)
        if want is not None and got is not None and int(got) != want:
            raise RuntimeError(f"the CPU twin's StC-first entry is {got} (FAKECAP_STC_ENTRY), the plan's {want}: "
                               f"n32sp's twin must take the chain's own")

    def prepare(self, rows, argmax=False):
        """CPU part of the setup: the probe tokens' streams, the programs compiled from the reference token's, the
        dynamic steps, the register map."""
        from perseus import _pc
        t0 = time.time()
        self.argmax_stage = argmax             # the stages recorded (CutMax included): `token`'s default
        self._twin_entry()
        self.rec.values = self.debug           # the debug check compares the recorder's float values
        for t in range(min(self.probe, len(rows))):
            self._record(t, rows, argmax)
        if self.ref_token not in self.records:
            raise RuntimeError(f"the reference token {self.ref_token} needs {self.ref_token + 1} input rows")
        ref = self.records[self.ref_token]
        self.ref = ref
        # the reference stream as a graph dir; the K/V states (and every stage output) stay live out. Fixed states
        # (model.fixed_cache_keys(b): a cache filled before the first token and only read, an encoder-decoder's
        # cross-attention) are no outputs: every token passes the given ciphertexts in (`give_kv`)
        live, self.kv, self.kv_fixed = {}, {}, {}
        fixed_keys = getattr(self.rec.model, "fixed_cache_keys", lambda b: ())
        os.makedirs(self.work_dir, exist_ok=True)
        for b, r in ref.items():
            lab = self.labels[b]
            d = os.path.join(self.work_dir, f"block_{lab.split('_')[1]}")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "graph.json"), "w") as f:
                json.dump({"version": 2, "nodes": r.nodes}, f)
            prev = self.records[self.ref_token - 1][b]
            ins = r.inputs()
            fk = set(fixed_keys(b)) if b < self.rec.n_layers else set()
            kv, fixed = [], {}
            for i, n in enumerate(ins):
                o = r.objs.get(n)
                if o is None or id(o) not in prev.final:
                    continue
                key = r.kv_pre.get(id(o))
                if key in fk:
                    fixed[key] = i
                else:
                    kv.append((i, prev.final[id(o)]))
            live[lab] = list(r.out_names) + [nm for _, nm in kv]
            self.kv[b], self.kv_fixed[b] = kv, fixed
        # the K/V inputs enter as the previous token left them (the recorder's state when read); the stage input
        # enters at the previous block's compiled exit (compile_dir chains them)
        metas = {self.labels[b]: {r.inputs()[i]: r.metas[r.inputs()[i]]
                                  for i in [i for i, _ in self.kv[b]] + list(self.kv_fixed[b].values())}
                 for b, r in ref.items()}
        # block 0's input as the twin encoded it (a model may enter every token at a refresh landing's degree)
        ins0 = ref[0].inputs()
        metas[self.labels[0]][ins0[0]] = ref[0].metas[ins0[0]]
        # a variant enters at its own landing (block_0_feedback: the feedback's refresh), not block 0's encoding
        for lab, b in self.variants.items():
            live[lab] = live[self.labels[b]]
            metas[lab] = {k: v for k, v in metas[self.labels[b]].items() if k != ref[b].inputs()[0]}
        settings.check()
        self.progs = _pc.Program.compile(self.work_dir, str(self.plan_dir), config=self.cfg,
                                         blocks=[self.labels[b] for b in ref] + list(self.variants), live_out=live,
                                         input_metas=metas, schedule=self.schedule)
        # dynamic steps: everything a probe token changes
        dyn = {b: set() for b in ref}
        for t, rec in self.records.items():
            for b in ref:
                s, k, _ = diff_block(ref[b], rec[b], self.kv_fixed.get(b, ()))
                dyn[b] |= set(s) | set(k)
        # registers: per block its K/V states, then the stage outputs (carry)
        self.reg = {}
        n = 0
        for b in sorted(ref):
            p = self.progs[self.labels[b]]
            self.reg[b] = {"kv": [], "out": []}
            for i, nm in self.kv[b]:
                self.reg[b]["kv"].append((i, p.output_index(nm), n)); n += 1
            for o in ref[b].out_names:
                self.reg[b]["out"].append((p.output_index(o), n)); n += 1
        for lab, b in self.variants.items():
            p = self.progs[lab]
            self.reg[lab] = {"kv": [(i, p.output_index(nm), r) for (i, nm), (_i, _j, r) in zip(self.kv[b], self.reg[b]["kv"])],
                             "out": [(p.output_index(o), r) for o, (_j, r) in zip(ref[b].out_names, self.reg[b]["out"])]}
        # the reference values of the dynamic steps: a token that matches the reference there sets them back
        self.ref_dyn = {}
        for b, r in ref.items():
            byname = {nd["output"]: nd for nd in r.nodes}
            vals = {}
            for nm in dyn[b]:
                nd = byname[nm]
                if nd["op_type"] == "rotate":
                    vals[nm] = ("r", int(nd["inputs"][1][4:-1]))
                else:
                    vals[nm] = ("s", float(nd["args"]["scalar"]))
            self.ref_dyn[b] = vals
        self.dyn, self.n_regs = dyn, n
        self.prepare_s = time.time() - t0
        return self

    def setup(self, rows, argmax=False):
        """`prepare` (CPU) + the planned Session: routes, keys, slab, registers; every block bound."""
        t0 = time.time()
        if not hasattr(self, "progs"):
            self.prepare(rows, argmax)
        ref, dyn, n = self.ref, self.dyn, self.n_regs
        kw = self.session_kwargs()
        progs, n_pts = kw["programs"], kw["pt_slots"] - 8
        self.rot_keys = plan_rot_scope(self.plan_dir, progs, self.dyn_rot)
        self.sess = self.open_session(kw)
        self.store = self.sess.pt_store
        for b, lab in [(b, self.labels[b]) for b in sorted(ref)] + [(b, lab) for lab, b in self.variants.items()]:
            p = self.progs[lab]
            p.bind(self.sess, self.store)
            if dyn[b]:
                p.mark_dynamic(sorted(dyn[b]))
        self.sess.complete_setup()
        self.fhe = self.sess.fhe
        self._pt_vals = {}
        self.setup_s = time.time() - t0 + getattr(self, "prepare_s", 0.0)
        self.log(f"[planned] {len(progs)} programs from token {self.ref_token}'s stream, "
                 f"{sum(len(v) for v in dyn.values())} dynamic steps, {n} registers, {n_pts} plaintexts; "
                 f"rotation keys {self.rot_keys[0]} (plan_rot_steps.json {self.rot_keys[1]}); "
                 f"session setup {self.sess.setup_seconds()[0]:.1f} s (keygen {self.sess.setup_seconds()[1]:.1f}), "
                 f"total {self.setup_s:.1f} s")
        self.log("[planned] " + self.sess.mem_report.replace("\n", " | "))
        return self

    def session_kwargs(self):
        """The planned Session's arguments after (config, keys); `Session.key_manifest` / `from_bundle` take the same."""
        keys = [(self.labels[b], b) for b in sorted(self.ref)] + [(lab, lab) for lab in self.variants]
        progs = [self.progs[lab] for lab, _k in keys]
        pt_levels = [l for p in progs for _nm, l in sorted({(nm, l) for nm, l, _d, _f in p.pt_refs})]
        writes = []
        for lab, k in keys:
            p = self.progs[lab]
            writes += [(p, j, r) for _i, j, r in self.reg[k]["kv"]] + [(p, j, r) for j, r in self.reg[k]["out"]]
        reg_levels = register_levels(self.n_regs, writes)
        return dict(pool=self.pool, pt_slots=len(pt_levels) + 8, programs=progs, regs=self.n_regs, pt_rows=self.pt_rows,
                    dyn_rot=self.dyn_rot, stc_cache=self.stc_cache, reg_levels=reg_levels, pt_levels=pt_levels)

    def open_session(self, kw):
        from perseus import _pc
        return _pc.Session(self.cfg, self.keys, **kw)

    def input_ct(self, t, rows, p):
        """Block 0's input of token t, encrypted at the program's input level."""
        return self.fhe.pack_tokens(np.asarray([rows[t]], dtype=np.float64), p.inputs[0][1])

    def precompute(self, rows, argmax=False):
        """Setup: every position's patch (its dynamic-step values, the K/V inputs it reads as an empty cache, the
        plaintexts whose values differ from the previous position's), so that a token's in-clock work is setting
        and staging them. The twin records structure only, on the session's public rows, so a position's patch
        depends on the position alone. Plaintexts that hold equal values at every position (the blocks' step masks)
        share one slot (`alias_pts`), so a position stages each changed value once. Once, before the first run."""
        import hashlib
        if self.debug:
            return self
        if self._alias:
            raise RuntimeError("precompute: the plaintexts are already aliased")
        t0, n = time.time(), len(rows)
        self._keys = {lab: p.pt_keys() for lab, p in self.progs.items()}
        steps, pts = [], []
        # the positions the twin recorded in one sequence from 0 (the probe tokens) are taken as recorded; it goes on
        # from the last of them
        k = self._twin + 1 if self._twin is not None and all(u in self.records for u in range(self._twin + 1)) else 0
        for t in range(n):
            calls, zero, vals = self._steps(t, self.records[t] if t < k else self.rec.token(t, rows[t], argmax))
            if pts:                        # equal values share the previous position's array
                last = dict(pts[-1])
                vals = [(key, last[key] if key in last and np.array_equal(last[key], v) else v) for key, v in vals]
            steps.append((calls, zero))
            pts.append(vals)
        if n > k:
            self._twin = n - 1
        # a plaintext's name in the store: the digest of its values at every position (checked equal within a name)
        digest, traj, first = {}, {}, {}
        for i, (key, _v) in enumerate(pts[0]):
            h = hashlib.blake2b(digest_size=12)
            for t in range(n):
                v = pts[t][i][1]
                if id(v) not in digest:
                    a = np.ascontiguousarray(v)
                    digest[id(v)] = hashlib.blake2b(f"{a.dtype.str}{a.shape}".encode() + a.tobytes(),
                                                    digest_size=12).digest()
                h.update(digest[id(v)])
            name = traj[key] = "v/" + h.hexdigest()
            j = first.setdefault(name, i)
            if j != i and not all(np.array_equal(pts[t][j][1], pts[t][i][1]) for t in range(n)):
                raise RuntimeError(f"precompute: digest collision between {pts[0][j][0]} and {key}")
        self._alias = {nm: name for (nm, _lv), name in traj.items()}
        for lab, p in self.progs.items():
            p.alias_pts({nm: self._alias[nm] for nm, _lv in self._keys[lab]})
        for t in range(n):
            for prev in (None, n - 1) if t == 0 else (t - 1,):
                staged = dict(pts[prev]) if prev is not None else {}
                items = []
                for key, v in pts[t]:
                    old = staged.get(key)
                    if old is None or (old is not v and not np.array_equal(old, v)):
                        items.append((*key, v))
                        staged[key] = v
                self._pre[(prev, t)] = {"calls": steps[t][0], "zero": steps[t][1], "items": self._shared(items)}
        self.log(f"[planned] {n} positions precomputed in {time.time() - t0:.1f} s: {len(set(traj.values()))} "
                 f"plaintext slots for {len(traj)} keys, {len(self._pre[(0, 1)]['items']) if n > 1 else 0} staged "
                 f"per position")
        if self.pt_cache:
            self._cache_positions()
        return self

    def _cache_positions(self):
        """`pt_cache`: every staged value of every position encoded once into the session's position cache
        (`PtStore.cache`, one copy per distinct value and level), each patch's items as the copies to restore
        (`PtStore.restore`), and the first token's plaintexts staged whole now, so that no token encodes a plaintext.
        The copies are the encoder's own output: a token's plaintexts are bit for bit those it would encode."""
        import hashlib
        t0, digest, ids, todo = time.time(), {}, {}, []
        def key(nm, lv, v):
            if id(v) not in digest:
                a = np.ascontiguousarray(v)
                digest[id(v)] = hashlib.blake2b(f"{a.dtype.str}{a.shape}".encode() + a.tobytes(), digest_size=16).digest()
            return nm, lv, digest[id(v)]
        first = self._pre.get((None, 0))
        for k, pre in self._pre.items():
            if pre is first:
                continue
            for nm, lv, v in pre["items"]:
                c = key(nm, lv, v)
                if c not in ids:
                    ids[c] = len(todo)
                    todo.append((nm, lv, v))
        got = self.store.cache(todo)
        for k, pre in self._pre.items():
            pre["restore"] = [] if pre is first else [(nm, lv, got[ids[key(nm, lv, v)]]) for nm, lv, v in pre["items"]]
        if first is not None:                    # the cache left each slot holding its last copy: position 0 now
            self.store.stage(first["items"])
        self.log(f"[planned] position cache: {len(todo)} plaintexts encoded in {time.time() - t0:.1f} s; "
                 f"{max((len(p['restore']) for p in self._pre.values()), default=0)} copied per position")

    def _shared(self, items):
        """Staged items [(name, level, values)] under their shared store names, one per name and level."""
        if not self._alias:
            return items
        out = {}
        for nm, lv, v in items:
            out.setdefault((self._alias[nm], lv), v)
        return [(nm, lv, v) for (nm, lv), v in out.items()]

    # ── per token ──
    def _steps(self, t, recs):
        """Token t's streams checked against the reference: the dynamic-step calls [(program, kind, name, value)],
        the K/V inputs read as an empty cache {block: positions}, and the plaintext values [((name, level), v)] by
        the programs' own plaintext names."""
        calls, zero, vals = [], {}, []
        keys = self._keys
        for b, r in recs.items():
            labs = [self.labels[b]] + [lab for lab, vb in self.variants.items() if vb == b]
            s, k, z = diff_block(self.ref[b], r, self.kv_fixed.get(b, ()))
            for nm, (kind, v0) in self.ref_dyn[b].items():
                v = s.pop(nm, v0) if kind == "s" else k.pop(nm, v0)
                calls += [(self.progs[lab], kind, nm, v) for lab in labs]
            if s or k:
                raise RuntimeError(f"token {t} block {b}: steps the probe tokens kept constant change: {sorted(s) + sorted(k)}")
            zero[b] = z
            vals += [((nm, lv), r.pts[nm.split("/", 1)[1]]) for lab in labs
                     for nm, lv in keys.get(lab) or self.progs[lab].pt_keys()]
        return calls, zero, vals

    def _apply(self, calls, items, restore=None):
        for p, kind, nm, v in calls:
            if kind == "s":
                p.set_scalar(nm, v)
            else:
                p.set_rotation(nm, v)
        if restore is not None:
            if restore:
                self.store.restore(restore)
        elif items:
            self.store.stage(items)

    def _patch(self, t, recs):
        """Check token t's streams, set the dynamic arguments, stage the plaintexts whose values changed."""
        calls, zero, vals = self._steps(t, recs)
        items = []
        for (nm, lv), v in vals:
            old = self._pt_vals.get((nm, lv))
            if old is None or (old is not v and not np.array_equal(old, v)):
                items.append((nm, lv, v))
                self._pt_vals[(nm, lv)] = v
        items = self._shared(items)
        self._apply(calls, items)
        return zero, len(items)

    def give_kv(self, b, cts):
        """Block b's fixed states (model.fixed_cache_keys), {cache key: Ct}: passed in at every token."""
        missing = sorted(set(self.kv_fixed.get(b, {})) - set(cts))
        if missing:
            raise KeyError(f"block {b}: fixed states not given: {missing[:4]}")
        self.kv_first[b] = {self.kv_fixed[b][k]: ct for k, ct in cts.items() if k in self.kv_fixed[b]}

    def _run_block(self, b, t, zero, first_in, variant=None):
        key = variant or b
        p = self.progs[variant or self.labels[b]]
        ins = [None] * len(p.inputs)
        ins[0] = first_in
        for i, _j, r in self.reg[key]["kv"]:
            ins[i] = None if (t == 0 or i in zero.get(b, ())) else r
        if self.kv_fixed.get(b):
            if b not in self.kv_first:
                raise RuntimeError(f"block {b} reads fixed states: give them first (give_kv)")
            for i, ct in self.kv_first[b].items():
                ins[i] = ct
        outs = [(j, r) for _i, j, r in self.reg[key]["kv"]] + list(self.reg[key]["out"])
        return p.run(ins, outs)

    def token(self, t, rows, argmax=None, entry=None, variant=None):
        """Issue token t's forward (the blocks and the tail) on the device; returns (the tail output's register,
        record of host times). Asynchronous: decrypting the register waits for it. `entry`: block 0's input (a
        register, e.g. a fed-back token) instead of row t encrypted, run on block 0's program `variant`. `argmax`
        (default: as prepared) records CutMax too: token 0 re-records, and its record stages CutMax's plaintexts."""
        tt = time.time()
        if argmax is None:
            argmax = getattr(self, "argmax_stage", False)
        if self._next is not None:
            self._next.join()
            self._next = None
        pre = self._pre.get((self._staged, t))
        if self._ahead is not None and self._ahead != t:
            raise RuntimeError(f"token {t} after position {self._ahead}'s patch (patch_ahead)")
        if pre is not None and not self.debug:
            t_rec = 0.0
            if self._ahead is None:
                self._apply(pre["calls"], pre["items"], pre.get("restore"))
            self._ahead = None
            self._zero, n_staged = pre["zero"], len(pre["items"])
            self._pt_vals.clear()          # the existing path, if ever taken next, restages every plaintext
        else:
            if t == 0:
                # a new sequence: the twin replays it from its start, the reference token included (a stream cached
                # from an earlier sequence would skip that position's K/V push, and every later position would be
                # recorded against a cache one entry short); `self.ref` keeps the compiled reference
                self.records.clear()
            recs = self._record(t, rows, argmax)
            t_rec = time.time() - tt
            # the next token's stream is recorded on the CPU while this one is patched, issued and run (started
            # before the issue, which the device paces: started after it, the record runs into the next token)
            if t + 1 < len(rows) and (t + 1) not in self.records and (t, t + 1) not in self._pre and not self.debug:
                self._next = threading.Thread(target=self._record, args=(t + 1, rows, argmax))
                self._next.start()
            self._zero, n_staged = self._patch(t, recs)
        self._staged = t
        t_patch = time.time() - tt - t_rec
        info = []
        n_blocks = self.rec.n_layers + 1
        for b in range(n_blocks):
            if b == 0:
                x = self.input_ct(t, rows, self.progs[self.labels[0]]) if entry is None else entry
            else:
                x = self.reg[b - 1]["out"][0][1]
            info.append(self._run_block(b, t, self._zero, x, variant if b == 0 else None))
            if self.debug:
                self._check(t, b, recs[b])
        t_issue = time.time() - tt - t_rec - t_patch
        for old in [k for k in list(self.records) if k < t and k != self.ref_token]:
            self.records.pop(old)
        rec = {"record_s": round(t_rec, 3), "patch_s": round(t_patch, 3), "issue_s": round(t_issue, 3),
               "staged": n_staged, "served": "".join(i["served"][0] for i in info)}
        return self.reg[n_blocks - 1]["out"][0][1], rec

    def patch_ahead(self, t):
        """Apply position t's precomputed patch now (its dynamic steps, and its plaintexts, ordered on the device after
        the work issued so far), so that `token(t)` issues its blocks at once: a server calls it once it has answered
        the position before, while it waits for t's input. Returns whether a patch was applied."""
        pre = self._pre.get((self._staged, t))
        if pre is None or self.debug or self._ahead is not None:
            return False
        self._apply(pre["calls"], pre["items"], pre.get("restore"))
        self._ahead = t
        return True

    def _check(self, t, b, r):
        """Debug: the block's output and K/V states decrypted vs the recorder's float values (synchronous)."""
        def rel(reg, obj):
            got = np.asarray(self.fhe.decrypt_slots_complex(self.ct(reg)))
            ref = np.asarray(obj.vec)
            return float(np.max(np.abs(got[:ref.shape[0]] - ref)) / max(np.max(np.abs(ref)), 1e-30))
        outs = r.out if isinstance(r.out, (list, tuple)) else [r.out]
        e_out = max(rel(reg, o) for (_j, reg), o in zip(self.reg[b]["out"], outs))
        kv = self.stage_kv_objs(b, r)
        errs = [(nm, rel(reg, o) if o is not None else None) for (_i, _j, reg), o, (_k, nm) in zip(self.reg[b]["kv"], kv, self.kv[b])]
        e_kv = max([e for _n, e in errs if e is not None] or [0.0])
        self.log(f"[planned:check] tok{t} block {b}: out {e_out:.3g} kv {e_kv:.3g}")
        if b == 0:
            self.log("[planned:check]   kv " + " ".join(f"{n}:{'-' if e is None else f'{e:.2g}'}" for n, e in errs))

    def stage_kv_objs(self, b, r):
        """The recorder's K/V objects of block b at the end of its token, in register order (debug)."""
        caches = self.rec.model.stage_caches(b)
        objs = caches[0] if caches else []
        return [next((o for o in objs if r.final.get(id(o)) == nm), None) for _i, nm in self.kv[b]]

    def argmax(self, t):
        """Issue the CutMax block on the last forward's tail output; returns the z register."""
        b = self.rec.n_layers + 1
        self._run_block(b, t, self._zero, self.reg[b - 1]["out"][0][1])
        return self.reg[b]["out"][0][1]

    def ct(self, reg):
        from perseus import _pc
        return _pc.Program.reg_ct(self.sess, reg)

    def close(self):
        if self._next is not None:
            self._next.join()
        self.sess.close()
