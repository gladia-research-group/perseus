"""The CPU half of a streamed planned run: every token recorded, grouped into program classes, each class compiled."""
from __future__ import annotations

import json
import os
import shutil
import time

import numpy as np

from perseus import settings
from perseus.settings import switch

from .diff import _sig, diff_block
from .plans import check_plan_windows, v_state_levels, window_index
from .programs import chain_stages


class StreamedPrograms:
    """The program classes of a StreamedPlannedRun (its arguments are described there): `prepare` fills `classes`,
    `records` and the K/V units; no device is touched."""

    def __init__(self, recorder, plan_dir, config, labels, keys, *, work_dir, streams, stream_rows, prefix=None,
                 kv_init=None, input_vec=None, routes_for=None, frames=None, stc_cache=8, pool=16, base_routes=(256, 1),
                 size=None, dense_fallback=False, extra_pt_slots=0, argmax=False, pt_slots=None, slim=False, log=print,
                 schedule="program", plan_windows=None, pt_cache=False, variants=None):
        self.rec, self.plan_dir, self.cfg, self.labels, self.keys = recorder, plan_dir, config, labels, keys
        # generation (labels past CutMax: the feedback stage n+2, `feedback`): `variants` {label: stage}, a stage's
        # program for a fed-back token (block_0_feedback), compiled per class from the same stream under its own plan
        self.variants = dict(variants or {})
        self.refresh_ops = {}              # {(level, deg): the recorded bootstrap of such an input}: `refresh`
        self.refreshes = {}                # {(level, deg): its program}
        self.kv_first = {}                 # {block: {cache key: Ct}}: its fixed states (model.fixed_cache_keys, give_kv)
        self.pt_cache = pt_cache        # every position's plaintexts staged at setup (`setup`, `_patch`)
        self.plan_windows = [(int(b), str(d)) for b, d in plan_windows] if plan_windows else None
        if self.plan_windows:
            self.window_rot = check_plan_windows([plan_dir] + [d for _b, d in self.plan_windows])
        self.schedule = schedule          # Program.compile's op order (siblings: refresh pairs)
        self.work_dir, self.streams, self.stream_rows, self.prefix = work_dir, dict(streams), stream_rows, prefix
        self.input_vec = input_vec or (lambda row: row)
        self.size = size                   # the model geometry (Session size=: token packing, inf.size)
        # the K/V states before token 0: `prefix(b)` {key suffix: slot vector} encrypted at the twin's entry metadata
        # (the BOS prefix), or `kv_init(run, b)` {key suffix: device Ct} of block b (a prefill's hand-off)
        self.kv_init = kv_init
        self.dense_fallback, self.extra_pt_slots = dense_fallback, extra_pt_slots
        self.argmax_stage, self.pt_slots, self.slim = argmax, pt_slots, slim
        self.routes_for, self.frames = routes_for, frames
        self.stc_cache, self.pool, self.log = stc_cache, pool, log
        self.dyn_rot = []
        self.base_routes = tuple(base_routes)
        self.records = {}
        self.n = recorder.n_layers
        self.debug = False
        # debug: (token, block) whose intermediates (up to `tap_per_step` op outputs per step, or every output of
        # `tap_steps`) are kept as program outputs and compared with the twin's values (`tap_report`)
        self.tap, self.tap_per_step, self.tap_steps = None, 4, set()
        self.snaps, self.taps = {}, []
        self.tail = True                   # run the tail (False: a truncated model's test run, blocks only)
        self.check_meta = False            # debug: every op's device metadata vs the compiled one (eager replay)

    def plan_for(self, pos):
        """(window index, plan dir) serving position `pos`: (None, plan_dir) without plan windows."""
        if not self.plan_windows:
            return None, self.plan_dir
        w = window_index(self.plan_windows, pos)
        return w, self.plan_windows[w][1]

    def v_plans(self, pos):
        """The plans that read a V state pushed at position `pos`: its window's and every later one's."""
        if not self.plan_windows:
            return self.plan_dir
        return tuple(d for _b, d in self.plan_windows[window_index(self.plan_windows, pos):])

    def _ukey(self, b, key):
        """A cache key `impl.b<b>.vb.3` as its suffix `vb.3`."""
        pre = f"impl.b{b}."
        return key[len(pre):] if key.startswith(pre) else key

    def _uid(self, b, key):
        """The K/V unit of cache key `key` read or written by stage b."""
        return b * self.U + self.unit[self._ukey(b, key)]

    def prepare(self, rows):
        """Record every token, group them into program classes, compile each class. A token joins its class as it is
        recorded: its diff against the class's reference is taken then (and, `slim`, its op stream dropped)."""
        t0 = time.time()
        self.rec.values = self.debug
        self.classes, self.class_of = [], {}
        keyidx, by_hash = {}, {}
        seen, self.n_pts, self.pt_new = None, 0, 0
        # fixed states (a cache filled before the first token and only read: an encoder-decoder's cross-attention) are
        # no units: every token passes the given ciphertexts in (`give_kv`); set before the recording (a class closed
        # while recording, `_close_class`, reads them)
        fixed_keys = getattr(self.rec.model, "fixed_cache_keys", lambda b: ())
        self.fixed = {b: set(fixed_keys(b)) for b in range(self.n)}
        unit = self.rec.model.rt.ops.unit
        for t in range(len(rows)):
            if t in self.records:
                continue
            tt = time.time()
            levels = v_state_levels(self.v_plans(t + self.rec.first), self.n, unit)
            for kv, lv in zip(getattr(self.rec.model, "kv", ()), levels):
                if hasattr(kv, "v_level"):
                    kv.v_level = lv
            rec = self.records[t] = self._record_tapped(t, rows) if self.tap and self.tap[0] == t else \
                self.rec.token(t, rows[t], self.argmax_stage)
            if self.slim:
                self._canon_pts(rec, self.records.get(t - 1), by_hash)
            # plaintext slots: the distinct values a token reads, the most a token reads that the one before did not
            have = {(id(rec[b].pts[nm]), lv_) for b in rec for nm, lv_ in self._pt_names(rec, b)}
            self.n_pts = max(self.n_pts, len(have))
            fresh = len(have - seen) if seen is not None else 0
            self.pt_new = max(self.pt_new, fresh)
            seen = have
            # classes: structure + K/V entry state + the class's routes
            pos = t + self.rec.first
            extra = tuple(sorted(self.routes_for(pos))) if self.routes_for else ()
            key = (tuple((_sig(rec[b]), tuple(rec[b].metas.get(x) for x in rec[b].inputs())) for b in sorted(rec)), extra,
                   self.plan_for(pos)[0])
            if key not in keyidx:
                if self.slim:          # a new structure: the classes before it take no more members (else reloaded)
                    for k0, c0 in enumerate(self.classes):
                        self._close_class(k0, c0)
                keyidx[key] = len(self.classes)
                self.classes.append({"ref": t, "members": [], "routes": sorted(set(self.base_routes) | set(extra)),
                                     "diffs": {}, "plan": self.plan_for(pos)[1]})
            c = self.classes[keyidx[key]]
            c["members"].append(t)
            self.class_of[t] = keyidx[key]
            ref = self.records[c["ref"]]
            if c.get("closed"):
                self._reload_ref(keyidx[key], c)
            c["diffs"][t] = {}
            for b in ref:
                sc, kk, z = diff_block(ref[b], rec[b], self.fixed.get(b, ()))
                if z:
                    raise RuntimeError(f"token {t} block {b}: an empty-cache push in a streamed run (the caches start "
                                       f"from the prefix)")
                c["diffs"][t][b] = (sc, kk)
            if c.get("closed"):
                for r in ref.values():
                    r.nodes = None
            if self.slim and t != c["ref"] and t != 0:
                for r in rec.values():
                    r.nodes, r.objs, r.metas, r.final, r._ins = None, None, None, None, None
            self.log(f"[planned] recorded token {t} (position {pos}) in {time.time() - tt:.1f} s, class {keyidx[key]}, "
                     f"{fresh} new plaintexts")
        self.record_s = time.time() - t0
        n = self.n
        # K/V units: block b's cache keys (suffixes) over every recorded token, one unit each
        suffixes = set()
        for rec in self.records.values():
            for b in range(n):
                suffixes |= {self._ukey(b, k) for k in rec[b].kv_post if k not in self.fixed[b]}
                suffixes |= {self._ukey(b, k) for k in rec[b].kv_pre.values() if k not in self.fixed[b]}
        self.kv_keys = sorted(suffixes, key=lambda k: (k.split(".")[0], int(k.split(".")[1]) if k.split(".")[-1].isdigit() else 0))
        self.U = len(self.kv_keys)
        self.unit = {k: i for i, k in enumerate(self.kv_keys)}
        self.log(f"[planned] {len(rows)} tokens in {len(self.classes)} program classes: "
                 + " ".join(f"{[x + self.rec.first for x in c['members']]}" for c in self.classes))
        tc = time.time()
        for k, c in enumerate(self.classes):
            self._compile_class(k, c)
        self._compile_refreshes()
        self.compile_s = time.time() - tc
        if self.plan_windows:
            used = {}
            for c in self.classes:
                used.setdefault(c["plan"], []).append(c["ref"] + self.rec.first)
            rot = "none shipped" if self.window_rot is None else f"{len(self.window_rot)} steps"
            self.log("[planned] plan windows: " + "; ".join(
                f"< {b}: {os.path.basename(d.rstrip('/'))} ({len(used.get(d, []))} classes)" for b, d in self.plan_windows)
                + f"; one runtime, rotation keys of every class's programs (plan_rot_steps.json union: {rot})")
        self.prepare_s = time.time() - t0
        return self

    @staticmethod
    def _canon_pts(rec, prev, by_hash):
        """Equal plaintext values as one object (the twin re-creates masks per token, and its weights' slot vectors
        when the cache crosses a group boundary): a value equal to the one the previous token read under the same
        name becomes that object, any other is looked up by a hash of its bytes. One copy per distinct value, staged
        once."""
        import hashlib
        for b, r in rec.items():
            old = prev[b].pts if prev is not None and b in prev else {}
            for nm, v in r.pts.items():
                u = old.get(nm)
                if u is v or (u is not None and np.shape(u) == np.shape(v) and np.array_equal(u, v)):
                    r.pts[nm] = u
                    continue
                a = np.ascontiguousarray(v)
                key = (a.shape, a.dtype.str, hashlib.blake2b(a.tobytes(), digest_size=16).digest())
                r.pts[nm] = by_hash.setdefault(key, v)

    def _record_tapped(self, t, rows):
        """Record token t with the tap block's intermediate values snapshot (twin values on)."""
        fhe = self.rec.model.inf.fhe
        record, tb = fhe.record, self.tap[1]
        prefix = f"blk{tb}" if tb < self.n else "tail"

        # every op output is recorded under its final name (scoped names bypass new_var)
        def snap(op, ins, out, in_levels, out_ct=None, *a, **k):
            path = fhe.path()
            if ((path == prefix or path.startswith(prefix + ".")) and getattr(out_ct, "vec", None) is not None
                    and out_ct.vec.shape[0] > 1):
                self.snaps[out] = np.array(out_ct.vec)
            return record(op, ins, out, in_levels, out_ct, *a, **k)
        fhe.record = snap
        try:
            return self.rec.token(t, rows[t], self.argmax_stage)
        finally:
            fhe.record = record

    def _pick_taps(self, nodes, have):
        by_step = {}
        for nd in nodes:
            o = nd.get("output")
            if o in self.snaps and o not in have and not nd["op_type"].endswith("hint"):
                by_step.setdefault(nd["step"], []).append(o)
        out = []
        for st, names in by_step.items():
            if self.tap_steps and st not in self.tap_steps:
                continue
            first = int(switch("PC_TAP_FIRST", "0") or 0)    # diagnostic: the step's first n outputs instead
            if first:
                out += names[:first]
                continue
            k = len(names) if self.tap_steps else min(self.tap_per_step, len(names))
            out += [names[i] for i in sorted({int(round(x)) for x in np.linspace(0, len(names) - 1, k)})]
        return out

    def _close_class(self, k, c):
        """`slim`: class k's reference stream to disk (its graph dir, which the compile reads anyway) and out of memory,
        keeping what the compile takes from it: inputs, K/V entries, their metadata, the scalar / rotation steps. A
        512-position run opens a class every few positions, and each reference stream holds GBs (token 0 stays whole:
        setup reads its K/V entry states)."""
        if c.get("closed") or c["ref"] == 0:
            return
        c["graphs"] = self._write_graphs(k, c)
        c["ref_info"] = {}
        for b, r in self.records[c["ref"]].items():
            ins = r.inputs()
            fk = self.fixed.get(b, set())
            pre = {i: r.kv_pre[id(r.objs[x])] for i, x in enumerate(ins) if x in r.objs and id(r.objs[x]) in r.kv_pre}
            kv_in = [(i, self._ukey(b, key)) for i, key in pre.items() if key not in fk]
            fixed_in = {key: i for i, key in pre.items() if key in fk}
            steps = {nd["output"]: (("r", int(nd["inputs"][1][4:-1])) if nd["op_type"] == "rotate"
                                    else ("s", nd["args"]["scalar"]))
                     for nd in r.nodes if nd["op_type"] == "rotate" or nd.get("args", {}).get("scalar") is not None}
            mi = [i for i, _ in kv_in] + list(fixed_in.values()) + ([0] if b == 0 else [])
            c["ref_info"][b] = (kv_in, {ins[i]: r.metas[ins[i]] for i in mi}, steps, fixed_in)
            r.nodes, r.objs, r.metas = None, None, None
        c["closed"] = True

    def _reload_ref(self, k, c):
        """A closed class's reference stream back from its graph dir (a later token of the same structure)."""
        for b, r in self.records[c["ref"]].items():
            with open(os.path.join(c["graphs"], f"block_{self.labels[b].split('_')[1]}", "graph.json")) as f:
                r.nodes = json.load(f)["nodes"]

    def _compile_refreshes(self):
        """`refresh_ops` compiled one by one under the plan's config and default correction factor (no placements)."""
        from perseus import _pc
        for i, (key, nodes) in enumerate(sorted(self.refresh_ops.items())):
            wd = os.path.join(self.work_dir, f"refresh{i}")
            os.makedirs(os.path.join(wd, "block_0"), exist_ok=True)
            with open(os.path.join(wd, "block_0", "graph.json"), "w") as f:
                json.dump({"version": 2, "nodes": nodes}, f)
            with open(os.path.join(self.plan_dir, "block_0_placement.json")) as f:
                plan = {k: v if k in ("version", "rules", "config") else type(v)() for k, v in json.load(f).items()}
            with open(os.path.join(wd, "block_0_placement.json"), "w") as f:
                json.dump(plan, f)
            shutil.copy(os.path.join(self.plan_dir, "PLAN_CMD.txt"), wd)
            (x,), y = nodes[0]["inputs"], nodes[-1]["output"]
            settings.check()
            p = _pc.Program.compile(wd, wd, config=self.cfg, blocks=["block_0"], live_out={"block_0": [y]},
                                    input_metas={"block_0": {x: key}}, routes_built=list(self.base_routes),
                                    dense_fallback=self.dense_fallback, schedule=self.schedule)["block_0"]
            p.relabel(f"refresh{i}")
            self.refreshes[key] = p

    def _write_graphs(self, k, c):
        """Class k's reference token as a graph dir (block_<label>/graph.json); returns the dir."""
        wd = os.path.join(self.work_dir, f"c{k}")
        for b, r in self.records[c["ref"]].items():
            d = os.path.join(wd, f"block_{self.labels[b].split('_')[1]}")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "graph.json"), "w") as f:
                json.dump({"version": 2, "nodes": r.nodes}, f)
        return wd

    def _compile_class(self, k, c):
        from perseus import _pc
        ref = self.records[c["ref"]]
        closed = c.get("closed", False)
        wd = c["graphs"] if closed else self._write_graphs(k, c)
        live, metas, io, fixed_in, stage_in = {}, {}, {}, {}, {}
        for b, r in ref.items():
            lab = self.labels[b]
            ins = r.inputs()
            fk = self.fixed.get(b, set())
            if closed:
                kv_in, fixed_in[b] = c["ref_info"][b][0], c["ref_info"][b][3]
            else:
                pre = {i: r.kv_pre[id(r.objs[x])] for i, x in enumerate(ins) if x in r.objs and id(r.objs[x]) in r.kv_pre}
                kv_in = [(i, self._ukey(b, key)) for i, key in pre.items() if key not in fk]
                fixed_in[b] = {key: i for i, key in pre.items() if key in fk}
            live[lab] = list(r.out_names) + [nm for key, nm in r.kv_post.items() if key not in fk]
            if self.tap and c["ref"] == self.tap[0] and b == self.tap[1]:
                self.taps = self._pick_taps(r.nodes, set(live[lab]))
                live[lab] += self.taps
            metas[lab] = c["ref_info"][b][1] if closed else \
                {ins[i]: r.metas[ins[i]] for i in [i for i, _ in kv_in] + list(fixed_in[b].values()) + ([0] if b == 0 else [])}
            io[b] = kv_in
            stage_in[b] = ins[0]
        # a variant enters at its own landing (block_0_feedback: the feedback's refresh), not block 0's encoding
        for lab, b in self.variants.items():
            live[lab] = live[self.labels[b]]
            metas[lab] = {k: v for k, v in metas[self.labels[b]].items() if k != stage_in[b]}
        def build():
            settings.check()
            return _pc.Program.compile(wd, str(c["plan"]), config=self.cfg,
                                       blocks=[self.labels[b] for b in ref] + list(self.variants),
                                       live_out=live, input_metas=metas, routes_built=list(c["routes"]),
                                       dense_fallback=self.dense_fallback, schedule=self.schedule)
        progs = chain_stages(build, metas, [(self.labels[b - 1], self.labels[b], ref[b - 1].out_names)
                                            for b in (self.n + 1, self.n + 2) if b in ref])
        c["progs"] = {}
        c["kv_in"], c["kv_out"], c["out"], c["fixed"] = {}, {}, {}, fixed_in
        for key_, b, lab in [(b, b, self.labels[b]) for b in ref] + [(lab, b, lab) for lab, b in self.variants.items()]:
            r = ref[b]
            p = progs[lab]
            p.relabel(f"c{k}.{lab}")
            c["progs"][key_] = p
            c["kv_in"][key_] = [(i, self._uid(b, key)) for i, key in io[b]]
            c["kv_out"][key_] = [(p.output_index(nm), self._uid(b, key))
                                 for key, nm in r.kv_post.items() if key not in self.fixed.get(b, set())]
            c["out"][key_] = [p.output_index(o) for o in r.out_names]
        # dynamic steps: everything another member token changes (diffs taken when the tokens were recorded)
        dyn = {b: set() for b in ref}
        for t in c["members"]:
            for b in ref:
                s, kk = c["diffs"][t][b]
                dyn[b] |= set(s) | set(kk)
                self.dyn_rot = sorted(set(self.dyn_rot) | set(kk.values()))
        for lab, b in self.variants.items():
            dyn[lab] = dyn[b]
        c["dyn"] = dyn
        c["ref_dyn"] = {}
        for b, r in ref.items():
            if closed:
                steps = c["ref_info"][b][2]
                c["ref_dyn"][b] = {nm: (steps[nm][0], float(steps[nm][1]) if steps[nm][0] == "s" else steps[nm][1])
                                   for nm in dyn[b]}
            else:
                byname = {nd["output"]: nd for nd in r.nodes}
                c["ref_dyn"][b] = {nm: (("r", int(byname[nm]["inputs"][1][4:-1])) if byname[nm]["op_type"] == "rotate"
                                        else ("s", float(byname[nm]["args"]["scalar"]))) for nm in dyn[b]}
            self.dyn_rot = sorted(set(self.dyn_rot) | {v for kind, v in c["ref_dyn"][b].values() if kind == "r"})
        for lab, b in self.variants.items():
            c["ref_dyn"][lab] = c["ref_dyn"][b]
        ops = sum(p.n_ops for p in c["progs"].values())
        sums = sum(len(p.coeff_sums) for p in c["progs"].values())
        bts = sum(p.n_bootstraps for p in c["progs"].values())
        self.log(f"[planned] class {k} (positions {[t + self.rec.first for t in c['members']]}, routes {c['routes']}"
                 + (f", plan {os.path.basename(str(c['plan']).rstrip('/'))}" if self.plan_windows else "") + "): "
                 f"{len(c['progs'])} programs, {ops} ops, {sums} streamed sums, {bts} refreshes, "
                 f"{sum(len(v) for v in dyn.values())} dynamic steps")

    @staticmethod
    def _pt_names(rec, b):
        """(graph pt name, level) of block b's non-streamed plaintext reads."""
        out = []
        for nd in rec[b].nodes:
            a = nd.get("args", {}).get("pt")
            if a and a.get("kind") != "stream":
                out.append((nd["inputs"][1], a["level"]))
        return out
