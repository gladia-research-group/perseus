"""Planned mode with streamed weights and pinned K/V (Llama decode): the session, its setup and the tokens."""
from __future__ import annotations

import collections
import functools
import os
import time

import numpy as np

from perseus.settings import switch

from .. import kv_homes
from ..pt_classes import stage_levels, store_spare
from .diff import diff_block
from .programs import _block_order
from .streamed_programs import StreamedPrograms

# ── planned mode with streamed weights and pinned K/V (Llama decode) ───────────────────────────────────────────────
#
# What differs from PlannedRun (GPT-2):
#  * weights: a block's linears are streamed, not resident. The CPU twin records each weight sum as the loop of
#    `mult` + `add_inplace` with plaintexts named by their streamed row (`<linear>#<row>`); the compiler fuses each
#    loop into one `CoeffSum`, and the session expands the float32 coefficient rows on the device inside the sum.
#    The rows live in pinned host memory (`Session.stream_weights`) and one block's linears are uploaded into a
#    device frame on the Copy lane while the block before runs (`Session.stream_order`).
#  * K/V: ~65 states per block x 32 blocks do not fit as registers: they live in pinned host units
#    (`Session(kv=...)`), joined into device pages for their block and copied back after it, the next block's
#    reloaded while one runs. They start from the BOS prefix (encrypted at setup).
#  * program classes: the per-position stream changes structure as the cache grows (SM_PERIODIC=2: a new score
#    period Gp, a new K bucket). Every token of the run is recorded at setup, the tokens grouped by structure (and
#    K/V entry state), and each class compiled from its first token's stream (the plan binds by names, the sparse
#    refresh routes follow the values' period: `routes_built`) and bound under its own labels; the other members'
#    position-dependent arguments are dynamic steps.
#  * plaintexts (masks): recorded per token; equal values (by object, the twin's mask caches) share one store slot
#    (`Program.retarget_pts`, eager replay); a value seen for the first time is encoded, one not read by this token
#    is evicted.


class StreamedPlannedRun(StreamedPrograms):
    """PLANNED with streamed weights and pinned K/V (see above). `recorder`: a Recorder on the model's CPU twin whose
    weight sums record streamed rows (LlamaModel.stream_twin); `labels[i]`: the plan block of stage i (the tail is
    the plan's last block); `streams`: {linear: rows}; `stream_rows(name)`: its float32 coefficient rows;
    `routes_for(pos)`: the extra sparse routes position `pos` holds (SM_PERIODIC=2), or None; `prefix(b)`: {cache
    key suffix: slot vector} of block b's caches before the first token (the BOS prefix; None: the caches start
    empty, token 0 pushes into them). `argmax`: the stages include CutMax after the tail (`argmax(t)` runs it);
    `pt_slots`: the plaintext slots (default: the distinct values a token reads, + 64); `slim`: keep only the
    plaintext values of the non-reference tokens' records once their diffs are taken (512-position runs).
    `plan_windows` [(bound, plan dir)] (`parse_plan_windows`): a plan per position window, the one whose bound first
    exceeds a class's positions compiling it (classes never straddle a bound); `plan_dir` then only names the
    run's runtime, which every window's plan shares (`check_plan_windows`)."""

    def setup(self, rows):
        """`prepare` + the Session: routes, keys, slab, weight frames, pinned K/V; every class bound; the weights
        uploaded to pinned memory; the K/V units filled with the encrypted BOS prefix."""
        from perseus import _pc
        t0 = time.time()
        if not hasattr(self, "classes"):
            self.prepare(rows)
        n = self.n
        progs = [c["progs"][b] for c in self.classes for b in sorted(c["progs"], key=_block_order)]
        regs = self._registers()
        progs += [self.refreshes[k] for k in sorted(self.refreshes)]
        limbs = functools.lru_cache(None)(lambda level: _pc.chain_limbs(self.cfg["chain.preset"], level))
        kv_rows = self._kv_rows(limbs)
        # the device page of each K/V unit: the running stage's and the next one's, loading (PC_KV_DEVICE=1: a page of
        # its own, the whole cache on the device)
        units = range(n * self.U)
        page_of = list(units) if switch("PC_KV_DEVICE") == "1" else [u % (2 * self.U) for u in units]
        pages = max(page_of, default=-1) + 1
        n_slots, pt_levels = self._plaintext_slots(limbs)
        pt_level = min(lev for c in self.classes for p in c["progs"].values() for _nm, lev, _d, f in p.pt_refs if f != "stream")
        # weight frames: the Config's host.n_in_flight (default 2), raised until the last block and the next token's
        # first one sit in different frames
        streaming = sum(1 for p in self.classes[0]["progs"].values() if p.coeff_sums)
        frames = self.frames or self._frames(streaming, int(self.cfg["host.n_in_flight"] or 2))
        # PC_KV_HOMES: per K/V unit, the device that keeps it between tokens (kv_homes.state_home; [] = all on this one)
        homes = kv_homes.devices()
        kv_home = [kv_homes.state_home(k, homes) for k in self.kv_keys] * n if homes else []
        if kv_home:
            held = collections.Counter(h for h in kv_home if h)
            self.log("[planned] K/V units kept on helpers (PC_KV_HOMES): "
                     + ", ".join(f"device {d} {held[d]}" for d in sorted(held)))
        self.session_args = dict(size=self.size, pool=self.pool, pt_slots=n_slots + self.extra_pt_slots, programs=progs,
                                 regs=regs, pt_rows=limbs(pt_level), pt_levels=pt_levels, dyn_rot=self.dyn_rot, stc_cache=self.stc_cache,
                                 streams=self.streams, stream_frames=frames, kv=(kv_rows, page_of),
                                 check_meta=self.check_meta, kv_home=kv_home)
        self.sess = _pc.Session(self.cfg, self.keys, **self.session_args)
        self.store = self.sess.pt_store
        for c in self.classes:
            for b, p in c["progs"].items():
                p.bind(self.sess, self.store)
                if c["dyn"][b]:
                    p.mark_dynamic(sorted(c["dyn"][b]))
                c.setdefault("pt_idx", {})[b] = [(i, nm, lv_) for i, (nm, lv_, _d, f) in enumerate(p.pt_refs) if f != "stream"]
        for p in self.refreshes.values():
            p.bind(self.sess, self.store)
        c0 = self.classes[0]
        self.sess.stream_order([c0["progs"][b] for b in sorted(c0["progs"], key=_block_order) if c0["progs"][b].coeff_sums])
        self.sess.complete_setup()
        self.fhe = self.sess.fhe
        tw = time.time()
        for name in self.streams:
            self.sess.stream_weights(name, self.stream_rows(name))
        self.weights_s = time.time() - tw
        kp = self._fill_kv()
        self._resident = {}          # (id(values), level) -> (values, store name)
        self._pt_serial, self._ahead, self._begun = 0, None, None
        if self.pt_cache:
            tp, n_pre = time.time(), 0
            for t in sorted(self.records):
                n_pre += self._patch(t, self.classes[self.class_of[t]], self.records[t])
            self.fhe.device_sync()
            self.log(f"[planned] position cache: {n_pre} plaintexts of {len(self.records)} positions staged in "
                     f"{time.time() - tp:.1f} s")
        self.setup_s = time.time() - t0 + getattr(self, "prepare_s", 0.0)
        st = self.sess.stream_stats()
        self.log(f"[planned] {len(progs)} programs in {len(self.classes)} classes, {regs} registers, K/V {n} x {self.U} "
                 f"units of {min(kv_rows)}-{max(kv_rows)} rows, {sum(kv_rows)} in all ({pages} device pages, {kp} prefix states), {frames} weight frames of "
                 f"{st.get('frame_rows')} rows, {st['pinned_bytes'] / 2**30:.1f} GB pinned weights (upload "
                 f"{self.weights_s:.1f} s); record {self.record_s:.1f} s, compile {self.compile_s:.1f} s, session "
                 f"{self.sess.setup_seconds()[0]:.1f} s (keygen {self.sess.setup_seconds()[1]:.1f}), total {self.setup_s:.1f} s")
        self.log("[planned] " + self.sess.mem_report.replace("\n", " | "))
        return self

    def _registers(self):
        """The register map (`reg_out`: a stage's outputs); returns how many registers it takes."""
        n = self.n
        # registers: block b's output -> b; the tail's outputs after
        n_tail = max(len(c["out"].get(n, ())) for c in self.classes)
        self.reg_out = {b: [b] for b in range(n)}
        self.reg_out[n] = [n + j for j in range(n_tail)]
        regs = n + n_tail
        if self.argmax_stage:
            n_z = max(len(c["out"][n + 1]) for c in self.classes)
            self.reg_out[n + 1] = [regs + j for j in range(n_z)]
            regs += n_z
        if any(n + 2 in c["out"] for c in self.classes):   # the feedback stage (generation)
            n_f = max(len(c["out"][n + 2]) for c in self.classes)
            self.reg_out[n + 2] = [regs + j for j in range(n_f)]
            regs += n_f
        for lab, b in self.variants.items():
            self.reg_out[lab] = self.reg_out[b]
        self.tap_regs = [regs + j for j in range(len(self.taps))]
        regs += len(self.taps)
        if self.refreshes:
            self.reg_refresh = regs
            regs += 1
        return regs

    def _kv_rows(self, limbs):
        """The rows (limbs) of every K/V unit, block by block."""
        n = self.n
        # K/V rows: per state, the lowest level any program writes or reads it at
        kv_rows = [1] * (n * self.U)
        for c in self.classes:
            for b in range(n):
                p = c["progs"][b]
                for lv, u in [(p.outputs[j][1], u) for j, u in c["kv_out"][b]] + [(p.inputs[i][1], u) for i, u in c["kv_in"][b]]:
                    kv_rows[u] = max(kv_rows[u], limbs(lv))
        held = collections.Counter(kv_rows)
        self.log("[planned] K/V units (limbs x units) " + ", ".join(f"{r} x {held[r]}" for r in sorted(held)))
        return kv_rows

    def _plaintext_slots(self, limbs):
        """(plaintext slots, the levels they are sized for) of the store."""
        # plaintext slots: the most (value, level) pairs one token's class programs read (`_patch`'s keys). `_patch`
        # evicts the values a token no longer reads before it stages the new ones, so the store never holds more than
        # one token reads; a staged upload waits on the compute lane's hand-off either way, so reusing an evicted slot
        # costs nothing (2 x the values: ~17 GB at 511 Llama positions)
        peak, at = 0, 0
        for t in sorted(self.records):
            r, progs_t = self.records[t], self.classes[self.class_of[t]]["progs"]
            k = len({(id(r[b].pts[nm]), lv_) for b in r for nm, lv_, _d, f in progs_t[b].pt_refs if f != "stream"})
            if k > peak:
                peak, at = k, t
        if self.pt_cache:
            # pt_cache: every value any recorded position reads holds its own slot, staged at setup, so no token
            # encodes a plaintext (record 5's position cache, for the streamed decode). Off when that would more than
            # double the store (a full-context chain records every position: its union is ~12x one token's)
            union = len({(id(self.records[t][b].pts[nm]), lv_) for t in self.records
                         for b in self.records[t] for nm, lv_, _d, f in self.classes[self.class_of[t]]["progs"][b].pt_refs
                         if f != "stream"})
            if union > 2 * peak:
                self.log(f"[planned] position cache off: {union} plaintexts over {len(self.records)} positions, "
                         f"more than twice one token's {peak}")
                self.pt_cache = False
            else:
                peak = union
        n_slots = self.pt_slots if self.pt_slots is not None else peak + 64
        if self.pt_cache:
            n_slots = max(n_slots, peak + 64)
        # slots of the limbs each level needs (the rest, spare ones, hold any)
        pt_levels = []
        if self.pt_slots is None:
            sets = [{(id(self.records[t][b].pts[nm]), lv_) for b in self.records[t]
                     for nm, lv_, _d, f in self.classes[self.class_of[t]]["progs"][b].pt_refs if f != "stream"}
                    for t in sorted(self.records)]
            if self._stages_ahead():    # a token's values and the next one's side by side
                sets = [a | b for a, b in zip(sets, sets[1:] + sets[-1:])]
            if self.pt_cache:
                sets = [set().union(*sets)]
            pt_levels = stage_levels(sets, limbs(0))
            n_slots = len(pt_levels) + store_spare(sets, limbs(0), pt_levels) + 64
        held = collections.Counter(limbs(lv) for lv in pt_levels)
        self.log(f"[planned] plaintext slots {n_slots + self.extra_pt_slots}"
                 + (" (limbs x slots " + ", ".join(f"{r} x {held[r]}" for r in sorted(held)) + ")" if held else "")
                 + f": the most one token reads {peak} (position "
                 f"{at + self.rec.first}; recorded {self.n_pts})")
        return n_slots, pt_levels

    def _fill_kv(self):
        """The K/V units token 0 reads filled; returns their count."""
        n = self.n
        # the K/V states token 0 reads: the BOS prefix (each state encrypted at the twin's entry metadata of the first
        # token) or a hand-off's device states
        rec0, kp = self.records[0], 0
        ti = time.time()
        for b in range(n):
            r = rec0[b]
            given = self.kv_init(self, b) if self.kv_init is not None else None
            vecs = self.prefix(b) if given is None and self.prefix is not None else None
            for x in r.inputs():
                o = r.objs.get(x)
                if o is None or id(o) not in r.kv_pre or r.kv_pre[id(o)] in self.fixed.get(b, ()):
                    continue
                key = self._ukey(b, r.kv_pre[id(o)])
                if given is None and vecs is None:
                    raise RuntimeError(f"block {b}: token 0 reads the cache state {key}, and the caches start empty")
                lvl, deg = r.metas[x]
                if given is None:
                    ct = self.fhe.encrypt(np.asarray(vecs[key]), lvl, deg)
                else:
                    ct = given[key]
                    if (int(ct.level), int(ct.deg)) != (lvl, deg):
                        raise RuntimeError(f"block {b} {key}: the handed state is at ({ct.level}, {ct.deg}), the twin read it at ({lvl}, {deg})")
                self.sess.kv_put(self._uid(b, key), ct)
                kp += 1
            del given
        self.fhe.device_sync()
        self.kv_init_s = time.time() - ti
        return kp

    @staticmethod
    def _frames(n_blocks, at_least=2):
        """Weight frames: >= at_least (>= 2), and the last block and the first one (the next token's) in different
        frames."""
        f = max(2, at_least)
        while n_blocks > 1 and (n_blocks - 1) % f == 0:
            f += 1
        return f

    def refresh(self, ct):
        """`ct` refreshed on the device by the program of its metadata (record_refresh)."""
        key = (int(ct.level), int(ct.deg))
        if key not in self.refreshes:
            raise KeyError(f"no refresh program for a ciphertext at {key}: recorded {sorted(self.refreshes)}")
        self.refreshes[key].run([ct], [(0, self.reg_refresh)])
        return self.ct(self.reg_refresh)

    # ── per token ──
    def _patch_stage(self, t, c, b, r, need, items):
        """`_patch` of stage b (`r`: its record): its dynamic arguments and the store names its plaintexts are read by.
        `need` collects the values the token reads, `items` those that are not in the store yet."""
        # the token's stream was checked against the class's reference when the classes were made (prepare)
        s0, k0 = (dict(x) for x in c["diffs"][t][b]) if t in c["diffs"] else diff_block(self.records[c["ref"]][b], r)[:2]
        for pk in [b] + [lab for lab, vb in self.variants.items() if vb == b and lab in c["progs"]]:
            p, s, k = c["progs"][pk], dict(s0), dict(k0)
            for nm, (kind, v0) in c["ref_dyn"][pk].items():
                if kind == "s":
                    p.set_scalar(nm, s.pop(nm, v0))
                else:
                    p.set_rotation(nm, k.pop(nm, v0))
            if s or k:
                raise RuntimeError(f"token {t} block {b}: steps the class's tokens kept constant change: "
                                   f"{sorted(s) + sorted(k)}")
            pairs = []
            for i, nm, lv in c["pt_idx"][pk]:
                v = r.pts[nm]
                key = (id(v), lv)
                if key not in need:
                    have = self._resident.get(key)
                    if have is None:
                        self._pt_serial += 1
                        have = (v, f"v{self._pt_serial}")
                        items.append((have[1], lv, v))
                    need[key] = have
                pairs.append((i, need[key][1]))
            p.retarget_pts(pairs)

    def _patch(self, t, c, recs, ahead=False):
        """Token t's dynamic arguments and plaintexts on class c's programs (eager: slots by value). `ahead`: while the
        device still runs the token before, whose plaintexts must stay: None when t stages or evicts one."""
        need, items = {}, []
        for b, r in recs.items():
            self._patch_stage(t, c, b, r, need, items)
        gone = [] if self.pt_cache else self._unread(need)
        if ahead and (gone or items):
            return None
        if gone:
            self.store.evict(gone)
        if items:
            self.store.stage(items)
        self._resident = {**self._resident, **need} if self.pt_cache else need
        return len(items)

    def _unread(self, need):
        """The store's (name, level) of the resident values not in `need`."""
        return [(name, key[1]) for key, (_v, name) in self._resident.items() if key not in need]

    @staticmethod
    def _stages_ahead():
        """PC_PATCH_AHEAD=2: stage by stage, the next token's plaintexts and arguments behind this token's issue
        (`_begin_next`). One device: a helper mirrors the store as it was when a program was issued."""
        return os.environ.get("PC_PATCH_AHEAD", "0") == "2" and not os.environ.get("PC_REMOTE_DEVICE")

    def _begin_next(self, t, b):
        """PC_PATCH_AHEAD=2, stage b of token t - 1 just issued: that stage patched for token t while the device works, its
        new plaintexts encoded into free slots. Token t - 1 does not run the stage again, and nothing it reads is evicted
        or written before `_finish_patch`, so every slot the device may still read keeps its words."""
        if not self._stages_ahead() or self.pt_cache or self.tap or self.debug or t not in self.records or t not in self.class_of:
            return
        if self._begun is None or self._begun[0] != t:
            self._begun = (t, {}, set(), [0])
        _t, need, done, staged = self._begun
        r = self.records[t].get(b)
        if r is None or b in done:
            return
        items, ahead = [], dict(need)
        self._patch_stage(t, self.classes[self.class_of[t]], b, r, ahead, items)
        if len(self._resident) + len(items) > self.session_args["pt_slots"]:
            return      # no free slots before token t - 1's are evicted: `_finish_patch` does the stage
        need.update(ahead)
        if items:
            self.store.stage(items)
            self._resident.update({key: need[key] for key in need if key not in self._resident})
        done.add(b)
        staged[0] += len(items)

    def _finish_patch(self, t, c, recs):
        """Token t's patch where `_begin_next` left it: the stages it has not done, then the values t does not read out."""
        _t, need, done, staged = self._begun
        self._begun, items = None, []
        for b, r in recs.items():
            if b not in done:
                self._patch_stage(t, c, b, r, need, items)
        gone = self._unread(need)
        if gone:
            self.store.evict(gone)
        if items:
            self.store.stage(items)
        self._resident = need
        return staged[0] + len(items)

    def _patch_ahead(self, t):
        """PC_PATCH_AHEAD=1: token t's arguments set while the device works through the token before it, instead of
        between the two with the device idle. Not with an argmax stage or a tap, which still run on that token."""
        if (os.environ.get("PC_PATCH_AHEAD", "0") != "1" or self.argmax_stage or self.tap or self.debug
                or t not in self.records or t not in self.class_of):
            return
        if self._patch(t, self.classes[self.class_of[t]], self.records[t], ahead=True) is not None:
            self._ahead = t

    def input_ct(self, t, rows, p):
        """Block 0's input of token t: its row packed on the token lanes at the program's input (level, deg)."""
        vec = np.asarray(self.input_vec(rows[t]), dtype=np.float64)
        _nm, lv, dg = p.inputs[0][:3]
        if dg == 1:
            return self.fhe.pack_tokens(np.asarray([vec]), lv)
        d = self.rec.model.rt.dims
        v = np.zeros(d.N)
        v[np.arange(min(len(vec), d.hid)) * d.t] = vec[:d.hid]
        return self.fhe.encrypt(v, lv, dg)

    def give_kv(self, b, cts):
        """Block b's fixed states (model.fixed_cache_keys), {cache key: Ct}: passed in at every token."""
        missing = sorted(self.fixed.get(b, set()) - set(cts))
        if missing:
            raise KeyError(f"block {b}: fixed states not given: {missing[:4]}")
        self.kv_first[b] = dict(cts)

    def feedback(self, t):
        """Issue the feedback stage (n+2) on token t's CutMax output; returns the register position t+1 enters from."""
        n = self.n
        c = self.classes[self.class_of[t]]
        p = c["progs"][n + 2]
        p.run(self._from_stage(n + 1, p), [(j, reg) for j, reg in zip(c["out"][n + 2], self.reg_out[n + 2])])
        self._begin_next(t + 1, n + 2)
        return self.reg_out[n + 2][0]

    def token(self, t, rows, argmax=None, entry=None, variant=None):
        """Issue token t's forward; returns (the tail's output registers, host times). Asynchronous. `argmax`: as
        constructed (every record stages CutMax from setup). `entry`: block 0's input register (a fed-back token),
        run on block 0's program `variant`."""
        tt = time.time()
        if t not in self.records:
            self.records[t] = self.rec.token(t, rows[t], self.argmax_stage)
        recs = self.records[t]
        c = self.classes[self.class_of[t]]
        t_rec = time.time() - tt
        if self._begun is not None and self._begun[0] == t:
            n_staged = self._finish_patch(t, c, recs)
        else:
            self._begun = None
            n_staged = 0 if self._ahead == t else self._patch(t, c, recs)
        self._ahead = None
        t_patch = time.time() - tt - t_rec
        info = []
        n, U = self.n, self.U
        units = lambda b: [b * U + j for j in range(U)] if 0 <= b < n else []
        for b in range(n + 1 if self.tail else n):
            pk = variant if (b == 0 and variant) else b
            p = c["progs"][pk]
            ins = [None] * len(p.inputs)
            if b == 0:
                te = time.time()
                ins[0] = self.input_ct(t, rows, p) if entry is None else entry
                t_enc = time.time() - te           # client work (the input's encryption): reported apart
            else:
                ins[0] = self.reg_out[b - 1][0]
            for key, i in c["fixed"].get(b, {}).items():
                ins[i] = self.kv_first[b][key]
            outs = [(j, reg) for j, reg in zip(c["out"][pk], self.reg_out[b])]
            if self.tap and (t, b) == tuple(self.tap):
                outs += [(p.output_index(nm), reg) for nm, reg in zip(self.taps, self.tap_regs)]
            if b < n:
                nxt = units(b + 1) if b + 1 < n else units(0)
                info.append(p.run(ins, outs, kv_in=c["kv_in"][pk], kv_out=c["kv_out"][pk], kv_next=nxt,
                                  kv_done=units(b - 1 if b > 0 else n - 1)))
            else:
                info.append(p.run(ins, outs))
            if self.check_meta and info[-1].get("meta_mismatches"):
                self.log(f"[planned:meta] tok{t} block {b}: {info[-1]['meta_mismatches']} mismatches, first "
                         f"{info[-1]['first_mismatches'][:3]}")
            if self.debug:
                self._check(t, b, recs[b])
            self._begin_next(t + 1, b)
        t_issue = time.time() - tt - t_rec - t_patch
        rec = {"record_s": round(t_rec, 3), "patch_s": round(t_patch, 3), "issue_s": round(t_issue, 3),
               "enc_s": round(t_enc, 3), "staged": n_staged, "class": self.class_of[t],
               "served": "".join(i["served"][0] for i in info)}
        self._last = t
        self._patch_ahead(t + 1)
        return self.reg_out[n], rec

    def _from_stage(self, b, p):
        """Program p's inputs: every output of stage b, in order (a vocabulary past 2 N slots takes several)."""
        regs = self.reg_out[b]
        if len(p.inputs) != len(regs):
            raise RuntimeError(f"stage {b} leaves {len(regs)} ciphertexts, the next one reads {len(p.inputs)}")
        return list(regs)

    def argmax(self, t):
        """Issue the CutMax stage on token t's tail output (after `token(t)`); returns its output registers."""
        n = self.n
        p = self.classes[self.class_of[t]]["progs"][n + 1]
        p.run(self._from_stage(n, p), [(j, reg) for j, reg in zip(self.classes[self.class_of[t]]["out"][n + 1], self.reg_out[n + 1])])
        self._begin_next(t + 1, n + 1)
        return self.reg_out[n + 1]

    def _check(self, t, b, r):
        """Debug: the block's output decrypted vs the recorder's float values (synchronous)."""
        outs = r.out if isinstance(r.out, (list, tuple)) else [r.out]
        errs = []
        for reg, o in zip(self.reg_out[b], outs):
            got = np.asarray(self.fhe.decrypt_slots_complex(self.ct(reg)))
            ref = np.asarray(o.vec)
            errs.append(float(np.max(np.abs(got[:ref.shape[0]] - ref)) / max(np.max(np.abs(ref)), 1e-30)))
        self.log(f"[planned:check] tok{t} block {b}: out {max(errs):.3g}")

    def tap_report(self):
        """[(name, max |device - twin| / max |twin|, max |twin|)] of the tapped intermediates (after the tap token)."""
        out = []
        for nm, reg in zip(self.taps, self.tap_regs):
            got = np.asarray(self.fhe.decrypt_slots_complex(self.ct(reg)))
            want = self.snaps[nm]
            if want.shape != got.shape:
                want = np.resize(want, got.shape)
            den = max(float(np.abs(want).max()), 1e-300)
            out.append((nm, float(np.abs(got - want).max()) / den, den))
        return out

    def ct(self, reg):
        from perseus import _pc
        return _pc.Program.reg_ct(self.sess, reg)

    def key_manifest(self) -> str:
        """The key request of the opened session: what `perseus run` checks the security of."""
        from perseus import _pc
        return _pc.Session.key_manifest(self.cfg, self.keys, **self.session_args)

    def close(self):
        self.sess.close()
