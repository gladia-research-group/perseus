"""A decoder (arch.Arch: Llama, Gemma-2) on ``perseus.impl``: streamed weights + configs + per-block K/V caches over one session,
the BOS prefix, the decode step (n_layers blocks -> final RMSNorm -> LM head tiles) and the
teacher-forced decode driver. Modes and mask staging come from ``perseus.impl.driver.ImplModel``.

Weights are not resident: a Llama block is ~4.6k plaintexts (~1 GB of slot vectors), so every
weight product encodes its plaintext at use (the GPU encoder) from the memory-mapped slot cache
(weights.LlamaWeights); only the masks go through the runtime's encode cache.

Block numbering: 0..n_layers-1 the transformer blocks, n_layers the tail (final norm + LM head).
"""
from __future__ import annotations


import numpy as np

from perseus.settings import switch_on
from perseus.impl.attention import ComplexKVCache, KVCache, Rope, attention_step_masks, v_fold, \
    complex_attention_step_masks, rope_step_masks
from perseus.impl.driver import ImplModel
from perseus.impl.linear import apply_linear, prepare_linear_input
from perseus.impl.norm import rms_norm
from perseus.impl.stream import StreamRows, stream_sum_recorder

from . import argmax as AM
from . import prefix as P
from perseus.decoder.block import llama_block
from perseus.decoder.weights import gateup_entry


# LLAMA_LMHEAD_BOTTOM=1: the LM head runs at the bottom of the chain (its logits are only decrypted)
LMHEAD_BOTTOM = switch_on("LLAMA_LMHEAD_BOTTOM", at_import=True)

class LlamaModel(ImplModel):
    def __init__(self, inf, weights, cfgs, *, core=None, n_layers=None, packing="cachemir_complex",
                 lmhead_cap=44, unit=None, profile=False, kv_offload=None, dims=None):
        super().__init__(inf, core=core, unit=unit, profile=profile, dims=dims or weights.dims,
                         kv_offload=kv_offload)
        if packing not in ("cachemir", "cachemir_complex"):
            raise ValueError(f"packing must be cachemir or cachemir_complex, got {packing!r}")
        if not self.rt.ops.gelu_fold:
            raise ValueError("the Llama port folds the SiLU's 1/xmax into the gate: run with GELU_FOLD=1")
        if packing == "cachemir_complex" and not self.rt.ops.complex_payload:
            raise ValueError("cachemir_complex needs a complex payload session (CKKS_COMPLEX=1)")
        self.packing = packing
        self.w, self.cfgs = weights, cfgs
        self.arch = weights.arch
        self.n_layers = int(n_layers if n_layers is not None else cfgs.n_layers)
        self.lmhead_cap = lmhead_cap
        c = weights.store.config
        self.vocab = int(c["vocab_size"])
        self.H, self.H_kv = int(c["num_attention_heads"]), int(c["num_key_value_heads"])
        self.rope = Rope(cfgs.model["rope_inv_freq"])
        Cache = ComplexKVCache if packing == "cachemir_complex" else KVCache
        # a softmax centred on key 0 (ref_keys): its block's K cache holds every key minus key 0, unless an attention
        # soft-cap sits between the scores and the softmax (cap tanh(s / cap) is not shift-invariant): the cache stays
        # raw and the softmax centres after the cap (attention._centre_mapped)
        self.kv = [ComplexKVCache(self.rt.dims.d_head, centre=self._centred(b), shift=self._shift(b), fold=v_fold(self.rt.dims)) if Cache is ComplexKVCache
                   else Cache(self.rt.dims.d_head) for b in range(self.n_layers)]
        # LLAMA_GQA=1: K / V caches hold each KV head once (attention.mha_gqa on self.sub)
        self.G = self.H // self.H_kv if switch_on("LLAMA_GQA") else 1
        self.sub = None
        if self.G > 1:
            if self.rt.dims.H != self.H:
                raise ValueError("LLAMA_GQA runs one head per slot block: unset it for padded head slots")
            if packing != "cachemir_complex":
                raise ValueError("LLAMA_GQA needs the cachemir_complex packing")
            from perseus.impl.attention import gqa_dims
            from perseus.impl.blocked import SubRt
            self.sub = SubRt(self.rt, gqa_dims(self.rt.dims, self.G), f"gqa{self.G}")
        self._prefix = None
        self.plain_prompt = None    # (k, v) (layers, n, H_kv d_head): the plain prefix of n positions
        self.taps = None                # {(pos, block): decrypted block output} when a dict
        self._bw = {}
        self._lm = None
        self._em = None                 # the embedding as linears of the argmax's one-hot (`embed_tiles`)
        self._stream = False

    def stream_twin(self):
        """Make this (fakecap) model the CPU twin of a streamed planned run: every weight sum records streamed
        rows (stream_sum_recorder) instead of reading the slot vectors (~75 GB per token)."""
        self._stream = True
        self.inf.mult_coeff_sum = stream_sum_recorder(self.inf)
        self._bw.clear()
        self._lm = self._em = None
        return self

    def _attach(self, lin, name):
        if self._stream:
            if lin.coeffs is None:
                lin.coeffs = StreamRows(name, np.arange(lin.pts.shape[0]), lin.pts)
                lin.tags = self.w.stream_tags(name, lin.pts)
            return lin
        return self.w.attach_coeffs(lin, name)

    # ── weights ──
    def block_weights(self, b):
        if b not in self._bw:
            w = self.w.block(b)
            for f in ("q", "k", "v", "out", "kv") + (() if w.mlp else ("down",) if w.gateup is not None
                                                      else ("gate", "up", "down")):
                if getattr(w, f) is not None:
                    self._attach(getattr(w, f), f"b{b}.{dict(kv=w.kv_entry, out=w.out_entry).get(f, f)}")
            if w.gateup is not None:    # LLAMA_GATEUP_STACK: the stacked entry in place of gate and up
                self._attach(w.gateup, f"b{b}.{gateup_entry(w.gateup_c)}")
            for prt in w.mlp:           # LLAMA_MLP_SPLIT: each slice's own entries
                for f in ("gate", "up", "down"):
                    self._attach(getattr(prt, f), f"b{b}.{f}.{prt.tag}")
            if w.qkv_bias is not None:
                if self.packing != "cachemir_complex" or self.G > 1:
                    raise ValueError("Q / K / V biases run on the cachemir_complex packing without LLAMA_GQA")
                self.kv[b].bias = (("kpush.bias", b), lambda v=w.qkv_bias: v)
            self._bw[b] = w
        return self._bw[b]

    def lm_tiles(self):
        if self._lm is None:
            paired = self.rt.ops.complex_payload
            self._lm = self.w.lm_tiles(paired=paired)
            for j, t in enumerate(self._lm):
                self._attach(t, f"lm.c{j}" if paired else f"lm.{j}")
        return self._lm

    def embed_tiles(self):
        if self._em is None:
            self._em = AM.embed_tiles(self.w, attach=self._attach)
        return self._em

    def preload(self):
        """Build (or open) every slot cache entry."""
        for b in range(self.n_layers):
            self.block_weights(b)
        self.lm_tiles()

    def load_plans(self, plan_dir, validate=True):
        return super().load_plans(plan_dir, range(self.n_layers + 1), validate=validate)

    def key0(self, b):
        """(name, slot vector) of block b's key 0 (the BOS) as its K cache holds it, for a softmax centred after the
        attention soft-cap (attention._ref0_score); None for every other block."""
        if not (self.arch.attn_softcap and self.cfgs.block(b)[2].ref_keys):
            return None
        if not hasattr(self, "_key0"):
            self._key0 = {}
        if not self._key0:
            d = self.rt.dims
            for i, (k, v) in enumerate(self.w.bos_kv(self.n_layers)):
                kf = P.expanded_heads(k, self.H, self.H_kv, d.d_head_real, d.H)
                vf = P.expanded_heads(v, self.H, self.H_kv, d.d_head_real, d.H)
                kv = P.plain_cache(d, kf, vf, self.packing, self.rope)
                self._key0[i] = (f"b{i}", np.asarray(kv.k_pend[0]))
        return self._key0[b]

    def _centred(self, b):
        """Block b's K cache holds every key minus key 0 (a centred softmax without a score map)."""
        return bool(self.cfgs.block(b)[2].ref_keys) and not self.arch.attn_softcap

    def _shift(self, b):
        """(name, slot vector) of the public vector block b's keys are pushed minus (SoftmaxCfg.shift_vec), or None."""
        cfg = self.cfgs.block(b)[2]
        if not cfg.shift_vec:
            return None
        if self.arch.attn_softcap or self.packing != "cachemir_complex" or switch_on("LLAMA_GQA"):
            raise ValueError("a shifted softmax needs the cachemir_complex decode, no attention soft-cap, no LLAMA_GQA")
        from perseus.impl.attention import shift_slots
        return f"b{b}", shift_slots(self.rt.dims, cfg)

    # ── the BOS prefix ──
    def prefix_caches(self):
        """The plain slot vectors of every block's cache after the BOS push (prefix.py)."""
        if self._prefix is None:
            d = self.rt.dims
            dh = d.d_head_real
            out = []
            Hc = self.H_kv if self.G > 1 else self.H
            dc = self.sub.dims if self.G > 1 else d
            if self.plain_prompt is not None:
                # the plain prefix: positions 0 .. n-1 pushed from the exact model's K / V (prefix.plain_cache_n)
                Ks, Vs = self.plain_prompt
                for b in range(self.n_layers):
                    kfs = [P.expanded_heads(k, Hc, self.H_kv, dh, dc.H) for k in Ks[b]]
                    vfs = [P.expanded_heads(v, Hc, self.H_kv, dh, dc.H) for v in Vs[b]]
                    out.append(P.plain_cache_n(dc, kfs, vfs, self.packing, self.rope, centre=self._centred(b), shift=self._shift(b)))
                self._prefix = out
                return out
            for b, (k, v) in enumerate(self.w.bos_kv(self.n_layers)):
                kf = P.expanded_heads(k, Hc, self.H_kv, dh, dc.H)
                vf = P.expanded_heads(v, Hc, self.H_kv, dh, dc.H)
                out.append(P.plain_cache(dc, kf, vf, self.packing, self.rope, centre=self._centred(b), shift=self._shift(b)))
            self._prefix = out
        return self._prefix

    def _encrypt_public(self, vec):
        """An encryption of the public slot vector `vec`: a fresh encryption of zero plus it."""
        z = self.core.encode_token_input(self.inf, np.zeros(self.rt.dims.dim))
        return self.rt.ops.add_pt(z, vec)

    def start(self):
        """Reset the caches to the BOS prefix (cache count 1 everywhere)."""
        enc = self._encrypt_public
        self._parked.clear()
        for i, (kv, pk) in enumerate(zip(self.kv, self.prefix_caches())):
            kv.reset()
            if isinstance(kv, ComplexKVCache):
                kv.k_buckets = [enc(c) for c in pk.k_buckets]
                kv.k_pend = [enc(c) for c in pk.k_pend]
                kv.v_buckets = [None if c is None else enc(c) for c in pk.v_buckets]
                if kv.v_level and hasattr(self.rt.ops.fhe, "fresh_at"):     # where the pushes keep them
                    for c in kv.v_buckets:
                        if c is not None:
                            self.rt.ops.fhe.fresh_at(c, kv.v_level)
                kv.k_ref = None if pk.k_ref is None else enc(pk.k_ref)
            else:
                kv.k_groups = [enc(c) for c in pk.k_groups]
                kv.v_lanes = [None if c is None else enc(c) for c in pk.v_lanes]
            kv.k_count, kv.v_count = pk.k_count, pk.v_count
            if self.kv_offload:
                # ~65 fresh ciphertexts per block: parked in the pinned KV arena at once (the whole
                # prefix does not fit the device next to the keys), reloaded by the stage prefetch
                cts, keys = self.stage_caches(i)
                self.rt.ops.device_sync()
                self.inf.kv_store(cts, keys)
                self.inf.kv_sync()
                self.inf.kv_evict(cts)
                self._parked[i] = set(keys)

    # ── the hooks ──
    def step_masks(self, pos):
        """Per block the attention masks at cache count pos + 1 (the prefix included) and the
        RoPE masks of position `pos` (shared by every block)."""
        art = self.sub if self.G > 1 else self.rt
        d = art.dims
        cx = self.packing == "cachemir_complex"
        items = []
        for b in range(self.n_layers):
            if cx:      # the V selectors of the cache's own fold (an adopted cache keeps the one it was filled with)
                items += complex_attention_step_masks(art, self.cfgs.block(b)[2], pos + 1, pos % d.t, fold=self.kv[b].v_fold)
            else:
                items += attention_step_masks(art, self.cfgs.block(b)[2], pos + 1, pos % d.t)
        kind = self.packing if self.rt.ops.complex_payload else "real"
        items += rope_step_masks(art, self.rope, pos, kind)
        if self.G > 1:
            items = [(art._key(k), b) for k, b in items]
        seen, out = set(), []
        for key, build in items:
            if key not in seen:
                seen.add(key); out.append((key, build))
        return out

    def routes_for(self, pos):
        """SM_PERIODIC=2: the Gp x tH-slot route of the softmax's (Gp tH)-periodic values (cache count pos + 1)."""
        from perseus.impl.attention import sm_periodic
        if not getattr(self.rt.ops, "sm_periodic_general", False):
            return None
        art = self.sub if self.G > 1 else self.rt
        gp = max(1, sm_periodic(art, pos + 1))
        return gp, ({gp * art.dims.tH} if gp > 1 else set())

    def stage_caches(self, i):
        if i < self.n_layers:
            return self.kv[i].cts(f"impl.b{i}.")
        return None

    def token_stages(self, x, pos, head=True):
        if self.arch.sliding_window and pos >= self.arch.sliding_window:
            raise ValueError(f"position {pos}: past the {self.arch.sliding_window}-token window of the local layers "
                             "(the port attends globally)")
        def block_fn(b):
            def compute(x):
                if self.taps is not None and b in self.tap_blocks:
                    self.rt.tap = lambda name, ct: self.taps.__setitem__((pos, f"{b}.{name}"), self._decode_any(ct))
                else:
                    self.rt.tap = None
                cap = self.enter_stage(b, pos)
                with self.rt.step(f"blk{b}"):
                    x = llama_block(self.rt, x, self.block_weights(b), self.kv[b], self.cfgs.block(b),
                                    pos, self.rope, last=b == self.n_layers - 1,
                                    gqa=(self.sub, self.G) if self.G > 1 else None, post=self.cfgs.post(b),
                                    softcap=self.cfgs.softcap(b), act_step=self.arch.act_step, k0=self.key0(b))
                self.exit_stage(b, cap)
                if self.taps is not None:           # debug: every block's output, decrypted
                    self.taps[(pos, b)] = self.hidden(x)
                return x
            return compute

        def tail_fn(x):
            b = self.n_layers
            cap = self.enter_stage(b, pos)
            with self.rt.step("tail"):
                h = rms_norm(self.rt, x, self.cfgs.ln_f, pos)
                if self.lmhead_cap is not None:
                    self.rt.ops.bootstrap_hint(h, int(self.lmhead_cap), True)
                if head and LMHEAD_BOTTOM:
                    # the logits are only decrypted: the head's products land at the bottom of the chain, on the
                    # fewest limbs (Gemma-2's 256k-vocab head: 512 streamed sums per token). A pending rescale is paid
                    # before the drop by the compile (apply_plan's level_reduce)
                    self.rt.ops.level_drop(h, self.rt.ops.headroom(2))
                if head:
                    tiles = self.lm_tiles()
                    prep = prepare_linear_input(self.rt, h, tiles[0].d_in, tiles[0].d_out)
                    h = [apply_linear(self.rt, prep, t) for t in tiles]
            self.exit_stage(b, cap)
            return h

        stages = [(f"blk{b}", None, block_fn(b)) for b in range(self.n_layers)]
        stages.append(("tail", None, tail_fn))
        return stages

    # ── the server's loop: the next token chosen and embedded encrypted ──
    def argmax_encrypted(self, tiles, pos):
        """The one-hot of position `pos`'s logits, in their layout (stage n_layers + 1). The LM head leaves them at the
        bottom of the chain, on the fewest limbs: the copies are where the plan refreshes them (a stage's own inputs are
        no refresh sites), at the correction factor their size needs."""
        b = self.n_layers + 1
        cap = self.enter_stage(b, pos)
        with self.rt.step("cutmax"):
            tiles = [self.rt.ops.copy(x) for x in tiles]
        z = AM.argmax(self.rt, tiles, self.cfgs.cutmax or AM.config(), self.vocab)
        self.exit_stage(b, cap)
        return z

    def feedback(self, z, next_pos):
        """Position `next_pos`'s input, the embedding of the one-hot `z`'s token, refreshed (stage n_layers + 2). RoPE
        turns the keys inside the blocks: the input holds no position, and the stage belongs to the step that chose z."""
        b = self.n_layers + 2
        cap = self.enter_stage(b, next_pos - 1)
        x = AM.lookup(self.rt, z, self.embed_tiles())
        with self.rt.step("lookup"):
            self.rt.ops.bootstrap_real(x)
        self.exit_stage(b, cap)
        return x

    def decode_z(self, z):
        return AM.onehot(self.rt, z, self.vocab)

    # ── the forward ──
    def encode_input(self, token):
        return self.rt.ops.encode_token(self.w.embedding(token))

    def decode_token(self, x, pos, head=True):
        return self.run_stages(x, pos, self.token_stages(x, pos, head))

    def logits(self, tiles):
        from perseus.impl.layout import decode_linear_output
        d, N = self.rt.dims, self.rt.dims.N
        out = []
        if self.rt.ops.complex_payload:
            for m, tile in enumerate(tiles):
                cv = self.rt.ops.decrypt_slots_complex(tile)
                out += [decode_linear_output(cv.real, N, d.hid, N), decode_linear_output(cv.imag, N, d.hid, N)]
        else:
            out = [self.rt.ops.decode_linear_output(t, d.hid, N) for t in tiles]
        return self.post_logits(np.concatenate(out)[:self.vocab])

    def post_logits(self, lg):
        """What the decrypted LM head output still needs: the Arch's final logit soft-cap (monotone: an encrypted
        argmax would not need it)."""
        from .arch import softcap
        return softcap(lg, self.arch.final_softcap) if self.arch.final_softcap else lg

    tap_blocks = ()

    def _decode_any(self, ct):
        """A tapped ciphertext's real slot values (token or MLP layout, decoded by the caller)."""
        return self.rt.ops.decrypt_slots_complex(ct).real.copy()

    def hidden(self, x):
        """Decrypt a block's output (token features, for debugging against the mirror)."""
        return self.rt.ops.decode_token(x)

    # ── drivers ──
    def adopt_cache(self, i, src):
        """Block i starts from a handed-off cache (handoff.to_decode_cache) instead of the BOS prefix."""
        kv = self.kv[i]
        if src.v_fold != kv.v_fold:
            raise ValueError(f"the handed V cache is summed over period {src.v_fold}, the model's over {kv.v_fold} (KV_V_FOLD)")
        kv.k_buckets, kv.k_pend, kv.v_buckets, kv.k_ref = src.k_buckets, src.k_pend, src.v_buckets, src.k_ref
        kv.k_count, kv.v_count = src.k_count, src.v_count
        if self.kv_offload:
            self.park(i)

    def park(self, i):
        cts, keys = self.stage_caches(i)
        self.rt.ops.device_sync()
        self.inf.kv_store(cts, keys)
        self.inf.kv_sync()
        self.inf.kv_evict(cts)
        self._parked[i] = set(keys)

    def run_decode(self, tokens, gt_logits=None, on_token=None, start=None, argmax=False):
        """Teacher-forced decode of tokens[1:] after the BOS prefix (tokens[0] must be BOS):
        one forward per position, logits decrypted per token. Returns per-token dicts.
        `start`: first position, the caches already adopted (adopt_cache) up to it. `argmax`: the server's loop stages
        too (argmax_encrypted, feedback), the next input staying teacher-forced."""
        if start is None:
            self.start()
        results = []
        for pos in range(start or 1, len(tokens)):
            self.token_begin(pos)
            x = self.encode_input(tokens[pos])
            tiles = self.decode_token(x, pos)
            self.token_tail(pos)
            rec = self.token_end(pos)
            lg = self.logits(tiles)
            rec.update(logits=lg, top1=int(np.argmax(lg)), bootstraps=int(getattr(self.inf.fhe, "total_bootstraps", 0)))
            if gt_logits is not None and pos < len(gt_logits):
                rec.update(dist_report(lg, np.asarray(gt_logits[pos])))
            if argmax:
                z = self.argmax_encrypted(tiles, pos)
                rec["cutmax"] = int(np.argmax(self.decode_z(z)))
                self.feedback(z, pos + 1)
            results.append(rec)
            if on_token:
                on_token(rec)
        return results


def kl(p_logits, q_logits):
    p = np.asarray(p_logits, dtype=np.float64); q = np.asarray(q_logits, dtype=np.float64)
    lp = p - p.max(); lp -= np.log(np.exp(lp).sum())
    lq = q - q.max(); lq -= np.log(np.exp(lq).sum())
    return float(np.sum(np.exp(lp) * (lp - lq)))


def dist_report(ours, ref):
    ours = np.asarray(ours, dtype=np.float64); ref = np.asarray(ref, dtype=np.float64)
    top1, rtop = int(np.argmax(ours)), int(np.argmax(ref))
    return {"ref": rtop, "ref_rank": int((ours > ours[rtop]).sum()), "kl": kl(ref, ours), "hit": top1 == rtop}
