"""Llama prefill on ``perseus.impl.prefill``: the prompt after BOS as complex chunk pairs, BOS K/V a public prefix."""
from __future__ import annotations

import math
import os
import time

import numpy as np

from perseus.settings import switch, switch_on
from perseus.impl.activation import gelu
from perseus.impl.layout import cm_params
from perseus.impl.linear import EncodedLinear
from perseus.impl.norm import rms_norm_lanes
from perseus.impl.poly import im_cleanse
from perseus.impl.prefill import (name_inputs, gelu_joint, Chunks, decrypt_prompt, dense_linear, encode_prompt, join, norm_all, norm_pair,
                                  prefill_attention, split)

from perseus.impl import blocked as BL
from perseus.impl.prefill import evict_block_masks
from perseus.impl.pcmm import run as pcmm_run

from . import prefix as PX
from .model import LlamaModel, dist_report
from .weights import rotation_of


def real_linear(lin: EncodedLinear, name: str, part=None) -> EncodedLinear:
    """A real EncodedLinear from a slot cache entry: `part` "re" / "im" of a complex linear, or output-unpacked."""
    N = lin.pts.shape[1]
    if part is not None:
        pts = np.asarray(lin.pts.real if part == "re" else lin.pts.imag, dtype=np.float64)
    elif lin.outputpack:
        p = cm_params(N, lin.d_in, lin.d_out)
        rop = p.r_o // 2
        src = np.asarray(lin.pts)
        pts = np.empty((p.r_i * p.r_o, N))
        for j in range(p.r_i):
            blk = src[j * rop:(j + 1) * rop]
            pts[j * p.r_o:(j + 1) * p.r_o:2] = 2.0 * blk.real
            pts[j * p.r_o + 1:(j + 1) * p.r_o:2] = 2.0 * blk.imag
    else:
        pts = np.asarray(lin.pts, dtype=np.float64)
    return EncodedLinear(lin.d_in, lin.d_out, pts, None, name, False)


# PF_NORM_SHARE=1: one RMSNorm inverse-sqrt chain for every chunk (period <= the Llama sparse route's 256)
_NORM_SHARE = switch_on("PF_NORM_SHARE", "1", at_import=True)
_NORM_PERIOD = 256
# PF_LINEAR=pcmm: every linear a PCMM inside a refresh
_PCMM = switch("PF_LINEAR", "", at_import=True) == "pcmm"
# PF_LAST_QUERY=1 (blocked layout, unpaged): the last block computes the last position alone past its K / V (the first
# token reads nothing else)
_LAST_QUERY = switch_on("PF_LAST_QUERY", at_import=True)
# PF_GELU_JOINT=1: one refresh point for both halves between the SiLU's P1 and P2
_GELU_JOINT = switch_on("PF_GELU_JOINT", at_import=True)
# PF_GLU_XU=1 (with the forced joint): x u before the refresh, the GLU output one level shallower
_GLU_XU = switch_on("PF_GLU_XU", at_import=True)
_GLU_LEAN = switch_on("PF_GLU_LEAN", at_import=True)
# PF_PCMM_INFOLD=down,qkv,gate_up: the PCMM pre-division (pc-gpu matmul::pcmm::prediv: a linear whose stamp w_scale 2^shift passes
# 2^PREDIV_STAMP_LOG2 lowers its inputs' scale by the excess on a level of its own, which the plan keeps free) folded
# into the producer instead: the linear's weights carry 2^k more (its stamp drops by k to the limit) and its inputs' value
# 2^-k less, on a plaintext the producer multiplies anyway (down: the GLU's GELU series coefficients), so they reach the
# PCMM a level deeper, at the precision the pre-division gives them (k bits of their scale); qkv / gate_up: ln_1's /
# ln_2's inverse square root's region mask (blocked.norm_blocked out_scale). The planner sees the
# lowered stamps through PLAN_PCMM_STAMPS
_INFOLD = {x for x in switch("PF_PCMM_INFOLD", "", at_import=True).split(",") if x}
PREDIV_SHIFT, PREDIV_STAMP_LOG2 = 1, 20          # pc-gpu matmul::pcmm (plan.placer.planner PCMM_PREDIV_*)


def glu_pair(rt, G, U, cfg, dense=False, act: str = "silu", out_scale: float = 1.0):
    """2 (silu(g) u) per chunk of G, U = (A + i B) / 2, in the MLP layout or (`dense`) the PCMM's token layout.
    `out_scale` (dense): the output times it, on the activation's mask (PF_PCMM_INFOLD's down)."""
    ops, d = rt.ops, rt.dims
    gA, gB = split(ops, G)
    uA, uB = split(ops, U)
    if dense:
        mask = ("pf.silu.dense" if out_scale == 1.0 else ("pf.silu.dense", out_scale),
                lambda s: np.full(d.N, s * out_scale))
    else:
        from perseus.impl.layout import active_expanded_lanes
        mask = ("pf.silu.lanes", lambda s: active_expanded_lanes(d, s, d.tp_E))
    if _GELU_JOINT and dense and _GLU_XU and _GLU_LEAN:
        a, b = gelu_joint(rt, gA, gB, cfg, mask, us=(uA, uB), act=act)   # 2 Re a + 2 i Re b with one conjugate
        return ops.add(ops.add(a, ops.mult_i(b)), ops.conjugate(ops.sub(a, ops.mult_i(b))))
    if _GELU_JOINT and dense and _GLU_XU:
        hA, hB = (im_cleanse(ops, h) for h in gelu_joint(rt, gA, gB, cfg, mask, us=(uA, uB)))
    elif _GELU_JOINT:
        aA, aB = gelu_joint(rt, gA, gB, cfg, mask)
        hA = im_cleanse(ops, ops.mult(aA, uA))
        hB = im_cleanse(ops, ops.mult(aB, uB))
    elif dense:
        hA = im_cleanse(ops, ops.mult(gelu(rt, gA, cfg, mask=mask), uA))
        hB = im_cleanse(ops, ops.mult(gelu(rt, gB, cfg, mask=mask), uB))
    else:       # captured op order: each half's product right after its SiLU
        hA = im_cleanse(ops, ops.mult(gelu(rt, gA, cfg, lanes=d.tp_E), uA))
        hB = im_cleanse(ops, ops.mult(gelu(rt, gB, cfg, lanes=d.tp_E), uB))
    return join(ops, hA, hB)


def llama_prefill_block(rt, Xs, w, cfgs, ch: Chunks, rope, prefix_kv):
    ops, d = rt.ops, rt.dims
    ln1, ln2, sm, act = cfgs
    tap = getattr(rt, "tap", None) or (lambda name, cts: None)
    skip = Xs
    with rt.step("ln_1"):
        Y = norm_all(rt, Xs, ln1, ch, rms=True, max_period=_NORM_PERIOD) if _NORM_SHARE else \
            [norm_pair(rt, X, ln1, ch, c, rms_norm_lanes) for c, X in enumerate(Xs)]
    with rt.step("qkv"):
        K, V, Q = dense_linear(rt, Y, [w.kv, w.q], ch, d.t, d.t, 0.5, 0.5)
    tap("q", Q); tap("k", K); tap("v", V)
    with rt.step("attn"):
        O = prefill_attention(rt, Q, K, V, sm, ch, rope=rope, prefix=prefix_kv)
    tap("attn", O)
    with rt.step("out_proj"):
        (A,) = dense_linear(rt, O, [w.out], ch, d.t, d.t, 1.0, 1.0)
    Xs = [ops.add(a, s) for a, s in zip(A, skip)]
    tap("res1", Xs)
    skip = Xs
    with rt.step("ln_2"):
        Y = norm_all(rt, Xs, ln2, ch, rms=True, max_period=_NORM_PERIOD) if _NORM_SHARE else \
            [norm_pair(rt, X, ln2, ch, c, rms_norm_lanes) for c, X in enumerate(Xs)]
    with rt.step("gate_up"):
        G, U = dense_linear(rt, Y, [w.gate, w.up], ch, d.t, d.tp_E, 0.5, 0.5)
    with rt.step("glu"):
        H = [glu_pair(rt, g, u, act) for g, u in zip(G, U)]
    with rt.step("down"):
        (Dn,) = dense_linear(rt, H, [w.down], ch, d.tp_E, d.t, 0.5, 1.0)
    return [ops.add(a, s) for a, s in zip(Dn, skip)]


def llama_prefill_block_pcmm(rt, Xs, P, cfgs, ch: Chunks, rope, prefix_kv):
    """llama_prefill_block with every linear a PCMM (P: LlamaPrefill.pcmm_weights), all in the token layout."""
    ops = rt.ops
    ln1, ln2, sm, act = cfgs
    tap = getattr(rt, "tap", None) or (lambda name, cts: None)
    skip = Xs
    with rt.step("ln_1"):
        Y = norm_all(rt, Xs, ln1, ch, rms=True, max_period=_NORM_PERIOD) if _NORM_SHARE else \
            [norm_pair(rt, X, ln1, ch, c, rms_norm_lanes) for c, X in enumerate(Xs)]
    with rt.step("qkv"):
        K, V, Q = [], [], []
        for y in Y:
            k, v, q = pcmm_run(rt, [y], P["qkv"])
            K.append(k); V.append(v); Q.append(q)
    tap("q", Q); tap("k", K); tap("v", V)
    with rt.step("attn"):
        O = prefill_attention(rt, Q, K, V, sm, ch, rope=rope, prefix=prefix_kv)
    tap("attn", O)
    with rt.step("out_proj"):
        A = [pcmm_run(rt, [o], P["out"])[0] for o in O]
    Xs = [ops.add(a, s) for a, s in zip(A, skip)]
    tap("res1", Xs)
    skip = Xs
    with rt.step("ln_2"):
        Y = norm_all(rt, Xs, ln2, ch, rms=True, max_period=_NORM_PERIOD) if _NORM_SHARE else \
            [norm_pair(rt, X, ln2, ch, c, rms_norm_lanes) for c, X in enumerate(Xs)]
    out = []
    for y in Y:
        with rt.step("gate_up"):
            GU = pcmm_run(rt, [y], P["gate_up"])
            nb = len(GU) // 2
        with rt.step("glu"):
            H = [glu_pair(rt, g, u, act, dense=True) for g, u in zip(GU[:nb], GU[nb:])]
        with rt.step("down"):
            out.append(pcmm_run(rt, H, P["down"])[0])
    return [ops.add(a, s) for a, s in zip(out, skip)]


def _memdbg(rt, tag):
    """PF_MEMDBG=1: print device free / pool reserved after a stage."""
    if not switch("PF_MEMDBG"):
        return
    core = rt.ops.core
    if hasattr(core, "device_free_gb"):
        rt.ops.device_sync()
        st = core.gpu_pool_stats() if hasattr(core, "gpu_pool_stats") else {}
        print(f"[memdbg] {tag}: free={core.device_free_gb():.2f}GB pool={st.get('reserved_gb', 0):.2f}GB", flush=True)


def llama_prefill_block_blocked(rt, Xs, P, cfgs, ch: Chunks, rope, prefixes, B, kv=None, layer=0, paged=None,
                                last=None, post=None, softcap=None, act_fn: str = "silu"):
    """llama_prefill_block_pcmm on the channel-blocked layout (Xs[g][k]; whole heads per block).
    `paged` = (page, store): attention_paged on the K / V operands of the earlier pages in `store`. `last`: the only
    position the block's output must hold (every position's K / V is still computed): its attention alone
    (blocked.attention_last), then it fills every lane of the residual stream. `post`: the (attention, MLP) output
    norms' configs (arch.Arch.post_norms; their gammas P["post1"] / P["post2"]) before each residual add;
    `softcap`: the attention logit soft-cap's config (block.softcap_map on the scores at scale 1)."""
    ops, K = rt.ops, B.Kkv
    ln1, ln2, sm, act = cfgs
    smap = None
    if softcap is not None and not sm.cap_fold:      # cap_fold: the soft-cap rides the exp's series
        from perseus.examples.llama.block import softcap_map
        f = softcap_map(softcap)
        smap = lambda r, x: f(r, x, 1.0, 0.0, scale=1.0)

    def post_norm(i, X):
        # the norm's output is 2 inv_out_scale LN (norm_blocked); post = (1 + w) / inv_out_scale: post / 2 lands
        # (1 + w) LN on the residual's scale
        with rt.step(("ln_1p", "ln_2p")[i]):
            return BL.norm_blocked(rt, X, post[i], ch, B, rms=True, max_period=_NORM_PERIOD,
                                   gamma=0.5 * P[("post1", "post2")[i]], tag=f"b{layer}.post{i + 1}")
    _memdbg(rt, "in")
    skip = Xs
    infold = P.get("infold", {})
    with rt.step("ln_1"):
        Y = BL.norm_blocked(rt, Xs, ln1, ch, B, rms=True, max_period=_NORM_PERIOD, out_scale=infold.get("qkv", 1.0))
    with rt.step("qkv"):
        Q, Kc, V = [], [], []
        for y in Y:
            o = pcmm_run(rt, y, P["qkv"])
            Kc.append(o[:K]); V.append(o[K:2 * K]); Q.append(o[2 * K:])
    _memdbg(rt, "qkv")
    with rt.step("attn"):
        if last is not None:
            # the one-query attention whatever the other blocks run (CCMM included); paged, only the prompt's one page
            # (its K / V handed off as the paged attention's: every key's, post-RoPE)
            if paged is not None and paged[0] != 0:
                raise ValueError("PF_LAST_QUERY: paged, a one-page prompt")
            O = BL.attention_last(rt, Q, Kc, V, sm, ch, B, last, rope=rope, prefixes=prefixes, kv=kv, score_map=smap)
            skip = [BL.token_bcast(rt, skip[0], ch, B, last)]
        elif paged is not None:
            if smap is not None:
                raise NotImplementedError("a score map on the paged attention (PF_PAGED)")
            from perseus.impl.ccmm_paged import attention_paged
            O = attention_paged(rt, Q, Kc, V, sm, ch, B, paged[0], paged[1], rope=rope, prefixes=prefixes,
                                kv=kv if kv is not None else [dict() for _ in range(B.Kkv)], layer=layer, final=len(paged) > 2 and paged[2])
        else:
            O = BL.attention_blocked(rt, Q, Kc, V, sm, ch, B, rope=rope, prefixes=prefixes, kv=kv, layer=layer,
                                     score_map=smap)
    _memdbg(rt, "attn")
    with rt.step("out_proj"):
        A = [pcmm_run(rt, o, P["out"]) for o in O]
    if post is not None:
        A = post_norm(0, A)
    Xs = [[ops.add(a, s) for a, s in zip(ra, rs)] for ra, rs in zip(A, skip)]
    _memdbg(rt, "out_proj")
    skip = Xs
    with rt.step("ln_2"):
        Y = BL.norm_blocked(rt, Xs, ln2, ch, B, rms=True, max_period=_NORM_PERIOD,
                            out_scale=infold.get("gate_up", 1.0))
    _memdbg(rt, "ln_2")
    out = []
    for y in Y:
        with rt.step("gate_up"):
            GU = pcmm_run(rt, y, P["gate_up"])
            nb = len(GU) // 2
        with rt.step("glu"):
            H = [glu_pair(rt, g, u, act, dense=True, act=act_fn, out_scale=P.get("infold", {}).get("down", 1.0))
                 for g, u in zip(GU[:nb], GU[nb:])]
        with rt.step("down"):
            out.append(pcmm_run(rt, H, P["down"]))
    if post is not None:
        out = post_norm(1, out)
    _memdbg(rt, "mlp")
    return [[ops.add(a, s) for a, s in zip(ra, rs)] for ra, rs in zip(out, skip)]


def _infold(lin) -> float:
    """PF_PCMM_INFOLD on one PcmmLinear: its weights times 2^k (w_scale / 2^k), k its stamp's excess over the
    pre-division limit; returns the 2^-k its inputs' producer folds in."""
    if lin.shift <= PREDIV_SHIFT:
        return 1.0
    k = max(0, round(math.log2(lin.w_scale * 2.0 ** lin.shift)) - PREDIV_STAMP_LOG2)
    lin.w_scale /= 2.0 ** k
    return 2.0 ** -k


def _layout_blocked():
    return switch("PF_LAYOUT", "") == "blocked"


class LlamaPrefill(LlamaModel):
    def __init__(self, inf, weights, cfgs, **kw):
        kw.setdefault("kv_offload", False)
        super().__init__(inf, weights, cfgs, **kw)
        if self.arch.qkv_bias:
            raise NotImplementedError(f"the {self.arch.family} prefill: no Q / K / V biases yet (the decode has them)")
        if self.arch.family != "llama":
            # the blocked layout's block carries the post norms and the soft-cap (the CCMM path: only folded into the
            # exp's series, SoftmaxCfg.cap_fold; attention_blocked refuses a score map there); paging does not yet
            bad = [k for k, ok in (("PF_LAYOUT=blocked", _layout_blocked()),
                                   ("PF_PAGED off", switch("PF_PAGED", "0") in ("", "0"))) if not ok]
            if bad:
                raise NotImplementedError(f"the {self.arch.family} prefill needs: {', '.join(bad)}")

    def prefix_kv(self, b):
        """Block b's BOS key / value as slot vectors on every lane (RoPE at position 0 is the identity)."""
        d = self.rt.dims
        if not hasattr(self, "_bos"):
            self._bos = self.w.bos_kv(self.n_layers)
        k, v = self._bos[b]
        dh = d.d_head_real
        kf = PX.expanded_heads(k, self.H, self.H_kv, dh, d.H)     # the model's head slots (Gemma-2: 16 of 256)
        vf = PX.expanded_heads(v, self.H, self.H_kv, dh, d.H)
        if _layout_blocked():
            B = self.blocks
            kg, vg = B.kv_vec(kf), B.kv_vec(vf)
            return [(np.repeat(kg[k * B.nch:(k + 1) * B.nch], B.t), np.repeat(vg[k * B.nch:(k + 1) * B.nch], B.t))
                    for k in range(B.Kkv)]
        return np.repeat(kf, d.t), np.repeat(vf, d.t)

    def last_position(self, ch: Chunks):
        """PF_LAST_QUERY: the prompt position the last block computes alone (the last), else None."""
        return ch.T - 1 if _LAST_QUERY and _layout_blocked() else None

    @property
    def blocks(self):
        G = self.H // self.H_kv if switch("PF_GQA", "") == "1" else 1
        return BL.Blocks(self.rt.dims, int(switch("PF_NCH", "512")), G)

    def prefill(self, tokens, on_block=None, on_kv=None):
        """tokens[0] = BOS (public prefix), tokens[1:] the prompt -> the dense residual stream after the blocks.
        `on_kv(b, K, V)` (blocked GQA): block b's K[kv block][chunk] (post-RoPE) / V, after its planned stage."""
        d = self.rt.dims
        T = len(tokens) - 1
        blk_l = _layout_blocked()
        B = self.blocks if blk_l else None
        ch = Chunks(T, B.t if blk_l else d.t, base=1)
        self.token_begin(0)
        rows = np.stack([self.w.embedding(t) for t in tokens[1:]])
        if blk_l:
            Xs = BL.encode_blocked(self.rt, rows, ch, B)
            for b in range(self.n_layers):
                t0 = time.time()
                cap = self.enter_stage(b, 1)
                BL.name_blocked(self.inf, Xs)
                kvs = None if on_kv is None else [{} for _ in range(B.Kkv)]
                last = self.last_position(ch) if b == self.n_layers - 1 else None
                with self.rt.step(f"blk{b}"):
                    Xs = llama_prefill_block_blocked(self.rt, Xs, self.pcmm_weights(b), self.cfgs.block(b), ch,
                                                     self.rope, self.prefix_kv(b), B, kvs, layer=b, last=last,
                                                     post=self.cfgs.post(b), softcap=self.cfgs.softcap(b),
                                                     act_fn=self.arch.act)
                self.exit_stage(b, cap)
                if on_kv is not None:
                    on_kv(b, [x["K"] for x in kvs], [x["V"] for x in kvs])
                evict_block_masks(self.rt)
                if on_block is not None:
                    on_block(b, Xs, time.time() - t0)
            return Xs, ch, self.token_end(0)
        Xs = encode_prompt(self.rt, rows, ch)
        for b in range(self.n_layers):
            t0 = time.time()
            w = self.pcmm_weights(b) if _PCMM else self.block_weights(b)
            blk = llama_prefill_block_pcmm if _PCMM else llama_prefill_block
            cap = self.enter_stage(b, 1)
            name_inputs(self.inf, Xs)
            with self.rt.step(f"blk{b}"):
                Xs = blk(self.rt, Xs, w, self.cfgs.block(b), ch, self.rope, self.prefix_kv(b))
            self.exit_stage(b, cap)
            evict_block_masks(self.rt)
            if on_block is not None:
                on_block(b, Xs, time.time() - t0)
        return Xs, ch, self.token_end(0)

    def prefill_paged(self, tokens, on_block=None, on_kv=None):
        """PF_PAGED=1: tokens[0] = BOS, the prompt in pages (ccmm_paged: page 0 = 127 tokens, then 128 each, the last
        padded with copies of its last token), every page through all blocks with the same per-block plan. Returns
        [(Xs, ch)] per page and the token record. `on_block(page, b, Xs, ch, seconds)`."""
        from perseus.impl.ccmm_paged import page_tokens
        B = self.blocks
        prompt = list(tokens[1:])
        pages, i, p = [], 0, 0
        while i < len(prompt):
            n = page_tokens(p)
            chunk = prompt[i:i + n]
            pages.append((chunk + [chunk[-1]] * (n - len(chunk)), 1 if p == 0 else i + 1))
            i += n
            p += 1
        stores = [[] for _ in range(self.n_layers)]
        if _LAST_QUERY and len(pages) > 1:
            raise ValueError("PF_LAST_QUERY: paged, a one-page prompt")
        self.token_begin(0)
        out = []
        for p, (toks, base) in enumerate(pages):
            ch = Chunks(len(toks), B.t, base=base)
            rows = np.stack([self.w.embedding(t) for t in toks])
            Xs = BL.encode_blocked(self.rt, rows, ch, B)
            for b in range(self.n_layers):
                t0 = time.time()
                self.rt._scope_visits.clear()
                cap = self.enter_stage(b, 1)
                plan = self._plan_for(b)
                self.rt.rearm_plan = None if plan is None else (lambda plan=plan: self.core.install_plan_live(self.inf, plan))
                BL.name_blocked(self.inf, Xs)
                kvs = None if on_kv is None else [{} for _ in range(B.Kkv)]
                last = self.last_position(ch) if b == self.n_layers - 1 else None
                with self.rt.step(f"blk{b}"):
                    Xs = llama_prefill_block_blocked(self.rt, Xs, self.pcmm_weights(b), self.cfgs.block(b), ch,
                                                     self.rope, self.prefix_kv(b), B, kvs, layer=b,
                                                     paged=(p, stores[b], p == len(pages) - 1), last=last,
                                                     post=self.cfgs.post(b), softcap=self.cfgs.softcap(b),
                                                     act_fn=self.arch.act)
                self.rt.rearm_plan = None
                self.exit_stage(b, cap)
                if on_kv is not None:
                    on_kv(p, b, [x["K"] for x in kvs], [x["V"] for x in kvs])
                evict_block_masks(self.rt)
                if on_block is not None:
                    on_block(p, b, Xs, ch, time.time() - t0)
            out.append((Xs, ch))
        return out, self.token_end(0)

    def pcmm_weights(self, b):
        """Block b's PcmmLinears, scaled as the pair path's outputs (PF_PCMM_LLAMA_SCALES), cached next to the slots."""
        from perseus.impl.pcmm import PcmmLinear, band_shift, pinned_planes, weight_bits
        from .weights import block_matrices
        cache = self.__dict__.setdefault("_pcmm_w", {})
        if b in cache:
            return cache[b]
        d = self.rt.dims
        m = {}

        def mats():
            if not m:
                m["x"] = block_matrices(self.w.store, self.cfgs, b, d)
            return m["x"]

        wb = weight_bits()

        blk_l = _layout_blocked()
        B = self.blocks if blk_l else None
        t_enc = B.t if blk_l else d.t
        tag = f"blk{t_enc}." if blk_l else ""

        # the hidden / head blocks that hold real channels / heads (Blocks.Kh / Ka): a padded model's linears skip the
        # rest (Gemma-2: hidden 5 of 8 blocks, heads 4 of 8; their outputs would be exact zeros)
        trim = blk_l and (B.Kh, B.Ka) != (B.K, B.K)

        # PF_ATTN=ccmm with d_head 2 D (Gemma-2's 256): Q / K / V columns and the out rows in the CCMM's half-head view
        # (sinc.half_perm: Llama's SinC maps as they are); not the PF_LAST_QUERY block, whose attention_last reads the
        # native channel order (its RoPE and prefix vectors)
        hv = (blk_l and switch("PF_ATTN", "") == "ccmm" and d.d_head == 256
              and not (_LAST_QUERY and b == self.n_layers - 1))
        if hv:
            from perseus.impl import sinc as SC
        hc = (lambda W: SC.half_cols(W, B.nch)) if hv else (lambda W: W)
        hr = (lambda W: SC.half_rows(W, B.nch)) if hv else (lambda W: W)

        def enc(name, build, scale):
            # cached at scale 1: a power-of-two scale only moves w_scale
            tg = f"blk{t_enc}g{B.G}." if blk_l and B.G > 1 and name in ("qkv", "out") else tag
            if trim:
                tg += f"h{B.Kh}a{B.Ka}."
            if hv and name in ("qkv", "out"):
                tg += "hv."
            f = self.w.dir / f"pcmm3.w{wb}.{tg}b{b}.{name}.npz"
            if not f.exists():
                # the planes now, also under deferred_planes (SANA's recording twin): they are written out here
                lin = PcmmLinear.encode(build(), t_enc, 1.0, name=name, wbits=wb, defer=False)
                tmp = self.w.dir / f".pcmm3.w{wb}.{tg}b{b}.{name}.{os.getpid()}.tmp.npz"
                np.savez(tmp, Wd=lin.Wd, ws=lin.w_scale, n=np.array([lin.n_in, lin.n_out]))
                os.replace(tmp, f)
            z = np.load(f)
            nm = f"{getattr(self, 'lin_prefix', 'b')}{b}.{name}"      # (an encoder inside another model: its own)
            return PcmmLinear(int(z["n"][0]), int(z["n"][1]), pinned_planes(self.core, z["Wd"]), float(z["ws"]) / scale,
                              band_shift(nm), None, nm, t_enc if blk_l else 0)

        sc = [float(x) for x in switch("PF_PCMM_LLAMA_SCALES", "0.25,1,0.25,0.5").split(",")]
        if blk_l:
            Er, h, a = d.E_real, B.Kh * B.nch, B.Ka * B.nch
            # the MLP width on whole blocks (gate / up / down: Gemma-2's 9216 at nch 2048 is 4.5): zero channels
            Ep = -(-Er // B.nch) * B.nch
            pc = (lambda W: W) if Ep == Er else (lambda W: np.pad(W, ((0, 0), (0, Ep - W.shape[1]))))
            pr = (lambda W: W) if Ep == Er else (lambda W: np.pad(W, ((0, Ep - W.shape[0]), (0, 0))))
            cache[b] = {"qkv": enc("qkv", lambda: np.hstack([hc(B.kv_cols(mats().K)), hc(B.kv_cols(mats().V)),
                                                             hc(B.group_cols(mats().Q)[:, :a])])[:h], sc[0]),
                        "out": enc("out", lambda: hr(B.group_rows(mats().O)[:a, :h]), sc[1]),
                        "gate_up": enc("gate_up", lambda: np.hstack([pc(mats().Gate[:h, :Er]), pc(mats().Up[:h, :Er])]),
                                       sc[2]),
                        "down": enc("down", lambda: pr(mats().Down[:Er, :h]), sc[3])}
            if self.arch.post_norms:
                cache[b].update(post1=np.asarray(mats().post1, dtype=np.float64),
                                post2=np.asarray(mats().post2, dtype=np.float64))
            if _INFOLD:
                cache[b]["infold"] = {n: _infold(cache[b][n]) for n in _INFOLD & {"down", "qkv", "gate_up"}}
            return cache[b]
        cache[b] = {"qkv": enc("qkv", lambda: np.hstack([mats().K, mats().V, mats().Q]), sc[0]),
                    "out": enc("out", lambda: mats().O, sc[1]),
                    "gate_up": enc("gate_up", lambda: np.hstack([mats().Gate, mats().Up]), sc[2]),
                    "down": enc("down", lambda: mats().Down, sc[3])}
        return cache[b]

    def hidden_rows(self, Xs, ch):
        if _layout_blocked():
            return BL.decrypt_blocked(self.rt, Xs, ch, self.blocks, self.rt.dims.dim)
        return decrypt_prompt(self.rt, Xs, ch, self.rt.dims.dim)


def plain_logits(model, hidden):
    """The final RMSNorm + LM head in float64 on decrypted hidden rows (T, dim), the residual rotation undone."""
    st = model.w.store
    R = rotation_of(model.cfgs, model.rt.dims.dim)
    h = np.asarray(hidden, dtype=np.float64)
    if R is not None:
        h = h @ R.T
    eps = float(st.config["rms_norm_eps"])
    ar = model.arch
    n = h / np.sqrt((h * h).mean(axis=1, keepdims=True) + eps) * (ar.norm_offset + st.tensor("model.norm.weight")
                                                                 .astype(np.float64)) * ar.logit_scale
    W = st.tensor("model.embed_tokens.weight" if ar.tied else "lm_head.weight")
    lg = np.concatenate([n @ W[i:i + 8192].astype(np.float64).T for i in range(0, W.shape[0], 8192)], axis=1)
    return model.post_logits(lg)            # the Arch's final logit soft-cap (Gemma-2)


def _hf_hidden(model, tokens, n_layers):
    """Per-block hidden rows of positions 1.. from the HF fp32 model on the CPU (each decoder layer's output)."""
    import torch
    from . import hf
    m = hf.load_model(device="cpu")
    out = {}
    def hook(b):
        def f(_m, _i, o):
            y = o[0] if isinstance(o, tuple) else o          # a decoder layer returns its hidden (tuple or tensor)
            out[b] = y[0, 1:].double().numpy()
        return f
    hs = [layer.register_forward_hook(hook(b)) for b, layer in enumerate(m.model.layers[:n_layers])]
    with torch.no_grad():
        m(torch.tensor([list(tokens)]))
    for h in hs:
        h.remove()
    return [out[b] for b in range(n_layers)]


def exact_hidden(model, tokens, n_layers):
    """Float64 Llama blocks on the prompt (BOS included): per-block hidden rows of positions 1.., rotated basis.
    Another architecture (arch.Arch): the HF fp32 model's (_hf_hidden)."""
    if model.arch.family != "llama":
        if rotation_of(model.cfgs, model.rt.dims.dim) is not None:
            raise ValueError("exact_hidden: a residual rotation off Llama")
        return _hf_hidden(model, tokens, n_layers)
    st = model.w.store
    c = st.config
    H, H_kv = int(c["num_attention_heads"]), int(c["num_key_value_heads"])
    D = int(c["hidden_size"]); dh = D // H
    eps = float(c["rms_norm_eps"])
    inv = np.asarray(model.cfgs.model["rope_inv_freq"], dtype=np.float64)
    t = lambda n: st.tensor(n).astype(np.float64)
    x = t("model.embed_tokens.weight")[np.asarray(tokens)]
    T = x.shape[0]
    pos = np.arange(T)[:, None] * inv[None, :]
    cos, sin = np.cos(np.concatenate([pos, pos], 1)), np.sin(np.concatenate([pos, pos], 1))

    def rope(a):                       # (T, heads, dh)
        h = dh // 2
        rot = np.concatenate([-a[..., h:], a[..., :h]], -1)
        return a * cos[:, None, :] + rot * sin[:, None, :]
    rms = lambda a, g: a / np.sqrt((a * a).mean(1, keepdims=True) + eps) * g
    R = rotation_of(model.cfgs, D)
    out = []
    mask = np.triu(np.full((T, T), -np.inf), 1)
    for b in range(n_layers):
        p = f"model.layers.{b}."
        n = rms(x, t(p + "input_layernorm.weight"))
        q = rope((n @ t(p + "self_attn.q_proj.weight").T).reshape(T, H, dh))
        k = rope((n @ t(p + "self_attn.k_proj.weight").T).reshape(T, H_kv, dh))
        v = (n @ t(p + "self_attn.v_proj.weight").T).reshape(T, H_kv, dh)
        o = np.zeros((T, H, dh))
        for hh in range(H):
            kh = hh // (H // H_kv)
            s = q[:, hh] @ k[:, kh].T / np.sqrt(dh) + mask
            pr = np.exp(s - s.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
            o[:, hh] = pr @ v[:, kh]
        x = x + o.reshape(T, D) @ t(p + "self_attn.o_proj.weight").T
        n = rms(x, t(p + "post_attention_layernorm.weight"))
        g = n @ t(p + "mlp.gate_proj.weight").T
        x = x + (g / (1 + np.exp(-g)) * (n @ t(p + "mlp.up_proj.weight").T)) @ t(p + "mlp.down_proj.weight").T
        out.append((x if R is None else x @ R)[1:].copy())
    return out


def report(logits, gt):
    rows = [dist_report(lg, g) for lg, g in zip(logits, gt)]
    kls = sorted(r["kl"] for r in rows)
    return rows, {"top1": sum(r["hit"] for r in rows), "n": len(rows), "medianKL": kls[len(kls) // 2],
                  "maxKL": kls[-1]}


def block0_taps(model, tokens):
    """Float64 block-0 tap values in the prefill layouts, positions 1.. (q / k / v pre-RoPE at 1/2)."""
    from perseus.impl.layout import rearrange_qkv_biases
    st = model.w.store
    c = st.config
    H, H_kv = int(c["num_attention_heads"]), int(c["num_key_value_heads"])
    D = int(c["hidden_size"]); dh = D // H
    eps = float(c["rms_norm_eps"])
    inv = np.asarray(model.cfgs.model["rope_inv_freq"], dtype=np.float64)
    t = lambda n: st.tensor(n).astype(np.float64)
    x = t("model.embed_tokens.weight")[np.asarray(tokens)]
    T = x.shape[0]
    p = "model.layers.0."
    n = x / np.sqrt((x * x).mean(1, keepdims=True) + eps) * t(p + "input_layernorm.weight")
    q = n @ t(p + "self_attn.q_proj.weight").T
    k = n @ t(p + "self_attn.k_proj.weight").T
    v = n @ t(p + "self_attn.v_proj.weight").T
    exp = lambda a: np.repeat(a.reshape(T, H_kv, dh), H // H_kv, axis=1).reshape(T, D)
    k, v = exp(k), exp(v)
    pos = np.arange(T)[:, None] * inv[None, :]
    cos, sin = np.cos(np.concatenate([pos, pos], 1)), np.sin(np.concatenate([pos, pos], 1))

    def rope(a):
        a = a.reshape(T, H, dh)
        h2 = dh // 2
        return (a * cos[:, None] + np.concatenate([-a[..., h2:], a[..., :h2]], -1) * sin[:, None])
    qr, kr = rope(q), rope(k)
    o = np.zeros((T, H, dh))
    mask = np.triu(np.full((T, T), -np.inf), 1)
    for hh in range(H):
        s = qr[:, hh] @ kr[:, hh].T / np.sqrt(dh) + mask
        pr = np.exp(s - s.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
        o[:, hh] = pr @ v.reshape(T, H, dh)[:, hh]
    res1 = x + o.reshape(T, D) @ t(p + "self_attn.o_proj.weight").T
    R = rotation_of(model.cfgs, D)
    if R is not None:
        res1 = res1 @ R
    inter = lambda a: np.stack([rearrange_qkv_biases(r, H) for r in a])
    return {"q": 0.5 * inter(q)[1:], "k": 0.5 * inter(k)[1:], "v": 0.5 * inter(v)[1:],
            "attn": inter(o.reshape(T, D))[1:], "res1": res1[1:]}
