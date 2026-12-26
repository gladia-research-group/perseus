"""The model's op stream, block by block, from the CPU recorder (fakecap): what the planned runs compile."""
from __future__ import annotations


class BlockRec:
    __slots__ = ("nodes", "pts", "objs", "metas", "x_in", "out", "out_names", "final", "_ins", "kv_pre", "kv_post")

    def __init__(self, nodes, pts, objs, metas):
        self.nodes, self.pts, self.objs = nodes, pts, objs      # v2 nodes; pt_N -> values; anon -> ct object
        self.metas = metas                                      # anon -> (level, deg) when first read
        self.x_in = self.out = None                             # the stage's input / output object(s)
        self.out_names = []                                     # the output objects' graph names at block end
        self._ins = None
        self.final = {}                                         # id(K/V object) -> its graph name at block end
        self.kv_pre = {}                                        # id(K/V object) -> its cache key at block entry
        self.kv_post = {}                                       # cache key -> its graph name at block end

    def inputs(self):
        """Names read and never produced, in first-use order (= the compiled program's input order)."""
        if self._ins is not None:
            return self._ins
        made, out = set(), []
        for n in self.nodes:
            if n["op_type"] == "auto_bootstrap":
                made.add(n["output"])
                continue
            for x in n["inputs"]:
                if not x.startswith(("pt_", "const(", "rot(", "hint_lev(", "lvl_cap(")) and x not in made and x not in out:
                    out.append(x)
            made.add(n["output"])
        self._ins = out
        return out

    def pos(self):
        return {n: i for i, n in enumerate(self.inputs())}


class Recorder:
    """The model on the CPU recorder, one token at a time (structure only: no magnitudes)."""

    def __init__(self, model, n_layers):
        from .. import fakecap
        self.model, self.n_layers = model, n_layers
        fhe = model.inf.fhe
        fhe.magnitude_suppressed = True
        self.blocks = {}
        rec = self
        # wrap the model's own core and naming hooks, never an earlier Recorder's: its Core class and hooks close
        # over that Recorder, which would keep every block it recorded alive (BERT: ~22 GB per token count)
        base = getattr(model.core, "_rec_base", type(model.core))
        if not hasattr(fhe, "_rec_orig"):
            fhe._rec_orig = (fhe.pt_var, fhe.var)

        class Core(base):
            _rec_base = base

            def begin_subgraph_capture(self, inf, b):
                f = inf.fhe
                f.gen += 1
                f.nodes, f.ct_counter, f.pt_counter = [], 0, 0
                f._rec_pts, f._rec_objs, f._rec_metas = {}, {}, {}
                return True

            def end_subgraph_capture(self, inf, b):
                f = inf.fhe
                rec.blocks[b] = BlockRec(f.nodes, f._rec_pts, f._rec_objs, f._rec_metas)
                f.nodes = None
        model.core = Core()
        pt_var, var = fhe._rec_orig

        def rec_pt_var(pt):
            new = not (pt.gen == fhe.gen and pt.name)
            name = pt_var(pt)
            if new and fhe.nodes is not None:
                fhe._rec_pts[name] = pt.vec
            return name

        def rec_var(ct):
            new = not (ct.gen == fhe.gen and ct.name)
            name = var(ct)
            if new and fhe.nodes is not None:
                fhe._rec_objs[name] = ct
                fhe._rec_metas[name] = (int(ct.level), int(ct.noise_deg))
            return name
        fhe.pt_var, fhe.var = rec_pt_var, rec_var
        self._fakecap = fakecap
        self.values = True
        self.first = 0                     # the position of token 0 (Llama decode: 1, the BOS prefix holds 0)
        self.restart = True                # token 0 resets the model (start()); False: it continues from its state
                                           # (a decode after a prefill hand-off)

    def stage(self, fn, x):
        """A prefill stage `fn(x)` on the recorder, one slot kept per ciphertext unless `values` (the compile reads the
        op stream, the metas and the plaintexts; every ciphertext of a stage stays referenced until it ends: a
        1500-position Whisper encoder block would hold ~300 GB of slot vectors)."""
        cap = self._fakecap.CapCt
        old, cap.novec = cap.novec, not self.values
        try:
            return fn(x)
        finally:
            cap.novec = old

    def token(self, t, row, argmax=False):
        """{block: BlockRec} of token t (position first + t; blocks 0..n_layers-1, the tail, CutMax when `argmax`)."""
        m, self.blocks = self.model, {}
        pos = t + self.first
        self._fakecap.CapCt.novec = not self.values
        if t == 0 and self.restart:
            m.start()
        m.token_begin(pos)
        x = m.encode_input(row)
        caches = [m.stage_caches(i) for i in range(self.n_layers)]
        for i, (_label, pre, fn) in enumerate(m.token_stages(x, pos)):
            if pre is not None:
                m.rt.ops.load_pts(pre)
            kv_pre = {}
            if i < self.n_layers and m.stage_caches(i):
                kv_pre = {id(c): k for c, k in zip(*m.stage_caches(i))}
            x_in, x = x, fn(x)
            if pre is not None:
                m.rt.ops.evict_pts(pre)
            r = self.blocks[i]
            r.x_in, r.out = x_in, x
            r.out_names = [o.name for o in (x if isinstance(x, (list, tuple)) else [x])]
            if i < self.n_layers:
                cts, keys = m.stage_caches(i)
                r.final = {id(c): c.name for c in cts}
                r.kv_pre = kv_pre
                r.kv_post = {k: c.name for c, k in zip(cts, keys)}
        m.token_tail(pos)
        if argmax:
            b = self.n_layers + 1
            z = m.argmax_encrypted(x, t)
            r = self.blocks[b]
            r.x_in, r.out = x, z
            r.out_names = [o.name for o in (z if isinstance(z, (list, tuple)) else [z])]
        del caches
        return self.blocks


def record_refresh(model, ops_of: dict, ct):
    """The twin's bootstrap of `ct` outside every stage (a hand-off's K / V), returned refreshed; its nodes join
    `ops_of` {input (level, deg): nodes}, which StreamedPlannedRun.refresh_ops compiles into programs."""
    fhe, key = model.inf.fhe, (int(ct.level), int(ct.noise_deg))
    if fhe.nodes is not None:
        raise RuntimeError("record_refresh inside a recorded stage")
    fhe.gen += 1
    fhe.nodes, fhe.ct_counter, fhe.pt_counter = [], 0, 0
    try:
        model.rt.ops.bootstrap(ct)
        ops_of.setdefault(key, fhe.nodes)
    finally:
        fhe.nodes = None
    return ct
