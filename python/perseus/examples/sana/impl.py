"""SANA-Sprint's sampler encrypted on the impl driver: `SanaImpl` runs, per step of hf.STEPS, the patch embedding, the
28 blocks and the output head as stages (capture / plan stages on a session; the CPU twin for the capture), the linears
through the session's PCMM engine (StC-first, perseus.impl.pcmm). Stage state: the residual X[g][k] (G x 3
ciphertexts), the carry C[g] (G) and the prompt's caption rows T[k] (3 ciphertexts, one chunk: the text tokens on the
real lanes), from which each block takes its cross-attention keys and values (the public BOS row's are plaintext).
A step's head adds its F, times the coefficient F enters with, to the carry: the next step's model input (renoise:
p x_in + r z2, the client's, plus q F), then the last's latent (a x_in + b F, a = 1), which the client decrypts."""
from __future__ import annotations

import numpy as np

from perseus.dit import linear
from perseus.dit.cross_attention import prompt_rows
from perseus.dit.hidden import Hidden
from perseus.impl.driver import ImplModel
from perseus.impl.prefill import name_inputs

from . import hf
from . import layout as L
from . import model as M
from .block import block
from .layout import G, LANES, N, NCH


class SanaImpl(ImplModel):
    def __init__(self, inf, W, nl, *, core=None, n_layers=None, profile=False):
        super().__init__(inf, core=core, profile=profile, dims=L.geometry()[0])
        assert len(hf.STEPS) <= 2, "the carry: renoise's p x_in is the client's on the first step only"
        self.W, self.nl = W, nl
        self.Ws = [W.step(i) for i in range(len(hf.STEPS))]
        self.n_layers = W.n_layers if n_layers is None else n_layers
        self.lin = linear.Pcmms()
        self._bw = {}

    @property
    def r(self):
        return getattr(self.nl, "resid_scale", np.ones(L.D))

    def bw(self, i, b):
        if (i, b) not in self._bw:
            self._bw[i, b] = M.fold_block(self.Ws[i], b, self.r, self.nl, hf.step_tag(i))
        return self._bw[i, b]

    def embed_lin(self):
        return M.embed_lin(self.W, self.r)

    def head_lin(self, i):
        """Step i's head: F times the coefficient it enters the next model input with (renoise's q), or the latent
        (the last step's b; its a is 1: the carry adds x_in as is)."""
        t = hf.STEPS[i]
        k = hf.scm_constants(t)
        assert abs(k["a"] - 1.0) < 1e-12
        c = k["b"] if i + 1 == len(hf.STEPS) else hf.renoise(hf.STEPS[i + 1], t)["q"]
        return M.out_lin(self.Ws[i], c, hf.step_tag(i) + "out")

    def set_prompt(self, x_in, txt_rows, txt_bos, z2=None):
        """The prompt the next forward / recording runs on: the model input x_in (32, IMG, IMG), the caption rows of the
        prompt's tokens (n_tok, D) and of BOS (D,) (public: the transformer's constant first key), the second step's
        noise z2 (32, IMG, IMG; the client's, as x_in)."""
        self.x_in, self.txt_rows, self.txt_bos = np.asarray(x_in), np.asarray(txt_rows), np.asarray(txt_bos)
        self.z2 = None if z2 is None else np.asarray(z2)

    @staticmethod
    def carry(x_in, z2):
        """The client's carry: what the first head's output adds to its F (the next model input's p x_in + r z2; with
        one step the latent's x_in)."""
        if len(hf.STEPS) == 1:
            return x_in
        rn = hf.renoise(hf.STEPS[1], hf.STEPS[0])
        return rn["p"] * x_in + rn["r"] * z2

    def stages(self):
        """[(label, fn(state) -> state)], state = the model input's G ciphertexts (embed) or the residual's (row-major
        [g][k]), then C's G, then T's 3; a head's out: the next model input's G then T's 3 (the next embed passes the
        input on as C: a pass-through copy), the last's the latent's G. Fewer layers: the first step's embed and blocks
        alone."""
        rt, nl = self.rt, self.nl
        ops = rt.ops
        _d, B, ch = L.geometry()
        n_tok, txt_bos = len(self.txt_rows), self.txt_bos

        def parts(state):
            return state[:-3 - G], state[-3 - G:-3], state[-3:]

        def out(X, C, T):
            # a stage produces its outputs (C's and T's copies), rescales realized (one degree at every stage boundary)
            return [ops.realize(x) for x in X.flat()] + [ops.copy(c) for c in C] + [ops.copy(t) for t in T]

        def embed(i):
            def fn(state):
                if i == 0:
                    xs, C, T = parts(state)
                else:                                         # the model input is the carry too (a = 1): passed on
                    xs, T = state[:-3], state[-3:]
                    C = xs
                return out(self.lin(rt, [[x] for x in xs], self.embed_lin(), hidden=True), C, T)
            return fn

        def blk(i, b):
            def fn(state):
                xs, C, T = parts(state)
                lk, lv, wk = M.text_lins(self.W, b)
                K, V = (self.lin(rt, [T], x, (n_tok, 0))[0] for x in (lk, lv))
                Kb, Vb = prompt_rows(rt, K, V, wk, nl, f"b{b}.xa", n_tok, *M.bos_rows(self.W, b, txt_bos))
                return out(block(rt, Hidden.from_flat(xs, G), self.bw(i, b), Kb, Vb, nl, self.lin, b), C, T)
            return fn

        def head(i):
            def fn(state):
                xs, C, T = parts(state)
                N2 = Hidden.from_flat(xs, G).unscale(rt, self.r, "out.ln").norm(rt, nl.ln("out.ln"), ch, B)
                Y = [ops.realize(ops.add(row[0], c)) for row, c in zip(self.lin(rt, N2, self.head_lin(i)), C)]
                if i + 1 == len(hf.STEPS):
                    return Y                                  # the latent
                return Y + [ops.copy(t) for t in T]           # the next model input (its embed passes it on as C)
            return fn
        full = self.n_layers == self.W.n_layers
        st = []
        for i in range(len(hf.STEPS) if full else 1):
            s = hf.step_tag(i)
            st += [(s + "embed", embed(i))] + [(f"{s}blk{b}", blk(i, b)) for b in range(self.n_layers)] + \
                ([(s + "head", head(i))] if full else [])
        return st

    def prefill_stages(self, ch=None):
        def stage(i, lab, fn):
            def compute(state):
                cap = self.enter_stage(i, 0)
                name_inputs(self.inf, state)
                # the pf_in names name_inputs just gave inputs 1.. (an in-place refresh hint inside the stage renames an
                # input ciphertext: the recorder reads these, not the names after the stage ran). Input 0 keeps None:
                # it carries a stale name here and gets its graph name (anon_<n>) at its first read in the stage
                self.__dict__.setdefault("_entry_names", {})[i] = (
                    [None] + [getattr(c, "name", None) for c in state[1:]] if hasattr(self.inf, "name_ct") else None)
                with self.rt.step(lab):
                    state = fn(state)
                self.exit_stage(i, cap)
                return state
            return compute
        return [(lab, None, stage(i, lab, fn)) for i, (lab, fn) in enumerate(self.stages())]

    def encrypt(self, vecs):
        ops = self.rt.ops
        zero = ops.core.encode_token_input(ops.inf, np.zeros(self.rt.dims.dim))
        return [ops.add_pt(zero, v) for v in vecs]

    def input_values(self, x_in=None, txt_rows=None, z2=None):
        """The client's slot vectors: the model input's rows (32 channels, G chunk pairs), the carry's (`carry`), then
        the prompt's caption rows (n_tok tokens on the real lanes of one chunk, 3 blocks)."""
        x_in = self.x_in if x_in is None else x_in
        z2 = self.z2 if z2 is None else z2
        txt_rows = self.txt_rows if txt_rows is None else txt_rows
        T = np.zeros((LANES, 3 * NCH))
        T[:len(txt_rows), :L.D] = txt_rows
        tv = [np.ascontiguousarray(T[:, k * NCH:(k + 1) * NCH].T.reshape(N)).astype(complex) for k in range(3)]
        return [v for img in (x_in, self.carry(x_in, z2)) for row in L.encode(L.to_slots(img), 1) for v in row] + tv

    def prefill(self, rows=None, on_block=None):
        """The forward on the set prompt: (output ciphertexts, None, token record); `rows` unused (PlannedPrefill's
        signature)."""
        self.start()
        self.token_begin(0)
        stages = self.prefill_stages(None)
        if on_block is not None:
            stages = [(lab, pre, (lambda s, fn=fn, i=i: on_block(i, fn(s)))) for i, (lab, pre, fn) in enumerate(stages)]
        state = self.run_stages(self.encrypt(self.input_values()), 0, stages)
        return state, None, self.token_end(0)

    def decrypt_latent(self, xs):
        """The latent (32, IMG, IMG) from the last head's G ciphertexts (decrypted here, or slot vectors)."""
        ops = self.rt.ops
        rows = L.decode([[x if isinstance(x, np.ndarray) else ops.decrypt_slots_complex(x)] for x in xs], 32)
        return L.from_slots(rows)


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)
