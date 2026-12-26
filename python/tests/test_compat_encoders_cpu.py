"""BERT, GPT-2, ViT and Whisper by their earlier names and calls (perseus/compat): the helpers against plain numpy, and
one-block models on random weights whose earlier methods return what the present ones do."""
import contextlib
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
T, DIM = 128, 768


class Store:
    """Random one-block weights under the export's names."""
    config = {"num_attention_heads": 12, "hidden_size": DIM, "layer_norm_eps": 1e-12}
    n_layers = 1

    def __init__(self, seed=0):
        self.rng, self.made = np.random.default_rng(seed), {}

    def tensor(self, name):
        if name not in self.made:
            self.made[name] = self._new(name)
        return self.made[name]

    r = tensor

    def has(self, name):
        return True

    def shape(self, name):
        return self.tensor(name).shape

    def _new(self, name):
        rnd = lambda *s, by=0.02: by * self.rng.standard_normal(s)  # noqa: E731
        w = name.endswith("weight")
        if ".ln_" in name:
            return 1.0 + rnd(DIM) if w else rnd(DIM)
        if "wte" in name:
            return rnd(200, DIM)
        if "c_attn" in name:
            return rnd(3 * DIM, DIM) if w else rnd(3 * DIM)
        if "c_fc" in name:
            return rnd(4 * DIM, DIM) if w else rnd(4 * DIM)
        if name.endswith("c_proj.bias"):
            return rnd(DIM, by=1.0)         # the second LayerNorm's variance in every config's range
        if "mlp" in name:
            return rnd(DIM, 4 * DIM) if w else rnd(DIM)
        return rnd(DIM, DIM) if w else rnd(DIM)


def _mirror():
    from perseus.impl import blocked as BL
    from perseus.impl.layout import Dims
    from perseus.impl.ops import NumpyOps
    from perseus.impl.prefill import Chunks
    from perseus.impl.rt import Rt
    d, ops = Dims.gpt2(), NumpyOps()
    ops.inf = types.SimpleNamespace(step=lambda label: contextlib.nullcontext())
    ops.decrypt_slots_complex = np.asarray
    B = BL.Blocks(d, 512)
    ch = Chunks(T, B.t, bidir=True, keys=T)
    rows = np.random.default_rng(0).standard_normal((T, DIM))
    full = np.pad(rows, ((0, 0), (0, d.hid - DIM)))
    return BL, Rt(ops, d), B, ch, rows, [list(r) for r in BL.blocked_slots(full, ch, B)]


def test_affine_blocked():
    from perseus.examples.bert.model import affine_blocked
    BL, rt, B, ch, rows, Xs = _mirror()
    g, b = np.random.default_rng(1).standard_normal((2, DIM))
    got = BL.decrypt_blocked(rt, affine_blocked(rt, Xs, g, b, ch, B, "t"), ch, B, DIM)
    assert np.abs(got - (0.5 * g * rows + b)).max() < 1e-12


def test_unscale(monkeypatch):
    from perseus.examples.vit import weights as V
    from perseus.examples.vit.prefill import unscale_blocked
    BL, rt, B, ch, rows, Xs = _mirror()
    gain = np.where(np.arange(DIM) == 7, 1 / 16, 1.0)
    monkeypatch.setattr(V, "residual_scale", lambda dim=DIM: gain)
    assert np.array_equal(V.unscale(rows), rows / gain)
    monkeypatch.setattr(V, "MASSIVE", ())
    assert unscale_blocked(rt, Xs, B) is Xs
    monkeypatch.setattr(V, "MASSIVE", (7,))
    got = BL.decrypt_blocked(rt, unscale_blocked(rt, Xs, B), ch, B, DIM)
    assert np.abs(got - rows / gain).max() < 1e-12


def test_references():
    import math

    from perseus.examples.bert import data
    from perseus.examples.vit import weights as V
    from perseus.examples.whisper.run_encoder import report_block
    x = np.linspace(-3, 3, 7)
    assert np.allclose(data.gelu(x), [0.5 * v * (1 + math.erf(v / math.sqrt(2))) for v in x], atol=1e-12)
    rows = np.random.default_rng(2).standard_normal((9, DIM))
    taps = V.block0_taps(Store(), rows)
    assert taps["u"].shape == (9, 4 * DIM) and np.abs(taps["u"]).max() == taps["u_max"]
    text = report_block(rows + 1.0, rows)
    assert text.startswith("maxerr=1 ") and report_block(3, rows + 1.0, rows) == text
    assert report_block(b=3, got=rows + 1.0, ref=rows) == text


def _run(model, **env):
    """`model`'s check below in a process of its own: the PF_* switches are read at import."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT), PF_PCMM_SHIFT="6", PERSEUS_SLOTVEC_CACHE="0",
               CKKS_COMPLEX="1", LN_CHEB="1", SM_CHEB_GS="1", GELU_FOLD="1", **env)
    r = subprocess.run([sys.executable, __file__, model], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]


def test_models_blocked():
    _run("blocked", PF_LAYOUT="blocked", PF_LINEAR="pcmm")


def test_gpt2_pairs():
    _run("pairs", PF_LAYOUT="", PF_LINEAR="pairs")


def _session():
    from perseus.runner import env
    env.export_env(None, chain="n32", CUDA_VISIBLE_DEVICES="")
    from perseus.impl import blocked as BL
    from perseus.impl import fakecap
    from perseus.impl.layout import Dims, ladder_radix_bits, ladder_radix_steps
    from perseus.impl.pcmm import rot_steps
    from perseus.impl.prefill import diag_rot_steps, prefill_rot_steps
    d = Dims.gpt2()
    fakecap.session_env(dict(os.environ), {})
    steps = prefill_rot_steps(d) | diag_rot_steps(d) | rot_steps() | fakecap.GPT2_BAND
    steps |= ladder_radix_steps(d, ladder_radix_bits())
    _, inf = fakecap.make_session(d, steps | BL.blocked_rot_steps(BL.Blocks(d, 512), ladder_radix_bits()))
    return inf, fakecap


def _cfgs(name):
    from perseus.impl import config
    return config.load_configs(f"configs/model/approximation/{name}/configs.json")


def _same(a, b):
    assert np.abs(a).max() < 100
    assert np.array_equal(a, b), np.abs(np.asarray(a) - np.asarray(b)).max()


def check_blocked():
    from perseus.examples.bert.model import BertEncoder, BertPrefill, bert_block
    from perseus.examples.gpt2.model import Gpt2Model
    from perseus.examples.gpt2.prefill import Gpt2Prefill
    from perseus.examples.vit import weights as V
    from perseus.examples.vit.prefill import VitPrefill, vit_block
    from perseus.examples.whisper.decoder import WhisperDecoder
    from perseus.examples.whisper.encoder import WhisperEncoder
    from perseus.impl import blocked as BL
    inf, fakecap = _session()
    rows, store = 0.35 * np.random.default_rng(3).standard_normal((T, DIM)), Store()

    # BERT: nested rows, all T positions
    kw = {"core": fakecap.core, "n_layers": 1}
    cfgs = _cfgs("bert_base_n32_t128")
    new, old = BertEncoder(inf, store, cfgs, **kw), BertPrefill(inf, store, cfgs, **kw)
    Xs, ch, _ = new.prefill(rows, 90)
    Xe, ch = old.encode(rows, 90)
    out = bert_block(old.rt, Xe, old.weights(0), cfgs.block(0), ch, old.blocks, 0)
    assert len(out[0]) == old.blocks.K
    _same(old.hidden(out, ch)[:90], new.hidden(Xs, ch))
    old.block_forward = lambda b, X, ch: X          # the forward's own part, without the block
    seen = []
    Ys, ch, _ = old.forward(rows, 90, on_block=lambda b, X, s: seen.append((b, len(X))))
    assert seen == [(0, len(Ys))] and len(Ys[0]) == old.blocks.K
    assert old.hidden(Ys, ch).shape == (T, DIM) and np.abs(old.hidden(Ys, ch) - rows).max() < 1e-12
    assert old.hidden([x for r in Ys for x in r], ch).shape == (90, DIM)

    # ViT with GPT-2's arguments
    V.patch_matrix, V.embed_offsets = lambda s: np.eye(DIM), lambda s: np.zeros((T, DIM))
    v = VitPrefill(inf, store, _cfgs("vit_base_224"), core=fakecap.core, n_layers=1, packing="cachemir", lmhead_cap=40,
                   fold_ln1=True, fold_ln2=True, fold_lnf=False, kv_offload=False, unit=None, dims=None)
    assert isinstance(v, Gpt2Prefill) and v.lmhead_cap == 40 and v.embed_weights().name == "emb"
    seen = []
    Xs, ch, _ = v.prefill(rows, lambda b, X, s: seen.append(b))
    assert seen == [0]
    Xe, taps = v.embed(BL.encode_blocked(v.rt, rows, ch, v.blocks), ch), {}
    out = vit_block(v.rt, Xe, v.diag_weights(0), v.cfgs.block(0), ch, v.blocks, taps.__setitem__)
    _same(BL.decrypt_blocked(v.rt, out, ch, v.blocks, DIM), v.hidden(Xs, ch))
    assert {"ln1", "attn_out", "ln2", "mlp_out"} <= set(taps)
    calls = []
    v.run_blocks = lambda enc, ch, on_block: (calls.append((ch.n_keys, on_block)), None)
    v.prefill(rows, 90, print)
    v.prefill(rows, print, 90)
    assert calls == [(90, print)] * 2
    assert issubclass(WhisperEncoder, VitPrefill) and issubclass(WhisperDecoder, Gpt2Model)


def check_pairs():
    from perseus.examples.gpt2.prefill import Gpt2Prefill, prefill_block, prefill_block_diag
    from perseus.transformer import dense
    inf, fakecap = _session()
    m = Gpt2Prefill(inf, Store(), _cfgs("gpt2_base_n32_thor"), core=fakecap.core, n_layers=1)
    dense.pair_linears, dense.diag_linears = lambda m, b: ("pairs", b), lambda m, b: ("fused", b)
    assert m.prefill_weights(0) == m.block_linears(0) == ("pairs", 0)
    assert m.diag_weights(0) == ("fused", 0)                        # whatever PF_LINEAR
    assert (prefill_block, prefill_block_diag) == (dense.pair_block, dense.diag_block)


if __name__ == "__main__":
    {"blocked": check_blocked, "pairs": check_pairs}[sys.argv[1]]()
