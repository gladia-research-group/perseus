"""The decoder port's architecture switch (perseus/decoder/arch.py) on tiny checkpoints, on the CPU:

- the slot cache's builder is pinned: the matrices and slot vectors of a tiny Llama and a tiny Gemma-2 hash to golden
  values, so an edit that changes what a cached slot vector holds fails here until weights.BUILDER_VERSION is bumped
  with the goldens (the Llama golden is the pre-Arch builder's output: the Llama caches on disk stay valid);
- the plaintext BOS prefix (prefix.bos_kv) matches the HF model's K / V at position 0 for both families;
- the layouts: Llama-3-8B's Dims as before the Arch, Gemma-2-2B's 16 head slots of 256;
- Q on K's padding heads: the packed fused linear is K + iV with Q's heads moved onto K's zero padding heads.
"""
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perseus.decoder import arch as A
from perseus.decoder import weights as W
from perseus.impl.layout import Dims

LLAMA = {"model_type": "llama", "hidden_size": 32, "intermediate_size": 48, "num_attention_heads": 4,
         "num_key_value_heads": 2, "num_hidden_layers": 2, "vocab_size": 64, "rms_norm_eps": 1e-5, "bos_token_id": 1,
         "tie_word_embeddings": False, "rope_theta": 10000.0, "max_position_embeddings": 64}
GEMMA2 = {"model_type": "gemma2", "hidden_size": 24, "intermediate_size": 40, "num_attention_heads": 2,
          "num_key_value_heads": 1, "head_dim": 8, "num_hidden_layers": 2, "vocab_size": 64, "rms_norm_eps": 1e-6,
          "bos_token_id": 2, "tie_word_embeddings": True, "rope_theta": 10000.0, "max_position_embeddings": 64,
          "query_pre_attn_scalar": 16, "attn_logit_softcapping": 50.0, "final_logit_softcapping": 30.0,
          "sliding_window": 32, "hidden_activation": "gelu_pytorch_tanh"}
QWEN2 = {"model_type": "qwen2", "hidden_size": 24, "intermediate_size": 40, "num_attention_heads": 3,
         "num_key_value_heads": 1, "num_hidden_layers": 2, "vocab_size": 64, "rms_norm_eps": 1e-6, "bos_token_id": 3,
         "tie_word_embeddings": True, "rope_theta": 10000.0, "max_position_embeddings": 64}

# sha256[:16] of the tiny checkpoints' block matrices and slot vectors (see the module docstring before editing).
# gemma2 with Q on K's padding heads (weights.q_pad_heads, the default: 2 heads in 4 slots) caches one entry "kvq" in
# place of "q" and "kv"; with LLAMA_Q_PAD=0 it keeps those two, unchanged
GOLDEN = {"llama": ("c9c39daf908946b4", "b270163bbb1207a8"), "gemma2": ("21a5993edd1d4a80", "a6df0b85b96ce0b7"),
          "gemma2_qpad": ("21a5993edd1d4a80", "f8037434715474ee")}


def _exact(shape, k):
    """Deterministic weights exact in float32 (multiples of 1/1024 in [-1, 1)): platform-independent hashes."""
    n = int(np.prod(shape))
    return (((np.arange(n, dtype=np.int64) * 7919 + k * 104729) % 2048 - 1024) / 1024.0).reshape(shape).astype(np.float32)


def _tensors(c):
    d, E, L, V = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"], c["vocab_size"]
    H, Hk = c["num_attention_heads"], c["num_key_value_heads"]
    dh = c.get("head_dim") or d // H
    a = A.arch_of(c)
    t = {"model.embed_tokens.weight": _exact((V, d), 1), "model.norm.weight": _exact((d,), 2)}
    if not a.tied:
        t["lm_head.weight"] = _exact((V, d), 3)
    norms = ("input_layernorm", a.pre_mlp_norm) + (a.post_norms or ())
    for b in range(L):
        p, k = f"model.layers.{b}.", 10 * (b + 1)
        t.update({p + "self_attn.q_proj.weight": _exact((H * dh, d), k), p + "self_attn.k_proj.weight": _exact((Hk * dh, d), k + 1),
                  p + "self_attn.v_proj.weight": _exact((Hk * dh, d), k + 2), p + "self_attn.o_proj.weight": _exact((d, H * dh), k + 3),
                  p + "mlp.gate_proj.weight": _exact((E, d), k + 4), p + "mlp.up_proj.weight": _exact((E, d), k + 5),
                  p + "mlp.down_proj.weight": _exact((d, E), k + 6)})
        if a.qkv_bias:
            t.update({p + f"self_attn.{n}_proj.bias": _exact((h * dh,), k + 50 + i)
                      for i, (n, h) in enumerate((("q", H), ("k", Hk), ("v", Hk)))})
        for i, m in enumerate(norms):
            # norm weights near their identity (Gemma's offset 1 + w: w small)
            t[p + m + ".weight"] = (1.0 - a.norm_offset + _exact((d,), k + 7 + i) / 8).astype(np.float32)
    return t


def _checkpoint(tmp_path, c):
    from safetensors.numpy import save_file
    save_file(_tensors(c), str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(c))
    return W.SafetensorsStore(str(tmp_path))


def _cfgs(c):
    a = A.arch_of(c)
    n = lambda s: types.SimpleNamespace(descale=s)
    L = c["num_hidden_layers"]
    norm = {f"layers.{b}.{s}": n(0.75 + 0.125 * i) for b in range(L) for i, s in enumerate(a.norm_sites)}
    norm["lnf"] = n(0.625)
    act = [types.SimpleNamespace(xmax=8.0 + b) for b in range(L)]
    post = (lambda b: (norm[f"layers.{b}.ln1p"], norm[f"layers.{b}.ln2p"])) if a.post_norms else (lambda b: None)
    return types.SimpleNamespace(model={}, norm=norm, act=act, ln_f=norm["lnf"], post=post,
                                 block=lambda b: (norm[f"layers.{b}.ln1"], norm[f"layers.{b}.ln2"], None, act[b]))


def _sha(arrays):
    h = hashlib.sha256()
    for x in arrays:
        x = np.ascontiguousarray(x)
        h.update(str((x.dtype, x.shape)).encode())
        h.update(x.tobytes())
    return h.hexdigest()[:16]


def builder_hashes(tmp_path, c):
    """(matrices, slot vectors) hashes of the tiny checkpoint `c`: block_matrices of every layer, then the cached
    slot vectors of every block and the LM head (cachemir_complex)."""
    store = _checkpoint(tmp_path, c)
    cfgs = _cfgs(c)
    dims = A.model_dims(c, N=1024)
    mats = []
    for b in range(c["num_hidden_layers"]):
        m = W.block_matrices(store, cfgs, b, dims)
        mats += [x for x in (m.Q, m.K, m.V, m.O, m.Gate, m.Up, m.Down, getattr(m, "post1", None),
                             getattr(m, "post2", None)) if x is not None]
    lw = W.LlamaWeights(store, cfgs, "", dims, "cachemir_complex", cache_dir=str(tmp_path / "slots"))
    for b in range(c["num_hidden_layers"]):
        lw.block(b)
    lw.lm_tiles()
    slots = [np.load(f) for f in sorted(lw.dir.glob("*.npy")) if f.name != "bos_kv.npy"]
    return _sha(mats), _sha(slots)


@pytest.mark.parametrize("family,c,qpad", [("llama", LLAMA, "1"), ("gemma2", GEMMA2, "0"), ("gemma2_qpad", GEMMA2, "1")])
def test_builder_golden(tmp_path, monkeypatch, family, c, qpad):
    monkeypatch.setenv("LLAMA_Q_PAD", qpad)
    got = builder_hashes(tmp_path, c)
    assert got == GOLDEN[family], (f"{family}: the slot cache's builder output changed ({got}); bump "
                                   f"weights.BUILDER_VERSION and update GOLDEN")


def test_builder_key_keeps_llama_caches():
    # version 1 is the pre-version source hash: the Llama-3-8B caches on disk keep their directory
    assert W.BUILDER_VERSION == 1 and W.builder_key() == "4131b6a248f56d4c"


def test_dims():
    llama8b = {"model_type": "llama", "hidden_size": 4096, "intermediate_size": 14336, "num_attention_heads": 32,
               "num_key_value_heads": 8}
    d = A.model_dims(llama8b)
    assert d == Dims(32768, 4096, 4096, 32, 32, 16384, 14336) and repr(d) == repr(Dims(32768, 4096, 4096, 32, 32, 16384, 14336))
    assert (d.tH, d.d_head, d.d_head_real) == (256, 128, 128)
    gemma2b = {"model_type": "gemma2", "hidden_size": 2304, "intermediate_size": 9216, "num_attention_heads": 8,
               "num_key_value_heads": 4, "head_dim": 256, "query_pre_attn_scalar": 256}
    g = A.model_dims(gemma2b)
    assert (g.hid, g.dim, g.H, g.H_real, g.E, g.E_real) == (4096, 2304, 16, 8, 16384, 9216)
    assert (g.tH, g.d_head, g.d_head_real) == (128, 256, 256)
    assert A.arch_of(gemma2b).q_fold == 1.0


def _hf_bos_kv(tmp_path, c):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    store = _checkpoint(tmp_path, c)
    cfg = transformers.AutoConfig.for_model(**{k: v for k, v in c.items() if k != "model_type"},
                                            model_type=c["model_type"])
    cfg._attn_implementation = "eager"
    m = transformers.AutoModelForCausalLM.from_config(cfg).float().eval()
    m.load_state_dict({k: torch.from_numpy(v) for k, v in _tensors(c).items()}, strict=False)
    if A.arch_of(c).tied:
        m.tie_weights()
    out = {}
    hs = []
    for b, layer in enumerate(m.model.layers):
        for kind in ("k", "v"):
            hs.append(getattr(layer.self_attn, f"{kind}_proj").register_forward_hook(
                lambda _m, _i, o, b=b, kind=kind: out.__setitem__((b, kind), o[0, 0].double().numpy())))
    with torch.no_grad():
        m(torch.tensor([[c["bos_token_id"]]]))
    for h in hs:
        h.remove()
    return store, [(out[(b, "k")], out[(b, "v")]) for b in range(c["num_hidden_layers"])]


@pytest.mark.parametrize("c", [LLAMA, GEMMA2, QWEN2], ids=["llama", "gemma2", "qwen2"])
def test_bos_prefix_matches_hf(tmp_path, c):
    from perseus.decoder.prefix import bos_kv
    store, ref = _hf_bos_kv(tmp_path, c)
    for (k, v), (rk, rv) in zip(bos_kv(store), ref):
        np.testing.assert_allclose(k, rk, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(v, rv, rtol=1e-4, atol=1e-5)


def test_qkv_biases_follow_the_columns(tmp_path):
    """Each bias entry sits on the column block_matrices puts its projection's row on."""
    store = _checkpoint(tmp_path, QWEN2)
    d = A.model_dims(QWEN2)
    H, dh = QWEN2["num_attention_heads"], d.d_head_real
    t = lambda n: store.tensor(f"model.layers.1.self_attn.{n}_proj.bias").astype(np.float64)
    want = {"q": t("q"), "k": np.tile(t("k"), H), "v": np.tile(t("v"), H)}      # one KV head, read by every head
    for name, got in zip("qkv", W.block_biases(store, 1, d)):
        assert got.shape == (d.hid,)
        out = np.zeros(d.hid)
        for h in range(H):
            for i in range(dh):
                out[h + d.H * i] = want[name][h * dh + i]
        np.testing.assert_array_equal(got, out)


def test_push_adds_the_biases_after_its_refresh(monkeypatch):
    """The K / V push of bias-free Q, K, V plus push_bias's vector fills the cache, and returns Q, as a push of the biased
    ones; and the bias never enters the refresh."""
    from perseus.impl.attention import ComplexKVCache, cache_kv_push_packed_complex
    from perseus.impl.layout import encode_linear_input
    from perseus.impl.ops import NumpyOps
    d = Dims(4096, 128, 112, 8, 7, 256, 200, head_real=16)
    rng = np.random.default_rng(0)
    real = (np.arange(d.hid) % d.H) < d.H_real
    f = lambda: rng.standard_normal(d.hid) * real
    (bq, bk, bv), seen = (50 * f(), 200 * f(), 5 * f()), []

    class Ops(NumpyOps):
        kv_lanes = qkv_lanes = True

        def bootstrap_real(self, a):
            seen.append(np.abs(a).max())
            return a

    class Rt:
        ops, dims = Ops(), d
        mult_mask = staticmethod(lambda x, key, build: x * build())
        mult_masks = staticmethod(lambda x, keys, builds: [x * b() for b in builds])
        add_mask = staticmethod(lambda x, key, build: x + build())
    lin = lambda x: encode_linear_input(x, d.N, d.hid, d.hid)
    one, two = ComplexKVCache(d.d_head), ComplexKVCache(d.d_head)
    one.bias = ("bias", lambda: W.push_bias(bq, bk, bv, d))
    lane0 = np.arange(d.N) % d.t == 0
    for pos in range(40):
        q, k, v = f(), f(), f()
        a = cache_kv_push_packed_complex(Rt, one, lin(k) + 1j * lin(v), lin(q))
        top = seen[-1]
        b = cache_kv_push_packed_complex(Rt, two, lin(k + bk) + 1j * lin(v + bv), lin(q + bq))
        np.testing.assert_allclose(a[lane0], b[lane0], atol=1e-9)
        assert top < 10 < seen[-1]
    assert len(one.k_buckets) == len(two.k_buckets) and len(one.k_pend) == len(two.k_pend)
    for x, y in zip(one.k_buckets + one.k_pend + one.v_buckets, two.k_buckets + two.k_pend + two.v_buckets):
        np.testing.assert_allclose(x, y, atol=1e-9)


def test_registry():
    assert A.resolve_model("gemma2_2b") == "google/gemma-2-2b"
    assert A.model_entry("google/gemma-2-2b").windows == "gemma2_decode"
    assert A.resolve_model("org/unlisted") == "org/unlisted" and A.model_entry("org/unlisted") is None
    with pytest.raises(ValueError):
        A.arch_of({"model_type": "mistral", "hidden_size": 8, "num_attention_heads": 2})


def test_q_pad_heads():
    from perseus.impl.layout import Dims
    llama = A.model_dims({"model_type": "llama", "hidden_size": 4096, "intermediate_size": 14336,
                          "num_attention_heads": 32, "num_key_value_heads": 8})
    gemma = A.model_dims({"model_type": "gemma2", "hidden_size": 2304, "intermediate_size": 9216,
                          "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 256})
    assert W.q_pad_heads(llama) == 0 and W.q_pad_heads(gemma) == 8
    d = Dims(64, 16, 12, 4, 2, 64, 48, head_real=4)
    rng = np.random.default_rng(0)
    Q = np.zeros((16, 16))
    real = (np.arange(16) % 4) < 2
    Q[:, real] = rng.standard_normal((16, int(real.sum())))
    P = W.pad_q(Q, d, W.q_pad_heads(d))
    assert not P[:, real].any()                                   # K's real heads untouched
    np.testing.assert_array_equal(P[:, np.flatnonzero(real) + 2], Q[:, real])   # two head slots up


def test_every_window_starts_with_one_bos(monkeypatch):
    from perseus.decoder import hf
    monkeypatch.setattr(hf, "config", lambda: {"bos_token_id": 0})
    assert hf.with_bos([5, 6]) == [0, 5, 6] and hf.with_bos([0, 5, 6]) == [0, 5, 6] and hf.with_bos([]) == [0]


GRANITE = {**LLAMA, "model_type": "granite", "tie_word_embeddings": True, "embedding_multiplier": 12.0,
           "attention_multiplier": 0.0625, "residual_multiplier": 0.22, "logits_scaling": 16.0}


def test_granite_bos_prefix_matches_hf(tmp_path, monkeypatch):
    from perseus.models import granite
    monkeypatch.setattr(granite, "FIRST_TOKEN", None)       # the tiny vocabulary has no 203
    test_bos_prefix_matches_hf(tmp_path, GRANITE)


def test_granite_matches_hf(tmp_path):
    """The embedding, the folded block matrices and the LM head's tile, with exact functions between them, give the logits
    of `transformers` at every position; so does the prefill's plaintext head on the last hidden rows."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from perseus.decoder.prefill import plain_logits
    from perseus.decoder.prefix import PlainOps
    from perseus.impl.layout import decode_linear_output, encode_linear_input
    from perseus.impl.linear import linear
    from perseus.impl.rt import Rt
    c, cfgs, toks = GRANITE, _cfgs(GRANITE), [1, 5, 40, 7, 23, 60]
    store = _checkpoint(tmp_path, c)
    m = transformers.AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.float64, attn_implementation="eager").eval()
    with torch.no_grad():
        want = m(torch.tensor([toks])).logits[0].numpy()

    d = A.model_dims(c, N=1024)
    lw = W.LlamaWeights(store, cfgs, "", d, "cachemir_complex", cache_dir=str(tmp_path / "slots"))
    T, H, dh = len(toks), d.H, d.d_head
    norm = lambda x, descale: x / np.sqrt((x * x).mean(1, keepdims=True) + c["rms_norm_eps"]) / descale
    heads = lambda x: x.reshape(T, dh, H).transpose(2, 0, 1)            # head-interleaved columns -> (H, T, dh)
    turn = np.exp(1j * np.arange(T)[:, None] * m.model.rotary_emb.inv_freq.double().numpy())

    def rope(x):
        z = (x[..., :dh // 2] + 1j * x[..., dh // 2:]) * turn
        return np.concatenate([z.real, z.imag], -1)
    x = np.stack([lw.embedding(t) for t in toks])
    for b in range(c["num_hidden_layers"]):
        w, (ln1, ln2, _sm, act) = W.block_matrices(store, cfgs, b, d), cfgs.block(b)
        n = norm(x, ln1.descale)
        q, k, v = rope(heads(n @ w.Q)), rope(heads(n @ w.K)), heads(n @ w.V)
        s = np.where(np.tri(T, dtype=bool), q @ k.transpose(0, 2, 1) / np.sqrt(dh), -np.inf)
        p = np.exp(s - s.max(-1, keepdims=True))
        o = p / p.sum(-1, keepdims=True) @ v
        x = x + o.transpose(1, 2, 0).reshape(T, d.hid) @ w.O
        n = norm(x, ln2.descale)
        g = n @ w.Gate * act.xmax
        x = x + (g / (1 + np.exp(-g)) * (n @ w.Up)) @ w.Down

    rt, (tile,) = Rt(PlainOps(), d), lw.lm_tiles()
    got = [decode_linear_output(linear(rt, encode_linear_input(h, d.N, d.hid, d.hid), tile).real, d.N, d.hid, d.N)[:c["vocab_size"]]
           for h in norm(x, cfgs.ln_f.descale)]
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
    model = types.SimpleNamespace(w=lw, cfgs=cfgs, rt=rt, arch=lw.arch, post_logits=lambda lg: lg)
    np.testing.assert_allclose(plain_logits(model, x), want, rtol=1e-5, atol=1e-6)


def test_norm_of_a_band_with_a_massive_token():
    """Granite-3.3-8B's layers.3.ln1: the calibrated inverse square root, and the shallower one tune puts in its place, on a
    band of ratio 1.3e4."""
    from perseus.decoder.calibrate import fit_norm
    from perseus.decoder.tune import norm_depth, tune_norms
    from perseus.impl.ops import NumpyOps
    from perseus.impl.poly import eval_chebyshev, inv_sqrt_newton_d2
    a = types.SimpleNamespace(center_target=12.0, norm_absmax_margin=1.25, norm_safety=2.0, inv_y_max=3.0, norm_err=1e-5)
    ms = np.geomspace(1.706e-5, 0.056, 50)
    j = fit_norm(ms, np.array([9.6]), 0.0, a)           # absmax 9.6: centring scale 1
    assert j["cheb_hi"] / j["cheb_lo"] > 1.3e4

    def error(j):
        y = inv_sqrt_newton_d2(NumpyOps(), ms, eval_chebyshev(NumpyOps(), ms, j["cheb_coeffs"], j["cheb_lo"], j["cheb_hi"]),
                               j["cheb_nr_iters"], 1.0 / j["inv_out_scale"] ** 2)
        return np.abs(y * np.sqrt(ms) / j["inv_out_scale"] - 1).max()
    depth = lambda j: norm_depth(j["cheb_coeffs"], j["cheb_nr_iters"])
    before = depth(j)
    assert error(j) < 1.1e-5
    tune_norms({"norm": {"layers.3.ln1": j}})
    assert error(j) < 1.1e-5 and depth(j) < before


def test_first_token_of_a_family(monkeypatch):
    """The public first token is the config's BOS unless the family names one."""
    from perseus.decoder import hf
    for cfg, want in ((LLAMA, LLAMA["bos_token_id"]), (GRANITE, 203)):
        monkeypatch.setattr(hf, "config", lambda c=cfg: c)
        assert hf.with_bos([7]) == [want, 7] == hf.with_bos([want, 7])


def test_softmax_fit_of_a_layer_without_scores():
    """Scores all (nearly) 0, a layer whose query and key weights vanish: the fit exists and gives the mean over the keys."""
    import torch
    from perseus.decoder import ref
    from perseus.decoder.calibrate import fit_softmax_llama, softmax_knobs
    from perseus.impl.config import parse_softmax
    T, knobs = 64, softmax_knobs()
    knobs.decode_window = None
    rng = np.random.default_rng(0)
    rows, row_q = rng.normal(size=(256, T)) * 1e-28, rng.integers(1, T, 256)
    cfg = parse_softmax(fit_softmax_llama(rows, row_q, T, knobs, 1.5, 1e-3, kc_max=T))
    for kc in (2, 17, T):
        p = ref.softmax_ref(torch.zeros(1, kc, dtype=torch.float64), torch.ones(1, kc, dtype=torch.bool), cfg).numpy()[0]
        np.testing.assert_allclose(p, 1.0 / kc, rtol=5e-3)
