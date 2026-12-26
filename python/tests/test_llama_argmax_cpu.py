"""Llama's argmax over two packed pairs of LM-head tiles, the guess's over the first ids, and the embedding lookup of
their one-hots (decoder/argmax.py), on the numpy fake."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perseus.transformer import mirror as ref
from perseus.impl import head
from perseus.decoder import argmax
from perseus.impl import fake, layout
from perseus.impl.linear import EncodedLinear, linear, linear_sum
from perseus.impl.ops import FheOps
from perseus.impl.rt import Rt

VOCAB = 128256


def _rt(N=32768, hid=4096):
    fhe, inf = fake.make_fake(N=N, hid=hid, dim=hid, H=32, H_real=32, E=4 * hid, E_real=3 * hid, complex_payload=True)
    rt = Rt(FheOps(inf, fake.core, fhe.unit), layout.Dims.from_inf(inf))
    return rt, fhe


def _pairs(rt, logits):
    """The LM head's complex tiles of `logits`: slots past the vocabulary zero."""
    N, col = rt.dims.N, layout.cutmax_tile_col_of_slot(np.arange(rt.dims.N), rt.dims.hid, rt.dims.N)
    x = np.zeros(-(-len(logits) // (2 * N)) * 2 * N)
    x[:len(logits)] = logits
    t = x.reshape(-1, N)[:, col]
    return [fake.FakeCt(t[k] + 1j * t[k + 1], 28) for k in range(0, len(t), 2)]


def _logits(n, at, seed=3):
    """Llama-like rows: sd 2.5, the top about 9 sd up, one token 20 sd down."""
    x = np.random.default_rng(seed).standard_normal(n) * 2.5 - 1.0
    x[at], x[(at + 777) % n] = 21.0, -51.0
    return x


@pytest.mark.parametrize("at", [5, 40000, 70000, VOCAB - 1])      # one per real tile
def test_two_pairs_are_the_plaintext_cutmax(at):
    cfg, logits = argmax.config(), _logits(VOCAB, at)
    rt, fhe = _rt()
    z = argmax.onehot(rt, argmax.argmax(rt, _pairs(rt, logits), cfg, VOCAB), VOCAB)
    np.testing.assert_allclose(z, ref.cutmax_ref(logits, cfg), rtol=1e-6, atol=1e-9)
    assert int(np.argmax(z)) == at and z[at] > 0.99


def test_a_last_pair_without_a_second_tile_runs_real():
    """Three real tiles: the second ciphertext is real and the one-hot is the plaintext one."""
    n = 3 * 32768 - 100
    cfg, logits = argmax.config(), _logits(n, 2 * 32768 + 11)
    rt, _ = _rt()
    z = argmax.onehot(rt, argmax.argmax(rt, _pairs(rt, logits), cfg, n), n)
    np.testing.assert_allclose(z, ref.cutmax_ref(logits, cfg), rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("n", [32768, 16384])
def test_guess_argmax_is_the_plaintext_cutmax(n):
    """The guess's head is one real tile of n columns, each on 32768 / n lanes."""
    cfg, logits = argmax.config(n), _logits(n, n - 3)
    rt, _ = _rt()
    p = layout.cm_params(rt.dims.N, rt.dims.hid, n)
    x = np.repeat(logits[layout.interleave_idx(np.arange(rt.dims.N // p.tp), rt.dims.hid, n)], p.tp)
    z = argmax.argmax(rt, [fake.FakeCt(x.astype(complex), 28)], cfg, n, guess=True)
    z = argmax.onehot(rt, z, n, guess=True)
    np.testing.assert_allclose(z, ref.cutmax_ref(logits, cfg), rtol=1e-6, atol=1e-9)
    assert int(np.argmax(z)) == n - 3


def test_several_pairs_need_the_scaled_normalisers():
    cfg = SimpleNamespace(iters=[SimpleNamespace(newton=())])
    rt, _ = _rt(4096, 512)
    with pytest.raises(ValueError, match="several pairs"):
        head.cutmax_argmax_packed(rt, _pairs(rt, np.zeros(4 * 4096)), 4 * 4096, cfg)


def test_linear_sum_is_the_sum_of_linears():
    rt, _ = _rt(4096, 512)
    rng, N, hid = np.random.default_rng(0), 4096, 512
    ws = [EncodedLinear.encode(rng.standard_normal((N, hid)) + 1j * rng.standard_normal((N, hid)), N, N, hid)
          for _ in range(2)]
    xs = [fake.FakeCt(rng.standard_normal(N) + 1j * rng.standard_normal(N), 28) for _ in ws]
    want = sum(linear(rt, x, w).vec for x, w in zip(xs, ws))
    np.testing.assert_allclose(linear_sum(rt, xs, ws).vec, want, atol=1e-9 * np.abs(want).max())
    with pytest.raises(ValueError, match="linear_sum"):
        linear_sum(rt, xs, [ws[0], EncodedLinear.encode(np.ones((hid, hid)), N, hid, hid)])


@pytest.mark.parametrize("guess", [None, 4096, 2048])
def test_lookup_returns_the_tokens_embedding(guess):
    """The one-hot of token t in the logits' layout, through embed_tiles and lookup: E[t] on lane 0, zeros elsewhere."""
    rt, _ = _rt(4096, 512)
    d, vocab, t = rt.dims, 4 * 4096 - 300, (3 * 4096 + 17 if guess is None else guess - 5)
    E = np.random.default_rng(1).standard_normal((vocab, d.dim))
    lw = SimpleNamespace(
        dims=d, cfgs=None, store=SimpleNamespace(tensor=lambda _: E, config={"vocab_size": vocab}),
        arch=SimpleNamespace(embed_scale=1.0), attach_coeffs=lambda lin, _name: lin,
        _linear=lambda _name, W, a, b, outputpack=False: EncodedLinear.encode(W(), d.N, a, b, outputpack=outputpack))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(argmax, "rotation_of", lambda *_: None)
        tiles = argmax.embed_tiles(lw, guess)
    z = np.zeros(guess or vocab)
    z[t] = 1.0
    if guess is None:
        cts = _pairs(rt, z)
    else:
        col = layout.interleave_idx(np.arange(guess), d.hid, guess)
        x = np.zeros(d.N, dtype=complex)
        x[::d.N // guess] = z[col]
        cts = [fake.FakeCt(x, 28)]
    e = argmax.lookup(rt, cts, tiles)
    np.testing.assert_allclose(argmax.features(rt, e), E[t], atol=1e-9)
    np.testing.assert_allclose(np.real(e.vec), layout.lane_vec(E[t], d.N, d.t), atol=1e-9)


@pytest.mark.parametrize("tok", [3, 2 * 4096 + 9, 4 * 4096 - 301])
def test_the_models_loop_feeds_the_chosen_token_back(tok, monkeypatch):
    """LlamaModel's hooks: logits -> argmax_encrypted -> feedback is the input encode_input builds for that token."""
    # a schedule fits one vocabulary size: the 16384-id one here, not the 128256-id default
    from perseus.decoder.model import LlamaModel
    from perseus.impl.driver import ImplModel
    fhe, inf = fake.make_fake(N=4096, hid=512, dim=512, H=8, H_real=8, E=2048, E_real=1536, complex_payload=True)
    vocab = 4 * 4096 - 300
    E = np.random.default_rng(1).standard_normal((vocab, 512))
    m = LlamaModel.__new__(LlamaModel)
    ImplModel.__init__(m, inf, core=fake.core, unit=fhe.unit)
    d = m.rt.dims
    m.w = SimpleNamespace(
        dims=d, cfgs=None, store=SimpleNamespace(tensor=lambda _: E, config={"vocab_size": vocab}),
        arch=SimpleNamespace(embed_scale=1.0), attach_coeffs=lambda lin, _name: lin, embedding=lambda t: E[int(t)],
        _linear=lambda _name, W, a, b, outputpack=False: EncodedLinear.encode(W(), d.N, a, b, outputpack=outputpack))
    m.cfgs, m.vocab, m.n_layers, m._em, m._stream = SimpleNamespace(cutmax=argmax.config(16384)), vocab, 2, None, False
    monkeypatch.setattr(argmax, "rotation_of", lambda *_: None)
    z = m.argmax_encrypted(_pairs(m.rt, _logits(vocab, tok)), 7)
    zdec = m.decode_z(z)
    assert int(np.argmax(zdec)) == tok and zdec[tok] > 0.99
    x = m.feedback(z, 8)
    want = m.encode_input(tok)
    np.testing.assert_allclose(np.real(x.vec), np.real(want.vec), atol=2e-2)
    assert int(argmax_nearest(E, argmax.features(m.rt, x))) == tok


def argmax_nearest(E, e):
    return np.argmin(((E - e) ** 2).sum(1))
