"""SANA's earlier names (perseus.examples.sana.*) called the earlier way give what the new code gives."""
import warnings

import numpy as np
import pytest

warnings.simplefilter("ignore", DeprecationWarning)

from perseus.dit import cross_attention, depthwise, fits, hidden, linear, linear_attention as LA  # noqa: E402
from perseus.dit import nonlinear, packed, softmax, text_rows  # noqa: E402
from perseus.examples.sana import block as B, fit, fold, impl, kernels as KN, layout as L, model as M  # noqa: E402
from perseus.examples.sana import mirror_run, nl as NL, planned, text as TX  # noqa: E402

rng = np.random.default_rng(0)
W_ROWS = 1152


def cts(n, scale=0.3):
    return [scale * (rng.standard_normal(L.N) + 1j * rng.standard_normal(L.N)) for _ in range(n)]


def flat(x):
    if isinstance(x, np.ndarray):
        return [x]
    return [v for y in (x.flat() if hasattr(x, "flat") else x) for v in flat(y)]


def same(a, b):
    a, b = flat(a), flat(b)
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


class ExactNL:
    """A caller's exact maps with the earlier hooks: `room` required."""
    rooms = ()

    def relu_u(self, rt, u, site, room):
        self.rooms += (room,)
        return np.maximum(0.5 * u.real, 0).astype(complex)

    def relu_u2(self, rt, ua, ub, site, room, mul=None, tail=0):
        a, b = self.relu_u(rt, ua, site, room), self.relu_u(rt, ub, site, room)
        return (a, b) if mul is None else (a * mul[0], b * mul[1])

    def silu_u2(self, rt, x, site, room, mul=None, out_scale=1.0):
        self.rooms += (room,)
        a, b = (2 * out_scale * v / (1 + np.exp(-v)) for v in (x.real, x.imag))
        return (a, b) if mul is None else (a * mul[0], b * mul[1])

    def inv_sqrt(self, rt, z, site):
        return (1 / np.sqrt(np.abs(z.real) + 1e-9)).astype(complex)

    def recip(self, rt, d, site, dscale=1.0):
        return (1 / np.where(d.real == 0, 1, d.real)).astype(complex)

    def exp(self, rt, x, site, folded=False, prescaled=False):
        return np.exp(x.real).astype(complex)

    def exp_need(self, rt, x, site):
        return x

    def recip_cost(self, site):
        return None

    def sm_rounds(self, site):
        return 1

    def la_sigma(self, site):
        return 1.0

    stat_scale = la_sigma


class NewNL(ExactNL):
    """The same maps with today's hooks."""

    def relu_u(self, rt, u, site):
        return super().relu_u(rt, u, site, 0)

    def relu_u2(self, rt, ua, ub, site, mul=None, tail=0):
        a, b = self.relu_u(rt, ua, site), self.relu_u(rt, ub, site)
        return (a, b) if mul is None else (a * mul[0], b * mul[1])

    def silu_u2(self, rt, x, site, mul=None, out_scale=1.0):
        return super().silu_u2(rt, x, site, 0, mul, out_scale)


def test_layout_and_kernels():
    rt = mirror_run.mirror_rt()
    assert isinstance(L.GRID, int) and L.VALID.sum() == L.IMG ** 2 and KN.D_REAL == W_ROWS
    X, w, b = [cts(2) for _ in range(L.G)], rng.standard_normal((900, 3, 3)), rng.standard_normal(900)
    same(KN.depthwise3x3(rt, X, w, b, "d"), depthwise.depthwise3x3(rt, L.IMAGE, X, w, b, "d"))
    assert KN.dw_rotations() == depthwise.rotations(L.IMAGE)
    r = [x.real for x in cts(3)]
    same([KN.head_total(rt, r[0], "h", 0.5)], [packed.head_total(rt, r[0], KN.DH, "h", 0.5)])
    iw = np.r_[rng.uniform(1, 2, W_ROWS), np.zeros(1536 - W_ROWS)]
    same([KN.token_stat(rt, r, iw, "s", [0, 0, 128])], [packed.token_stat(rt, r, iw, W_ROWS, "s", [0, 0, 128])])
    Q, K, V = ([cts(3) for _ in range(L.G)] for _ in range(3))
    wk, old = rng.uniform(1, 2, W_ROWS), ExactNL()
    same(KN.linear_attention(rt, Q, K, V, wk, old, "la", 1e-9),
         LA.linear_attention(rt, L.IMAGE, *map(hidden.Rows, (Q, K, V)), wk, NewNL(), "la", 1e-9))
    assert set(old.rooms) == {10}


@pytest.mark.parametrize("lanes", [64, 16])
def test_softmax(lanes):
    rt, J, nch = mirror_run.mirror_rt(), 8, L.N // lanes
    valid = np.repeat((np.arange(nch) % J < 5).astype(float), lanes)
    a, b = (0.1 * x.real for x in cts(2))

    def ref(s):                                             # one squaring round: softmax(2 s)
        e = (np.exp(2 * s) * valid).reshape(-1, J, lanes)
        return (e / e.sum(1, keepdims=True)).reshape(-1)
    pair = KN.softmax_pair(rt, a, b, valid, J, ExactNL(), "sm", lanes)
    for got, s in zip((KN.softmax_masked(rt, a, valid, J, ExactNL(), "sm", lanes=lanes), *pair), (a, a, b)):
        np.testing.assert_allclose(got, ref(s), atol=1e-12)
    if lanes == L.LANES:
        same(pair, softmax.softmax_pair(rt, a, b, valid, J, NewNL(), "sm"))


def test_fold():
    rt = mirror_run.mirror_rt()
    X = fold.FH.from_flat(fold.fold_vals([cts(3) for _ in range(L.G)]))
    assert type(X.map(np.conj)) is type(X.add(rt.ops, X)) is fold.FH and len(X.rem) == fold.NF
    same(fold.fold_vals(fold.unfold_vals(X.flat())), X)
    blocks = [[a, b, c * fold.sub_mask(g % fold.FOLD_PAIRS)] for g, (a, b, c) in enumerate(cts(3) for _ in range(L.G))]
    Y = fold.from_blocks(rt.ops, blocks)
    same(Y.rem[0], sum(blocks[g][2] for g in fold.group(0)))
    r = np.exp2(rng.integers(0, 3, W_ROWS))
    same(fold.unscale(rt, X, r, "u"), hidden.Folded(X.rows, X.rem).unscale(rt, r, "u"))


def _weights():
    """Random tensors for block 0, by the checkpoint's names."""
    import torch
    class Weights(dict):
        def __missing__(self, name):
            leaf = name.split(".", 2)[2]
            shape = {"attn2.to_k.weight": (W_ROWS, W_ROWS), "attn2.to_v.weight": (W_ROWS, W_ROWS)}.get(leaf, (W_ROWS,))
            self[name] = torch.as_tensor(rng.standard_normal(shape) / shape[0] ** 0.5)
            return self[name]
    return Weights()


def test_text_keys_agree_with_text_kv():
    """The mirror's exact keys and the encrypted path's, on the same rows."""
    rt, W, n = mirror_run.mirror_rt(), _weights(), 3
    txt = rng.standard_normal((n + 1, W_ROWS))
    T = np.zeros((2 * L.LANES, W_ROWS))
    T[:n] = txt[1:]
    nl = type("NL", (ExactNL,), {"inv_sqrt": lambda s, rt, z, site: (1 / np.sqrt(z.real + 1e-5)).astype(complex)})()
    Kb, Vb = impl.text_kv(rt, L.encode(T, 3)[0], W, 0, nl, lambda rt, X, lin, lanes: M.dense_lin(rt, X, lin), n,
                          *impl.bos_rows(W, 0, txt[0]))
    Kt, Vt = M.text_keys(W, 0, txt, np.array([False] + [True] * n))
    val = lambda x: x.v if isinstance(x, cross_attention.Pt) else x         # noqa: E731
    for got, want in ((Vb, Vt), (Kb, Kt)):
        for g, w in zip(got, want):
            for x, y in zip(g, w):
                np.testing.assert_allclose(val(x).real, val(y).real, atol=1e-4)


def test_fit_takes_both_calls(monkeypatch):
    """Both calls reach the new fits (slow: recorded here) with the same arguments."""
    monkeypatch.setattr(fits, "fit_inv_sqrt", lambda lo, hi, align=False, target=1e-6, safety=2.0:
                        (lo, hi, align, target, safety))
    monkeypatch.setattr(fits, "fit_ln", lambda lo, hi, absmax, align=False, target=1e-6, safety=2.0, margin=1.5:
                        (lo, hi, absmax, align, target, safety, margin))
    f, g = fit.fit_inv_sqrt, fit.fit_ln
    assert f(1, 2, 3.0, 1e-4, 1.5) == f(1, 2, False, 1e-4, 1.5) == f(1, 2, target=1e-4, safety=1.5) \
        == f(1, 2, absmax_hint=None, target=1e-4, safety=1.5) == (1, 2, False, 1e-4, 1.5)
    assert f(1, 2, True) == f(1, 2, align=True) == f(1, 2, None, align=True) == (1, 2, True, 1e-6, 2.0)
    assert g(1, 2, 3, 1e-4, 1.6, 1.1) == g(1, 2, 3, False, 1e-4, 1.6, 1.1) == g(1, 2, 3, 1e-4, margin=1.1, safety=1.6) \
        == (1, 2, 3, False, 1e-4, 1.6, 1.1)
    assert g(1, 2, 3, True) == g(1, 2, absmax=3, align=True) == (1, 2, 3, True, 1e-6, 2.0, 1.5)
    monkeypatch.setattr(fit, "DEG_ALIGN", True)
    assert f(1, 2, None)[2] and g(1, 2, 3)[3] and not f(1, 2, False)[2] and not g(1, 2, 3, False)[3]


def test_nl_and_pcmms_take_the_earlier_arguments():
    rt = mirror_run.mirror_rt()
    from perseus.examples.sana import hf
    import json
    cfg = json.load(open(hf.data(hf.CONFIGS)))
    old, new = NL.PolyNL(cfg), nonlinear.PolyNL(cfg)
    u = np.tanh(cts(1)[0].real)
    same([old.relu_u(rt, u, "b0.la.q", 10)], [new.relu_u(rt, u, "b0.la.q")])
    same(old.silu_u2(rt, u + 0.5j * u, "b0.ff.act1", 5, (u, u), 0.5),
         new.silu_u2(rt, u + 0.5j * u, "b0.ff.act1", (u, u), 0.5))
    p = cfg["exp"]["b0.xa.sm.exp"]
    np.testing.assert_allclose(old.exp(rt, u, "b0.xa.sm.exp", True),
                               new.exp(rt, (u * (p["b"] - p["a"]) + p["a"] + p["b"]) / 2, "b0.xa.sm.exp"), rtol=1e-9)
    lin = impl.Pcmms(64)
    assert isinstance(lin, linear.Pcmms) and lin.t == 64
    X = [[object()]]
    seen = []
    lin._run = lambda rt, row, p, b, lanes, nch, prepped=False: seen.append((row, lanes)) or cts(3)
    lin.get = lambda lin: None
    w = M.Lin("t", np.zeros((512, 1536)), np.zeros(1536), 1.0)
    assert not isinstance(lin(rt, X, w, (5, 0), False), hidden.Rows) and seen == [(X[0], (5, 0))]
    assert isinstance(lin(rt, X, w, hidden=True), (hidden.Rows, fold.FH)) or linear.FOLD


def test_text_takes_both_calls():
    rt, n = mirror_run.mirror_rt(), 4
    T = TX.encode(rng.standard_normal((n, W_ROWS)), 1)
    out = TX.to_sana(rt, T, n)
    same(out, text_rows.to_image_lanes(rt, T, n, W_ROWS))
    np.testing.assert_allclose(TX.decode_sana(out, n, W_ROWS), TX.decode(T, n, W_ROWS), atol=1e-12)
    X, r = TX.encode(rng.standard_normal((n, 2304)), TX.HB), np.exp2(rng.integers(0, 3, 2304))
    seen = []
    stage, TX.caption_stage = TX.caption_stage, lambda rt, X, *a, **kw: seen.append((X, a, kw))
    try:
        TX.caption(rt, X, r, 1, 2, n, 3, 4)
        TX.caption(rt, X, 1, 2, n, 3, lin=4)
        TX.caption(rt, X, r=None, Wg=1, Ws=2, n_tok=n, nl=3, lin=4)
    finally:
        TX.caption_stage = stage
    np.testing.assert_allclose(TX.decode(seen[0][0], n, 2304), TX.decode(X, n, 2304) * r, atol=1e-12)
    assert seen[0][1] == (1, 2, n, 3, 4) and seen[1][1:] == ((1, 2, n, 3), {"lin": 4}) and seen[1][0] is seen[2][0] is X
    assert seen[2][2] == dict(Wg=1, Ws=2, n_tok=n, nl=3, lin=4)


def test_blocks_adapt_the_caller(monkeypatch):
    """model.block / fold.block hand the new block its tensors, linears and hooks, and give back the earlier types."""
    from perseus.compat import sana, sana_fold
    w = type("Lin", (), {"n_out": 6})()

    def new_block(rt, X, bw, Kb, Vb, nl, lin, b):
        a, _ = lin(rt, X, w, hidden=True)
        assert lin.in_div(w) == 1.0 and nl.silu_u2(rt, np.zeros(1, complex), "s")[0] == 0
        return X.add(rt.ops, a)
    monkeypatch.setattr(sana, "_block", new_block)
    monkeypatch.setattr(sana_fold, "_block", new_block)
    rt, nl, X = mirror_run.mirror_rt(), ExactNL(), [cts(3) for _ in range(L.G)]
    out = M.block(rt, X, None, None, None, nl, lambda rt, X, lin: [list(r) + list(r) for r in X], 0)
    same(out, [[2 * x for x in r] for r in X])
    F = fold.FH.from_flat(cts(fold.FH.n_cts()))
    out = fold.block(rt, F, None, None, None, nl, lambda rt, X, lin, fold_out=False: [X, X] if fold_out else None, 0)
    assert type(out) is fold.FH and nl.rooms == (11, 11)
    same(out, F.map(lambda x: 2 * x))
    assert B.block is not M.block and planned.SanaPlannedPrefill is not None
