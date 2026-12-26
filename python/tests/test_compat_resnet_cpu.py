"""The earlier ResNet names (perseus/compat/resnet.py, resnet18.py, resnet_driver.py) on random weights: the networks'
logits against the float ones, the earlier arguments, attributes and driver classes."""
import importlib

import numpy as np
import pytest
import torch

from perseus.compat.resnet18 import GROUPS
from perseus.convnet import models, weights
from perseus.impl.ops import NumpyOps

SERIES = [0.2, 0.5, 0.3, 0.0, 0.05]


def old(module):
    return importlib.import_module("perseus.examples." + module)


def random_state(name, classes, sparse=False):
    """`sparse`: few channels read few others, so a conv has few diagonals."""
    arch, rng, sd = models.arch_of(models.checkpoints()[name].config), np.random.default_rng(0), {}

    def conv(key, bn, ci, c, k):
        sd[key + ".weight"] = rng.standard_normal((c, ci, k, k)) / np.sqrt(ci * k * k)
        if sparse and ci > 3:
            near = (np.arange(c)[:, None] - np.arange(ci)) % min(c, ci) == 0
            sd[key + ".weight"] *= (k if ci > c / 2 else 2 * k) * near[:, :, None, None]
        sd.update({f"{bn}.{n}": rng.uniform(0.5, 1.5, c) for n in ("weight", "bias", "running_mean", "running_var")})
    c = arch.stem.channels
    conv("conv1", "bn1", 3, c, arch.stem.kernel)
    for b in arch.blocks:
        co = b.convs[0].channels
        conv(b.name + ".conv1", b.name + ".bn1", c, co, 3)
        conv(b.name + ".conv2", b.name + ".bn2", co, co, 3)
        if b.shortcut:
            conv(b.name + ".downsample.0", b.name + ".downsample.1", c, co, 1)
        c = co
    # other classes than the checkpoint's, a tensor of no layer: both were accepted
    fc = {"fc.weight": rng.standard_normal((classes, c)), "fc.bias": rng.standard_normal(classes)}
    return {**sd, **fc, "extra": np.ones(1)}, arch


@pytest.fixture(scope="module")
def r20():
    sd, arch = random_state("resnet20", 12, sparse=True)
    shapes = arch.shapes()
    lp = {"sites": {s: {"B": [40.0] * shapes[s][0], "cheb": SERIES, "shift": [0.1] * shapes[s][0]} for s in arch.sites}}
    return sd, lp, np.random.default_rng(1).standard_normal((16, 3, 32, 32))


@pytest.fixture(scope="module")
def r18():
    sd, arch = random_state("resnet18", 5, sparse=True)
    return sd, arch, np.random.default_rng(1).standard_normal((2, 3, 224, 224))


def run(m, x):
    y = m.logits(m.forward(NumpyOps(), m.encode(x)))
    assert np.isfinite(y).all()
    return y


def test_resnet20_networks(r20):
    sd, lp, x = r20
    W, E = old("resnet.weights"), old("resnet.even_relu")
    exact, approx = W.reference(sd, x), W.reference(sd, x, E.lp_reference(lp))
    kw = {"scales": E.lp_scales(lp), "lp": lp}
    B = {s: 1.0 + i for i, s in enumerate(lp["sites"])}
    m = old("resnet.model").ResNet20(sd, scales=B, refresh=True, conv_m=1)
    np.testing.assert_allclose(run(m, x[0]), exact[0], atol=1e-9)
    assert [s for s, _f in m.stages()] == ["stem"] + [b[0] for b in m.blocks] + ["head"] and len(m.specs()) == 22
    mux = old("resnet.mux").ResNet20Mux
    np.testing.assert_allclose(run(mux(sd), x[1]), exact[1], atol=1e-9)
    m = mux(sd, E.lp_act(lp), **kw)
    np.testing.assert_allclose(run(m, x[1]), approx[1], atol=1e-9)
    assert (m.O, len(m.maps()), m.shift["stem"].shape, set(m.one.values())) == (12, 22, (m.slots,), {0.5, 1.0})
    m = old("resnet.batch").ResNet20Batch(sd, E.lp_act(lp), **kw)
    np.testing.assert_allclose(run(m, x), approx, atol=1e-9)
    assert len(m.encode(imgs=x)) == 4 and m.batch == 16 and [n for _m, n in m.maps()][:3] == [4, 4, 4]
    assert sorted(m.geoms) == [1, 2, 4]


def test_a_hook_of_the_callers(r20):
    """An activation function gets the keywords it got before, and may be replaced on the network."""
    sd, _lp, x = r20
    seen = []

    def act(ops, xs, site, gain=1.0):       # the batch layout gave no geometry
        seen.append(site)
        return [gain * v.real for v in xs]
    m = old("resnet.batch").ResNet20Batch(sd, act)
    y = run(m, x)
    assert len(seen) == 4 * 7 + 2 * 6 + 6 and m.act is act
    m.act = lambda ops, xs, site, gain=1.0: [2.0 * v for v in act(ops, xs, site, gain)]
    assert np.abs(run(m, x) - y).max() > 1e-3


def test_argmax_stage(r20):
    sd, _lp, x = r20
    m = old("resnet.model").ResNet20({**sd, "fc.weight": sd["fc.weight"][:10], "fc.bias": 3.0 * np.arange(10)},
                                     one_stage=True, argmax=True, argmax_scale=1 / 256)
    y = m.forward(NumpyOps(), m.encode(x[0]))
    np.testing.assert_allclose(m.onehot(y), np.eye(10)[m.logits(y).argmax()], atol=0.02)


def test_resnet18_network(r18):
    sd, arch, x = r18
    W, M, L = old("resnet18.weights"), old("resnet18.model"), old("resnet18.lowdepth")
    shapes, ladder = arch.shapes(), [{"cheb": [0.0, 1.2], "h": 1.0}]
    lp = {"pool": "own", "hold": ["layer1"], "mp": {"B": [50.0] * 64, "stages": ladder, "shift": {"mp.5": [0.2] * 64}},
          "sites": {s: {"B": [40.0] * shapes[s][0], "cheb": SERIES, "shift": [0.1] * shapes[s][0]} for s in arch.sites}}
    sim, dead = L.Act(lp), [3, 5, 8, 13, 21, 34, 55, 60]
    ref = W.reference(sd, x[:1], sim, sim.mx, dead=dead)[0]
    assert sim.over > 0
    m = M.ResNet18(sd, M.lp_act(lp), scales={k: v["B"] for k, v in lp["sites"].items()}, lp=lp, fold=True, dead=dead,
                   pool_late=True, stream=("layer4",))
    np.testing.assert_allclose(run(m, x[0]), ref, atol=1e-8)
    assert len(m.block_stage(NumpyOps(), m.stem_stage(NumpyOps(), m.encode(x[0])), bi=0)) == 4
    assert (m.n_ph, m.k_pool, m.k_late, m.stem_double, m.hold, m.n_cls) == (7, 1.0, 1.25, False, ("layer1",), 5)
    assert m.bank is not None and [n for n, *ms, _g in m.blocks if ms[0].bank is not None] == ["layer4.0", "layer4.1"]
    assert len(m.maps()) == 22 and set(m.stats()) >= {"stem", "layer2.0.sc", "head.fc"} and m.g_out.C == 512


def test_resnet18_weights(r18):
    sd, _arch, x = r18
    W, L, M = old("resnet18.weights"), old("resnet18.lowdepth"), old("resnet18.model")
    seen = {}
    y = W.reference(sd, x, collect=lambda s, t: seen.setdefault(s, float(t.abs().max())))
    net = L.Net(*W.blocks(sd))
    np.testing.assert_array_equal(L.logits(net, torch.from_numpy(x)), y)
    assert list(seen)[:2] == ["stem.y", "mp.0"] and len(seen) == 1 + 6 + 17
    ph = W.maxpool_parts(torch.from_numpy(x))
    assert torch.equal(ph[1](ph[0][0, 1])[..., 1:], ph[0][0, 1][..., :-1])
    t = torch.from_numpy(x)
    want = torch.nn.functional.max_pool2d(t, 3, 2, 1).clamp_min(0)
    assert torch.equal(L.pool(t, L.exact_mx).clamp_min(0), want)
    assert M.s2d4(x[0])[16 + 4 * 2 + 3, 5, 6] == x[0, 1, 22, 27]


def test_first_arguments(r20, r18):
    """site_max, scales and calibrate_orig: the state dict or the maxima first, as before, or the description."""
    C20, C18, L = old("resnet.calibrate"), old("resnet18.calibrate"), old("resnet18.lowdepth")
    sd, arch, x = r18
    small = {k: v for k, v in r20[0].items() if k != "extra"} | {k: r20[0][k][:10] for k in ("fc.weight", "fc.bias")}
    net = old("resnet.weights").network(small)
    x20 = r20[2]
    want = C20.site_max(net, x20)
    assert want == C20.site_max(net=net, x=x20) == C20.site_max(small, x20) == C20.site_max(sd=small, x=x20)
    B18 = old("resnet18.weights").blocks(sd)
    layers = [weights.Layer(b.name, b.stride, b.convs, b.strides, b.shortcut, b.sites) for b in B18[1]]
    new = weights.Weights(arch, B18[0], layers, B18[2])
    assert C18.site_max(sd, x) == C18.site_max(new, x, batch=50)
    lmax, X = [], torch.from_numpy(x)
    amax = L.site_amax(L.Net(*B18), X, lmax=lmax)
    for pool in ("max", "own"):
        a, b = L.scales(amax, 1.5, pool=pool), L.scales(arch, amax, 1.5, pool=pool)
        assert all(np.array_equal(a[0][k], b[0][k]) for k in amax) and np.array_equal(a[1], b[1])
    kw = {"r2": 7, "r1": 7, "mp_degs": (7,), "mp_eps": 0.1, "X": X, "dtype": torch.float64,
          "log": lambda m: None}
    a, b = L.calibrate_orig(sd, **kw), L.calibrate_orig(new, **kw)
    for s, v in a["sites"].items():
        assert v["cheb"] == b["sites"][s]["cheb"] and v["B"] == b["sites"][s]["B"]
        np.testing.assert_allclose(v["shift"], b["sites"][s]["shift"], atol=1e-10)
    assert a["guard"]["max_abs_logit"] == pytest.approx(lmax[0], rel=1e-5) and sorted(a["mp"]["shift"]) == GROUPS[0][:6]


def test_driver_classes(monkeypatch):
    from types import SimpleNamespace

    from perseus.convnet import driver
    I20, I18 = old("resnet.impl"), old("resnet18.impl")
    assert I20.ResnetImpl is I18.ResnetImpl is driver.ResnetImpl and issubclass(I18.Resnet18Planned, I20.ResnetPlanned)
    run = object.__new__(I18.Resnet18Planned)
    run.model = SimpleNamespace(net=SimpleNamespace(onehot=lambda v: v[0] + 1, bank=None))
    monkeypatch.setenv("R18_TAG_CACHE", "tags.npz")
    monkeypatch.setattr(run, "decrypt", lambda regs: [np.array([2 + 1j])], raising=False)
    assert run.onehot(None) == 3.0 and run.tag_cache == "tags.npz" and run.session_kw() == {}
    seen = {}
    monkeypatch.setattr(driver.ResnetImpl, "__init__", lambda self, inf, net, **kw: seen.update(kw))
    monkeypatch.setattr(I18.Resnet18Impl, "input_level", 48)
    I18.Resnet18Impl(None, None)
    assert seen == {"input_level": 48}


def test_guard():
    lg = np.array([[1.0, 2.0], [50.0, 0.0], [np.nan, 1.0]])
    guarded = old("resnet18.run").guarded
    assert guarded(lg, 10.0).tolist() == [1, -1, -1] and guarded(lg[:2], None).tolist() == [1, 0]
