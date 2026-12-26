"""The residual network framework (perseus.convnet) on random weights, against torch: descriptions, the folded convs, the
encrypted forward on the plaintext mirror, ranges and calibration."""
import numpy as np
import pytest
import torch

from perseus.convnet import activation, check, fit, layouts, models, ranges, scales, weights
from perseus.convnet.arch import Arch, Conv, Stage
from perseus.convnet.calibrate import Settings, calibrate
from perseus.convnet.network import Network
from perseus.impl.ops import NumpyOps

SMALL = Arch("cifar_resnet", 8, Conv(4, 3, 1), (Stage(2, 4, 1), Stage(1, 8, 2)), 3)
BOTTLENECK = Arch("resnet", 8, Conv(4, 3, 1), (Stage(1, 2, 1), Stage(2, 4, 2)), 3, block="bottleneck", stride_at=1)


def random_state(arch, seed=0):
    rng, sd, c_in = np.random.default_rng(seed), {}, arch.stem.channels

    def conv(name, bn, ci, c, k):
        sd[name + ".weight"] = rng.standard_normal((c, ci, k, k)) / np.sqrt(ci * k * k)
        sd.update({f"{bn}.weight": rng.uniform(0.5, 1.5, c), f"{bn}.bias": rng.standard_normal(c) / 4,
                   f"{bn}.running_mean": rng.standard_normal(c) / 4, f"{bn}.running_var": rng.uniform(0.5, 1.5, c)})
    conv("conv1", "bn1", arch.colours, c_in, arch.stem.kernel)
    for b in arch.blocks:
        c = c_in
        for j, v in enumerate(b.convs, 1):
            conv(f"{b.name}.conv{j}", f"{b.name}.bn{j}", c, v.channels, v.kernel)
            c = v.channels
        if b.shortcut:
            conv(b.name + ".downsample.0", b.name + ".downsample.1", c_in, c, 1)
        c_in = c
    sd["fc.weight"], sd["fc.bias"] = rng.standard_normal((arch.classes, c_in)), rng.standard_normal(arch.classes)
    return sd


def test_shipped_descriptions():
    ck = models.checkpoints()
    a = models.arch_of(ck["resnet20"].config)
    assert len(a.sites) == 19 and a.shapes()["layer3.2.a2"] == (64, 8, 4) and layouts.proposed(a) == "gapped"
    b = models.arch_of(ck["resnet18"].config)
    assert len(b.sites) == 17 and b.shapes()["stem"] == (64, 56, 1) and b.shapes()["layer4.1.a2"] == (512, 7, 8)
    assert layouts.proposed(b) == "paired"
    assert b.ties() == [["stem", "layer1.0.a2", "layer1.1.a2"]] + [[f"layer{k}.0.a2", f"layer{k}.1.a2"] for k in (2, 3, 4)]
    with pytest.raises(ValueError, match="vit"):
        models.arch_of({"model_type": "vit"})


@pytest.mark.parametrize("name", ["resnet18", "resnet34", "resnet50"])
def test_descriptions_match_hugging_face(name):
    """Every tensor of Hugging Face's model, renamed, has its place and shape in the description, and the float forward is
    the model's."""
    tr = pytest.importorskip("transformers")
    cfg = {**models.resnet.TORCHVISION[name], "image_size": 64}
    hf = tr.ResNetForImageClassification(tr.ResNetConfig(**{k: v for k, v in cfg.items() if k != "image_size"}, num_labels=7)).eval().double()
    arch = models.arch_of({**hf.config.to_dict(), "image_size": 64})
    net = weights.load({k: v.numpy() for k, v in hf.state_dict().items()}, arch)
    x = np.random.default_rng(0).standard_normal((2, 3, 64, 64))
    with torch.no_grad():
        want = hf(torch.from_numpy(x)).logits.numpy()
    np.testing.assert_allclose(weights.reference(net, x), want, atol=1e-9)


def test_load_refuses_what_the_description_misses():
    sd = random_state(SMALL)
    with pytest.raises(ValueError, match="no place for: extra"):
        weights.load({**sd, "extra": np.zeros(1)}, SMALL)
    sd["layer2.0.conv1.weight"] = sd["layer2.0.conv1.weight"][:, :1]
    with pytest.raises(ValueError, match="layer2.0.conv1.weight"):
        weights.load(sd, SMALL)


def test_carry_ties_the_identities():
    net = weights.load(random_state(SMALL), SMALL)
    prof = np.array([1.0, 2.0, 3.0, 4.0])
    B = {"stem": prof, "layer1.0.a2": 2 * prof, "layer1.1.a2": 5 * prof, "layer2.0.a2": np.arange(1.0, 9.0)}
    at, gain = scales.carry(net.blocks, B, half=2.0)
    np.testing.assert_allclose(at["stem"], 4 * prof)            # carried as the next output, halved with it
    assert gain == pytest.approx({"stem": 0.25, "layer1.0.a2": 0.2, "layer1.1.a2": 1.0, "layer2.0.a2": 1.0})
    with pytest.raises(ValueError, match="layer1.0.a2"):
        scales.carry(net.blocks, {**B, "layer1.1.a2": prof[::-1]})


@pytest.mark.parametrize("arch", [SMALL, BOTTLENECK], ids=["basic", "bottleneck"])
@pytest.mark.parametrize("scaled", [False, True])
def test_network_matches_the_float_one(arch, scaled):
    """The encrypted op stream on plain slots: exact, with scales a channel tied over the identities or without."""
    net = weights.load(random_state(arch), arch)
    rng, B = np.random.default_rng(1), {}
    if scaled:
        C = {s: v[0] for s, v in arch.shapes().items()}
        for tie in arch.ties():
            prof = rng.uniform(1, 4, C[tie[0]])
            B.update({s: rng.uniform(1, 8) * prof for s in tie})
        B.update({s: rng.uniform(1, 8, C[s]) for s in arch.sites if s not in B})
    x = rng.standard_normal((2, 3, 8, 8))
    ref = weights.reference(net, x)
    for one_stage in (True, False):
        n = Network(net, activation.Exact(B), layouts.layout(arch, {"baby_steps": 1}), one_stage=one_stage)
        assert len(n.stages()) == (1 if one_stage else len(net.blocks) + 2)
        for i in range(2):
            np.testing.assert_allclose(n.logits(n.forward(NumpyOps(), n.encode(x[i]))), ref[i], atol=1e-9)


def images(arch, seed=3, batch=16):
    """A training set: rows start .. start + n, always the same."""
    def get(start, n):
        for i in range(start, start + n, batch):
            k = min(batch, start + n - i)
            yield torch.stack([torch.from_numpy(np.random.default_rng((seed, j)).standard_normal((3, arch.size, arch.size)))
                               for j in range(i, i + k)]).float()
    return get


FEW = dict(degree=14, scale_images=48, check_images=32, fresh_images=32, fit_images=48)


def test_calibrate_widens_until_nothing_leaves_a_range():
    net = weights.load(random_state(SMALL), SMALL).to(torch.float32)
    log = []
    doc, ok = calibrate(net, images(SMALL), Settings(margin=0.6, rounds=20, **FEW), log=log.append)
    r, m = doc["lp"]["ranges"], doc["lp"]["margins"]
    assert len(log) > 2 and max(m.values()) > 0.6 and r["check"]["out"] == dict.fromkeys(ranges.COPIES, 0)
    assert r["check"]["images"] == 4 * 32 and r["check"]["largest"] <= 1.0
    assert ok == (sum(r["unseen"]["out"].values()) == 0)


def test_series_network_matches_its_float_form():
    """The "lp" section calibrate writes, encrypted form against float form: the series, constants and scales agree."""
    net = weights.load(random_state(SMALL), SMALL)
    doc, _ = calibrate(net.to(torch.float32), images(SMALL), Settings(margin=1.5, **FEW), log=lambda m: None)
    act = activation.from_configs(doc)
    n = Network(net, act, layouts.layout(SMALL))
    x = torch.cat(list(images(SMALL)(0, 2))).double().numpy()
    ref = weights.reference(net, x, act.float)
    got = np.stack([n.logits(n.forward(NumpyOps(), n.encode(v))) for v in x])
    np.testing.assert_allclose(got, ref, atol=1e-6)
    assert np.abs(ref - weights.reference(net, x)).max() > 1e-4          # and it is the approximation


def test_outside_counts_images_not_sites():
    net = weights.load(random_state(SMALL), SMALL).to(torch.float32)
    top, _ = ranges.maxima(net, images(SMALL)(0, 32))
    act = activation.Exact({k: 1e6 for k in SMALL.sites})
    assert ranges.outside(net, act, images(SMALL)(0, 32)).total == 0
    act.scales.update({k: float(v.max()) * 1e-3 for k, v in top.items()})
    r = ranges.outside(net, act, images(SMALL)(0, 32))
    assert r.total == r.images == 128


def test_outside_blames_the_first_site():
    """An image past one range is garbage from there on: the later sites are judged on the others."""
    net = weights.load(random_state(SMALL), SMALL).to(torch.float32)
    act = activation.Exact({k: 1e6 for k in SMALL.sites})
    act.scales["layer1.0.a1"] = 1e-3
    act.float = lambda t, site: t.clamp_min(0) * (1e9 if site == "layer1.0.a1" else 1.0)
    r = ranges.outside(net, act, images(SMALL)(0, 16))
    assert r.total == r.images and [k for k, v in r.largest.items() if v > 1.0] == ["layer1.0.a1"]


def test_copies():
    x = torch.arange(2 * 3 * 16 * 16.0).reshape(2, 3, 16, 16)
    got = dict(ranges.copies(x, 0, black=[-1.0, -2.0, -3.0]))
    assert tuple(got) == ranges.COPIES and torch.equal(got["flipped"], x.flip(3))
    s = got["shifted"]
    assert s.shape == x.shape and not torch.equal(s, x)
    assert torch.isin(s[:, 1], torch.cat([x[:, 1].flatten(), torch.tensor([-2.0])])).all()


def test_relu_series_forms():
    rho = np.ones(fit.BINS)
    u = np.linspace(-1, 1, 501)
    for form in ("half", "even", "free"):
        c = fit.relu_series(30, rho, form)
        assert np.abs(activation.chebyshev(u, c) - np.maximum(u, 0)).max() < 0.03
    assert fit.relu_series(30, rho)[1] == 0.5 and not fit.relu_series(30, rho)[3::2].any()


def test_check_guard():
    lg = np.array([[1.0, 2.0], [50.0, 0.0], [np.nan, 1.0], [3.0, 1.0]])
    assert check.classes(lg, 10.0).tolist() == [1, -1, -1, 0]
    r = check.compare(lg[[0, 3]], lg[[0, 3]], np.array([[0.0, 1.0], [0.0, 1.0]]), [1, 1], 10.0)
    assert (r.top1, r.float_top1, r.agree, r.agree_float, r.rejected) == (1, 2, 2, 1, 0)


# 5 x 5 pixels on a grid of 8 after the stem and the pool, two real ciphertexts of 8 channels; then one of 32 of 3 x 3
POOLED = Arch("resnet", 20, Conv(16, 7, 2), (Stage(2, 16, 1), Stage(1, 32, 2)), 3, pool=True)


def pooled(dead):
    """Random weights, the channels `dead` far below 0 before the stem's ReLU."""
    sd = random_state(POOLED)
    sd["bn1.bias"][list(dead)] = -300.0
    return weights.load(sd, POOLED)


@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("dead", [(), (1, 2, 5, 7, 8, 11, 12, 15)], ids=["all", "dead"])
def test_paired_layout_matches_the_float_network(fold, dead):
    """Max pool, complex pairs, dead channels left out: the exact activations, then a series a site (not 0 at 0)."""
    net, x = pooled(dead), torch.cat(list(images(POOLED)(0, 2))).double().numpy()
    if dead:
        assert set(dead) <= set(weights.dead_stem(net, 6.0))
    rng, B = np.random.default_rng(1), {}
    for tie in POOLED.ties():
        prof = rng.uniform(1, 4, 16 if "stem" in tie else 32)
        B.update({s: rng.uniform(1, 8) * prof for s in tie})
    B.update({s: rng.uniform(1, 8, POOLED.shapes()[s][0]) for s in POOLED.sites if s not in B})
    exact = activation.Exact(B)
    exact.pool_scale = 3.0 * B["stem"]
    doc, _ = calibrate(net.to(torch.float32), images(POOLED), Settings(rounds=1, **FEW), dead=dead, log=lambda m: None)
    for act in (exact, activation.from_configs(doc)):
        n = Network(net, act, layouts.layout(POOLED, {"layout": "paired", "fold": fold}, slots=512), dead=dead)
        ref = weights.reference(net, x, act.float, act.float_max, dead)
        got = np.stack([n.logits(n.forward(NumpyOps(), n.encode(v))) for v in x])
        np.testing.assert_allclose(got, ref, atol=1e-6)


def test_paired_layout_refuses_a_pool_without_a_spare_row():
    with pytest.raises(ValueError, match="spare"):
        layouts.layout(Arch("resnet", 32, Conv(16, 7, 2), (Stage(1, 16, 1),), 3, pool=True))


def test_forward_options_keep_the_result():
    """Real packing, the pool's ratio in the stem's ReLU, the convs in their own step: the same logits."""
    net, x = pooled(()), next(iter(images(POOLED)(0, 1))).double().numpy()
    doc, _ = calibrate(net.to(torch.float32), images(POOLED), Settings(rounds=1, **FEW), log=lambda m: None)
    act = activation.from_configs(doc)
    ref = weights.reference(net, x, act.float, act.float_max)
    for lay, kw in (({"pairs": False}, {}), ({}, {"pool_late": True}), ({}, {"conv_step": True})):
        n = Network(net, act, layouts.layout(POOLED, {"layout": "paired", **lay}, slots=512), **kw)
        np.testing.assert_allclose(n.logits(n.forward(NumpyOps(), n.encode(x[0])))[None], ref, atol=1e-6)
        assert not kw.get("pool_late") or n.k_late != 1.0


def test_streamed_convs_by_name():
    """The convs whose plaintexts stream: all of them, or those of the name prefixes; never the head."""
    net = pooled(())
    for stream, n_want in (("all", None), (("layer1.0", "stem"), 3), ((), 0)):
        n = Network(net, activation.Exact(), layouts.layout(POOLED, {"layout": "paired", "stream": stream}, slots=512))
        got = [m.name for m in n.convs() if m.bank is not None]
        assert len(got) == (len(n.convs()) if n_want is None else n_want) and (n.bank is None) == (not stream)
        assert all(getattr(m, "bank", None) is None for m in n.layout.head_maps())
