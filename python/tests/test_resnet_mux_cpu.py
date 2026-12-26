"""ResNet-20 with one ciphertext at every resolution (convnet/layouts/mux.py) on the plaintext mirror: the copies that
share a conv's products give the network's own logits, with the exact ReLU and with the fitted one."""
import numpy as np
import pytest

from perseus.convnet import activation, layouts, weights
from perseus.convnet.maps.copies import FoldedMap, copy_map, spread, table_map
from perseus.convnet.maps.geometry import MGeom, SkewGeom
from perseus.convnet.maps.multiplexed import conv_map
from perseus.convnet.network import Network
from perseus.examples.resnet import weights as R
from perseus.examples.resnet.run import CONFIGS
from perseus.impl.ops import NumpyOps


@pytest.fixture(scope="module")
def net():
    try:
        return R.network()
    except Exception as e:      # offline, no cached checkpoint
        pytest.skip(f"ResNet-20 checkpoint: {e}")


def _run(m, x):
    ops = NumpyOps()
    return np.stack([m.logits(m.forward(ops, m.encode(xi))) for xi in x])


def _maps(rng):
    """(map, input slots, output geometry, the same conv by `conv_map`, its input slots) of each way to share a conv."""
    g, h = MGeom(16, 32, 1, 32, 1 << 15), MGeom(32, 16, 2, 32, 1 << 15)
    x, y, b, c = (rng.standard_normal(s) for s in ((16, 32, 32), (32, 16, 16), 16, 32))
    W1, W2 = rng.standard_normal((16, 16, 3, 3)), rng.standard_normal((32, 32, 3, 3))
    sk = SkewGeom(16, 32, 1, 32, 1 << 15)
    yield copy_map(W1, b, sk, g, name="copy"), sk.pack(x), conv_map(W1, b, g, g), g.pack(x)
    one, ops = h.pack(y)[0].copy(), NumpyOps()
    one[h.nb * h.S:] = 0.0
    steps = {4: (5, 10), 8: (9,)}[h.nb]
    for t in steps:
        one = ops.add(one, ops.rotate(one, -t * h.S))
    yield table_map(W2, c, h, spread(h.nb, steps, h.Q), h, name="table"), [one], conv_map(W2, c, h, h), h.pack(y)


def test_shared_convs_match_the_plain_one():
    ops = NumpyOps()
    for m, xs, plain, ys in _maps(np.random.default_rng(0)):
        want = plain.apply(ops, ys)[0]
        np.testing.assert_allclose(m.apply(ops, xs)[0], want, atol=1e-10)
        np.testing.assert_allclose(FoldedMap(m).apply(ops, xs)[0], want, atol=1e-10)
        assert FoldedMap(m).n_pts < m.n_pts < plain.n_pts, m.name


def test_mirror_matches_reference(net):
    x = np.random.default_rng(0).standard_normal((2, 3, 32, 32))
    m = Network(net, activation.Exact(), layouts.layout(net.arch, {"layout": "mux"}))
    np.testing.assert_allclose(_run(m, x), weights.reference(net, x), atol=1e-8)
    assert len(m.rotations()) < 200


def test_shipped_relu_matches_its_reference(net):
    act = activation.from_configs({"lp": CONFIGS})
    m = Network(net, act, layouts.layout(net.arch, {"layout": "mux"}))
    x = np.random.default_rng(2).standard_normal((2, 3, 32, 32)) * 0.5
    np.testing.assert_allclose(_run(m, x), weights.reference(net, x, act.float), atol=1e-4)
