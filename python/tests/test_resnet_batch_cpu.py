"""ResNet-20 on 16 images at once (convnet/layouts/batch.py) on the plaintext mirror: each image's logits those of the
one-image network, none of them reading another image, every ciphertext of the batch full."""
import numpy as np
import pytest

from perseus.convnet import activation, layouts, weights
from perseus.convnet.network import Network
from perseus.examples.resnet import weights as R
from perseus.examples.resnet.run import CONFIGS
from perseus.impl.ops import NumpyOps

B16 = 16


@pytest.fixture(scope="module")
def net():
    try:
        return R.network()
    except Exception as e:      # offline, no cached checkpoint
        pytest.skip(f"ResNet-20 checkpoint: {e}")


def _net(net, act=None, layout="batch16"):
    return Network(net, act or activation.Exact(), layouts.layout(net.arch, {"layout": layout}))


def _run(m, x):
    return m.logits(m.forward(NumpyOps(), m.encode(x)))


def test_batch_matches_single_images(net):
    x = np.random.default_rng(0).standard_normal((B16, 3, 32, 32))
    one, ops = _net(net, layout="gapped"), NumpyOps()
    ref = np.stack([one.logits(one.forward(ops, one.encode(xi))) for xi in x])
    np.testing.assert_allclose(_run(_net(net), x), ref, atol=1e-8)


def test_no_image_reads_another(net):
    """One image replaced (its pair's real or imaginary part, first and last slots): the 15 others bit for bit."""
    rng = np.random.default_rng(1)
    m, x = _net(net), rng.standard_normal((B16, 3, 32, 32))
    base = _run(m, x)
    for k in (0, 1, 6, 15):
        z = x.copy()
        z[k] = 5 * rng.standard_normal((3, 32, 32))
        d = np.abs(_run(m, z) - base).max(1)
        assert d[k] > 0.1 and np.delete(d, k).max() == 0.0, (k, d)


def test_shipped_relu_matches_its_reference(net):
    act = activation.from_configs({"lp": CONFIGS})
    m = _net(net, act)
    x = np.random.default_rng(2).standard_normal((B16, 3, 32, 32)) * 0.5
    np.testing.assert_allclose(_run(m, x), weights.reference(net, x, act.float), atol=1e-4)


def test_every_slot_used(net):
    m = _net(net)
    assert [m.layout.geom(s).n_ct for s in ("stem", "layer2.0.a1", "layer3.0.a1")] == [4, 2, 1]
    for g in (m.layout.geom(s) for s in net.arch.sites):
        x = np.ones((B16, g.C, g.H, g.H))
        assert all((v == 1 + 1j).all() for v in g.pack(x))
        np.testing.assert_array_equal(g.unpack(g.pack(x)), x)
    assert len(m.rotations()) < 200
