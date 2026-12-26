"""ResNet-20 (examples/resnet) on the gapped layout, on the plaintext mirror against the float64 torch reference."""
import numpy as np
import pytest

from perseus.convnet import layouts, weights
from perseus.convnet.activation import Exact
from perseus.convnet.network import Network
from perseus.examples.resnet import weights as R
from perseus.impl.ops import NumpyOps


@pytest.fixture(scope="module")
def net():
    try:
        return R.network()
    except Exception as e:      # offline, no cached checkpoint
        pytest.skip(f"ResNet-20 checkpoint: {e}")


def test_mirror_matches_reference(net):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 3, 32, 32))
    m = Network(net, Exact(), layouts.layout(net.arch))
    ref = weights.reference(net, x)
    for i in range(len(x)):
        np.testing.assert_allclose(m.logits(m.forward(NumpyOps(), m.encode(x[i]))), ref[i], atol=1e-8)


def test_scales_fold(net):
    """Activations carried divided by per-site scales: the exact max is unchanged (positively homogeneous)."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 3, 32, 32))
    m = Network(net, Exact({n: rng.uniform(1, 8) for n in net.arch.sites}), layouts.layout(net.arch))
    ref = weights.reference(net, x)
    for i in range(len(x)):
        np.testing.assert_allclose(m.logits(m.forward(NumpyOps(), m.encode(x[i]))), ref[i], atol=1e-8)


def test_rotation_scope(net):
    m = Network(net, Exact(), layouts.layout(net.arch))
    assert len(m.rotations()) < 200
