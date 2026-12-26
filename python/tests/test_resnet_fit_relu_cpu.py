"""The fit of ResNet-20's even ReLU (examples/resnet/fit_relu.py) on a few made-up images: the series close to the ReLU,
the "lp" section read back and run by the plaintext mirror, an input outside its range counted."""
import numpy as np
import pytest
import torch

from perseus.convnet.activation import Series
from perseus.convnet.weights import forward, reference
from perseus.examples.resnet import fit_relu as F
from perseus.examples.resnet import weights as R


@pytest.fixture(scope="module")
def fitted():
    try:
        net = F.network()
    except Exception as e:      # offline, no cached checkpoint
        pytest.skip(f"ResNet-20 checkpoint: {e}")
    raw = torch.from_numpy(np.random.default_rng(0).integers(0, 256, (24, 3, 32, 32), dtype=np.uint8))
    quiet = lambda m: None
    with torch.no_grad():
        B = F.scales(net, F.ranges(net, raw, range(16), log=quiet), 1.5, {"layer1.0.a1": 2.0})
        return net, raw, F.fit(net, B, F.copy(raw, range(16), 0))


def test_series_close_to_the_relu(fitted):
    net, _raw, act = fitted
    u = np.linspace(-1, 1, 1001)
    for s in net.arch.sites:
        e = np.polynomial.chebyshev.chebval(2 * u * u - 1, act.even[s])
        assert np.abs(e - np.abs(u) / 2).max() < 0.1, s


def test_section_reads_back_as_the_same_network(fitted):
    net, raw, act = fitted
    lp = F.section(net, act, {})
    x = F.copy(raw, range(4), 0)
    with torch.no_grad():
        y = forward(net, x, act).numpy()
        np.testing.assert_allclose(forward(net, x, F.load(net, lp)).numpy(), y, atol=1e-3)
    np.testing.assert_allclose(reference(R.network(), x.double().numpy(), Series(lp).float), y, atol=1e-2)


def test_check_counts_what_leaves_its_range(fitted):
    net, raw, act = fitted
    quiet = lambda m: None
    with torch.no_grad():
        assert F.check(net, act, raw, range(16, 24), log=quiet) == 0
        small = F.EvenRelu({**act.B, "stem": act.B["stem"] / 50}, act.even, act.shift)
        assert F.check(net, small, raw, range(16, 24), log=quiet) == 32
