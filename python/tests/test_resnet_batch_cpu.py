"""ResNet-20 on 16 images at once (examples/resnet/batch.py) on the plaintext mirror: each image's logits those of the
one-image network, none of them reading another image, every ciphertext of the batch full."""
import numpy as np
import pytest

from perseus.examples.resnet import weights as R
from perseus.examples.resnet.batch import B16, ResNet20Batch
from perseus.examples.resnet.even_relu import load_lp, lp_act, lp_reference, lp_scales
from perseus.examples.resnet.model import ResNet20
from perseus.examples.resnet.run import CONFIGS
from perseus.impl.ops import NumpyOps


@pytest.fixture(scope="module")
def sd():
    try:
        return R.state_dict()
    except Exception as e:      # offline, no cached checkpoint
        pytest.skip(f"ResNet-20 checkpoint: {e}")


def _run(m, x):
    return m.logits(m.forward(NumpyOps(), m.encode(x)))


def test_batch_matches_single_images(sd):
    x = np.random.default_rng(0).standard_normal((B16, 3, 32, 32))
    one, ops = ResNet20(sd), NumpyOps()
    ref = np.stack([one.logits(one.forward(ops, one.encode(xi))) for xi in x])
    np.testing.assert_allclose(_run(ResNet20Batch(sd), x), ref, atol=1e-8)


def test_no_image_reads_another(sd):
    """One image replaced (its pair's real or imaginary part, first and last slots): the 15 others bit for bit."""
    rng = np.random.default_rng(1)
    m, x = ResNet20Batch(sd), rng.standard_normal((B16, 3, 32, 32))
    base = _run(m, x)
    for k in (0, 1, 6, 15):
        z = x.copy()
        z[k] = 5 * rng.standard_normal((3, 32, 32))
        d = np.abs(_run(m, z) - base).max(1)
        assert d[k] > 0.1 and np.delete(d, k).max() == 0.0, (k, d)


def test_shipped_relu_matches_its_reference(sd):
    lp = load_lp(CONFIGS)
    m = ResNet20Batch(sd, lp_act(lp), scales=lp_scales(lp), lp=lp)
    x = np.random.default_rng(2).standard_normal((B16, 3, 32, 32)) * 0.5
    np.testing.assert_allclose(_run(m, x), R.reference(sd, x, lp_reference(lp)), atol=1e-4)


def test_every_slot_used(sd):
    m = ResNet20Batch(sd)
    assert [g.n_ct for g in m.geoms.values()] == [4, 2, 1]
    for g in m.geoms.values():
        x = np.ones((B16, g.C, g.H, g.H))
        assert all((v == 1 + 1j).all() for v in g.pack(x))
        np.testing.assert_array_equal(g.unpack(g.pack(x)), x)
    assert len(m.rotations()) < 200
