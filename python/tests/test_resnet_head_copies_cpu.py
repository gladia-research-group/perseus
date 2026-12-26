"""ResNet-18's fc head on the output's free copies (convnet/layouts/head_copies.py) against the plain head, on plaintext slots."""
import numpy as np

from perseus.convnet import layouts, models
from perseus.impl.ops import NumpyOps


def _head(copies, fw, fb):
    arch = models.arch_of(models.checkpoints()["resnet18"].config)
    m = layouts.layout(arch, {"layout": "paired", "head_copies": copies})
    m.head(fw, fb, 1.7, 0.0)
    return m


def test_same_logits():
    rng = np.random.default_rng(0)
    fw, fb = rng.standard_normal((1000, 512)), rng.standard_normal(1000)
    a, b = _head(False, fw, fb), _head(True, fw, fb)
    x = rng.standard_normal(a.slots)            # any slots, the grid's spare ones too
    la, lb = (m.logits(m.run_head(NumpyOps(), [x])) for m in (a, b))
    np.testing.assert_allclose(lb, la, atol=1e-9)
    assert len(b.copies.masks) + len(b.copies.fc) == 24


def test_rotation_scope():
    """Every rotation the head takes has a key."""
    used = set()

    class Rec(NumpyOps):
        def rotate(self, a, k):
            used.add(int(k) % len(a))
            return super().rotate(a, k)

        def rotate_many(self, a, steps):
            used.update(int(k) % len(a) for k in steps)
            return super().rotate_many(a, steps)
    m = _head(True, np.ones((1000, 512)), np.zeros(1000))
    m.run_head(Rec(), [np.zeros(m.slots)])
    assert used - {0} <= m.rotations()
