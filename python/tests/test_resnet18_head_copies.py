"""ResNet-18's fc head on the output's free copies (model._head_copies) against the plain head, on plaintext slots."""
import numpy as np

from perseus.examples.resnet18.model import GRID, ResNet18
from perseus.impl.mconv import MGeom
from perseus.impl.ops import NumpyOps


def _head(copies, fw, fb, g):
    m = object.__new__(ResNet18)
    m.slots, m.head_copies = g.slots, copies
    (m._head_copies if copies else m._head)(fw, fb, 1.7, g)
    return m


def test_same_logits():
    rng = np.random.default_rng(0)
    g = MGeom(512, 7, 8, GRID, 1 << 15)
    fw, fb = rng.standard_normal((1000, 512)), rng.standard_normal(1000)
    a, b = _head(False, fw, fb, g), _head(True, fw, fb, g)
    x = rng.standard_normal(g.slots)            # any slots, the grid's spare ones too
    la, lb = (m.logits(m.head_stage(NumpyOps(), [x])) for m in (a, b))
    np.testing.assert_allclose(lb, la, atol=1e-9)
    assert len(b.hc_masks) + len(b.hc_fc) == 24
