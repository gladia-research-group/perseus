"""The default ResNet-20 plans on the GPU (`resnet.run`, one image a run and 16): every image in the class of the plaintext
network with the same ReLU, logits within 0.01."""
from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.gpu

_pc = pytest.importorskip("perseus._pc")


@pytest.mark.skipif(not os.environ.get("HF_HOME"), reason="HF_HOME (CIFAR-10, the checkpoint) missing")
@pytest.mark.parametrize("args,n", [((), 8), (("--batch", "16"), 32)])
def test_default_plan(tmp_path, args, n):
    from perseus.examples.resnet import run
    got = {}
    rc = run.main([*args, "--graphs", "--n", str(n), "--work-dir", str(tmp_path / "w")], results=got.update)
    assert rc == 0
    assert got["agree"] == got["n"] == n, got
    assert got["max_dlogit"] < 0.01, got
