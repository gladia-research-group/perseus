"""ResNet-20 on CIFAR-10 (chenyaofo/pytorch-cifar-models, option-B shortcuts: 1x1 conv + BN): the checkpoint and the
images."""
from __future__ import annotations

import hashlib
import os
import urllib.request

import numpy as np

URL = "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet20-4118986f.pt"
MEAN = np.array([0.4914, 0.4822, 0.4465])
STD = np.array([0.2023, 0.1994, 0.2010])


def checkpoint():
    from perseus.hub import cache_dir
    path = os.path.join(cache_dir("resnet20"), os.path.basename(URL))
    if not os.path.exists(path):
        tmp = path + ".part"
        urllib.request.urlretrieve(URL, tmp)
        os.replace(tmp, path)
    with open(path, "rb") as f:     # the release names the file after its sha256 prefix
        assert hashlib.sha256(f.read()).hexdigest().startswith(URL.rsplit("-", 1)[1][:8]), path
    return path


def state_dict(path=None):
    import torch
    sd = torch.load(path or checkpoint(), map_location="cpu", weights_only=True)
    return {k: v.double().numpy() for k, v in sd.items() if not k.endswith("num_batches_tracked")}


def network(sd=None):
    """The checkpoint on its description (convnet.weights.Weights)."""
    from perseus.convnet import models, weights
    return weights.load(state_dict() if sd is None else sd, models.arch_of(models.checkpoints()["resnet20"].config))


def normalize(img):
    """uint8 (32, 32, 3) -> (3, 32, 32) as the checkpoint was trained on."""
    return ((np.asarray(img, dtype=np.float64) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


def cifar10(n, start=0, split="test"):
    """(n, 3, 32, 32) normalized images and their labels."""
    import datasets
    ds = datasets.load_dataset("uoft-cs/cifar10", split=split).select(range(start, start + n))
    return np.stack([normalize(r["img"].convert("RGB")) for r in ds]), np.array(ds["label"])


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)
