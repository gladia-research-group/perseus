"""The CIFAR ResNets (20, 32, 44, 56, 110 layers): a 3 x 3 stem, three stages of basic blocks, 1 x 1 convs with
BatchNorm on the shortcuts that change shape (chenyaofo/pytorch-cifar-models)."""
from __future__ import annotations

from ..arch import Arch, Conv, Model, Stage


def arch(config: dict) -> Arch:
    n, r = divmod(int(config["depth"]) - 2, 6)
    if r or n < 1:
        raise ValueError(f"a CIFAR ResNet has 6 n + 2 layers, not {config['depth']}")
    return Arch("cifar_resnet", 32, Conv(16, 3, 1), (Stage(n, 16, 1), Stage(n, 32, 2), Stage(n, 64, 2)),
                int(config.get("num_labels", 10)))


CHECKPOINTS = {
    "resnet20": Model({"model_type": "cifar_resnet", "depth": 20},
                      "configs/model/approximation/resnet20_folded/configs.json", "resnet"),
}
