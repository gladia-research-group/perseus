"""The ImageNet ResNets (18, 34 with basic blocks; 50, 101, 152 with bottlenecks) of torchvision and Hugging Face
(`ResNetConfig`): a 7 x 7 / stride-2 stem, the max pool, four stages."""
from __future__ import annotations

import re

from ..arch import EXPANSION, Arch, Conv, Model, Stage


def arch(config: dict) -> Arch:
    block = config["layer_type"]
    if block not in EXPANSION:
        raise ValueError(f"layer_type {block!r}: basic or bottleneck")
    if config.get("hidden_act", "relu") != "relu":
        raise ValueError(f"hidden_act {config['hidden_act']!r}: only relu")
    widths = [int(w) // EXPANSION[block] for w in config["hidden_sizes"]]
    first = 2 if config.get("downsample_in_first_stage") else 1
    stages = tuple(Stage(int(d), w, 2 if s else first) for s, (d, w) in enumerate(zip(config["depths"], widths)))
    at = 1 if block == "bottleneck" and not config.get("downsample_in_bottleneck") else 0
    return Arch("resnet", int(config.get("image_size", 224)), Conv(int(config["embedding_size"]), 7, 2), stages,
                int(config.get("num_labels") or len(config.get("id2label") or ()) or 1000), pool=True, block=block,
                stride_at=at)


def rename(name: str) -> str:
    """Hugging Face's ResNetForImageClassification tensor names -> torchvision's (which stay as they are)."""
    part = {"convolution.weight": "conv{}.weight", "normalization": "bn{}"}
    if m := re.fullmatch(r"resnet\.embedder\.embedder\.(convolution\.weight|normalization)(.*)", name):
        return part[m[1]].format(1) + m[2]
    if m := re.fullmatch(r"resnet\.encoder\.stages\.(\d+)\.layers\.(\d+)\.(shortcut|layer\.(\d+))\."
                         r"(convolution\.weight|normalization)(.*)", name):
        at = f"layer{int(m[1]) + 1}.{m[2]}."
        if m[3] == "shortcut":
            return at + ("downsample.0.weight" if m[5] == "convolution.weight" else "downsample.1" + m[6])
        return at + part[m[5]].format(int(m[4]) + 1) + m[6]
    return re.sub(r"^classifier\.1\.", "fc.", name)


def _config(depths, block="basic"):
    e = EXPANSION[block]
    return {"model_type": "resnet", "layer_type": block, "embedding_size": 64, "depths": depths,
            "hidden_sizes": [64 * e, 128 * e, 256 * e, 512 * e]}


# torchvision's names (its bottlenecks take the stride in the 3 x 3 conv)
TORCHVISION = {"resnet18": _config([2, 2, 2, 2]), "resnet34": _config([3, 4, 6, 3]),
               "resnet50": _config([3, 4, 6, 3], "bottleneck"), "resnet101": _config([3, 4, 23, 3], "bottleneck")}
CHECKPOINTS = {
    "resnet18": Model(TORCHVISION["resnet18"], "configs/model/approximation/resnet18_imagenet/configs.json", "resnet18"),
}
