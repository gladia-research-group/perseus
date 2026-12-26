"""What a residual network is to Perseus. An activation is named by its site: "stem", then "<block>.a<k>" after the k-th
conv of a block (the last one after the shortcut's add)."""
from __future__ import annotations

import dataclasses

EXPANSION = {"basic": 1, "bottleneck": 4}


@dataclasses.dataclass(frozen=True)
class Stage:
    blocks: int
    channels: int           # of a block's first convs (a bottleneck's last one has 4 times as many)
    stride: int


@dataclasses.dataclass(frozen=True)
class Conv:
    channels: int
    kernel: int
    stride: int


@dataclasses.dataclass(frozen=True)
class Block:
    name: str
    convs: tuple[Conv, ...]
    stride: int
    shortcut: bool          # a 1 x 1 conv on the shortcut (else the identity)

    @property
    def sites(self) -> tuple[str, ...]:
        return tuple(f"{self.name}.a{k + 1}" for k in range(len(self.convs)))


@dataclasses.dataclass(frozen=True)
class Arch:
    family: str
    size: int                       # input pixels a side
    stem: Conv
    stages: tuple[Stage, ...]
    classes: int
    pool: bool = False              # a 3 x 3 / stride-2 max pool between the stem conv and its ReLU
    block: str = "basic"
    stride_at: int = 0              # the conv of a block that takes its stride (torchvision's bottleneck: the second)
    colours: int = 3

    @property
    def blocks(self) -> list[Block]:
        out, c_in = [], self.stem.channels
        for s, st in enumerate(self.stages):
            c_out = st.channels * EXPANSION[self.block]
            shape = [(st.channels, 3), (c_out, 3)] if self.block == "basic" else \
                [(st.channels, 1), (st.channels, 3), (c_out, 1)]
            for i in range(st.blocks):
                stride = st.stride if i == 0 else 1
                convs = tuple(Conv(c, k, stride if j == self.stride_at else 1) for j, (c, k) in enumerate(shape))
                out.append(Block(f"layer{s + 1}.{i}", convs, stride, stride != 1 or c_in != c_out))
                c_in = c_out
        return out

    @property
    def sites(self) -> list[str]:
        return ["stem"] + [s for b in self.blocks for s in b.sites]

    def shapes(self) -> dict[str, tuple[int, int, int]]:
        """{site: (channels, pixels a side, stride from the stem's output)} of the map each activation reads."""
        H = -(-self.size // (self.stem.stride * (2 if self.pool else 1)))
        out, g = {"stem": (self.stem.channels, H, 1)}, 1
        for b in self.blocks:
            for c, site in zip(b.convs, b.sites):
                H, g = -(-H // c.stride), g * c.stride
                out[site] = (c.channels, H, g)
        return out

    def ties(self) -> list[list[str]]:
        """The sites joined by identity shortcuts: their scales differ by one factor for all channels."""
        groups, last = [["stem"]], "stem"
        for b in self.blocks:
            end = b.sites[-1]
            if b.shortcut:
                groups.append([end])
            else:
                next(g for g in groups if last in g).append(end)
            last = end
        return groups


@dataclasses.dataclass(frozen=True)
class Model:
    """A shipped checkpoint: the config that describes it, its approximation configs and its plan's key in
    defaults.py."""
    config: dict
    configs: str
    plan: str
