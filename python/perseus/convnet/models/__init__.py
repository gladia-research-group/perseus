"""The residual network families, one file each, named by the config's `model_type`:

- `arch(config)`: the family's `Arch`, from a Hugging Face config or a small one of its own;
- `rename(name)` (optional): a tensor name of the checkpoint -> torchvision's;
- `CHECKPOINTS`: name -> `Model`, the checkpoints shipped with configs and plans."""
from __future__ import annotations

import importlib
import pkgutil

FAMILIES = sorted(m.name for m in pkgutil.iter_modules(__path__))


def family(name: str):
    """The module of a `model_type`, or None."""
    return importlib.import_module(f"{__name__}.{name}") if name in FAMILIES else None


def arch_of(config: dict):
    f = family(config.get("model_type"))
    if f is None:
        raise ValueError(f"no convolutional Arch for model_type {config.get('model_type')!r} ({', '.join(FAMILIES)})")
    return f.arch(config)


def checkpoints() -> dict:
    return {a: m for f in FAMILIES for a, m in getattr(family(f), "CHECKPOINTS", {}).items()}
