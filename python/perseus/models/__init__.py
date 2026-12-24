"""The decoder families Perseus runs, one file each, named by the config's `model_type`:

- `arch(config)`: the family's `Arch`, what differs between it and the other decoders (base.py lists the fields);
- `SETTINGS` (optional): the config settings of its own that `arch` reads (`perseus verify` reports any other);
- `CHECKPOINTS` (optional): alias -> `Model`, the checkpoints shipped with calibrated configs and plans.

Everything else (weights, blocks, calibration, plans, runners) is shared: perseus.decoder."""
from __future__ import annotations

import importlib
import pkgutil

FAMILIES = sorted(m.name for m in pkgutil.iter_modules(__path__) if m.name != "base")


def family(name: str):
    """The module of a `model_type`, or None."""
    return importlib.import_module(f"{__name__}.{name}") if name in FAMILIES else None


def checkpoints() -> dict:
    return {a: m for f in FAMILIES for a, m in getattr(family(f), "CHECKPOINTS", {}).items()}


def first_token(config: dict) -> int:
    """The public token at position 0: the family's FIRST_TOKEN, else the config's bos_token_id."""
    return int(getattr(family(config.get("model_type")), "FIRST_TOKEN", None) or config["bos_token_id"])
