"""How a network's maps sit in ciphertexts, one module each: a class of the interface `base.Layout`, named in the model's
configs.json ("conv": {"layout": name, ...its settings})."""
from __future__ import annotations

import importlib

# name -> (module, class)
LAYOUTS = {"gapped": ("gapped", "Gapped"), "mux": ("mux", "Mux"), "batch16": ("batch", "Batch"),
           "paired": ("paired", "Paired")}


def layout(arch, conv: dict | None = None, slots: int = 1 << 15):
    """The layout of a network from the "conv" section of its configs (without a name: `proposed`)."""
    conv = dict(conv or {})
    name = conv.pop("layout", None) or proposed(arch, slots)
    if name not in LAYOUTS:
        raise ValueError(f"no layout {name!r} ({', '.join(LAYOUTS)})")
    mod, cls = LAYOUTS[name]
    return getattr(importlib.import_module(f"{__name__}.{mod}"), cls)(arch, slots=slots, **conv)


def proposed(arch, slots: int = 1 << 15) -> str:
    """By size: one channel a block while the largest map fits a ciphertext, else complex pairs of multiplexed ones."""
    C, H, _g = arch.shapes()["stem"]
    return "gapped" if C * H * H <= slots and not arch.pool else "paired"
