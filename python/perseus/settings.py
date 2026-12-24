"""The switches of a run, read in one place. A switch has a name and a default at its reader; what sets it is, from weak to
strong, the plan's `runtime=` line, the model's defaults (examples.defaults) and the shell, which the runners merge into the
process environment before the model is built.

A module constant reads its switch once, when the module is first imported (`at_import=True`). Setting the switch after
that would change nothing, silently: `check()`, called before a run compiles, refuses it."""
from __future__ import annotations

import os

_read: dict[tuple, str | None] = {}     # (name, default) -> the value a module constant took at its import


def switch(name: str, default=None, at_import: bool = False):
    """The switch's value (a string), or `default` when nothing sets it."""
    v = os.environ.get(name, default)
    if at_import:
        _read[name, default] = v
    return v


def switch_on(name: str, default: str = "0", at_import: bool = False) -> bool:
    """Whether the switch is set to anything but "" and "0"."""
    return switch(name, default, at_import) not in ("", "0")


def check() -> None:
    """Refuse a run whose switches changed after a module constant had read them."""
    late = sorted((n, v, now) for (n, d), v in _read.items() if (now := os.environ.get(n, d)) != v)
    if late:
        raise RuntimeError("set after the code that reads them was imported, so without effect: "
                           + ", ".join(f"{n} (read {v!r}, now {now!r})" for n, v, now in late))
