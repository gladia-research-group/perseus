"""SANA's planned run, alone or with its text side: `SanaImpl` / `SanaTextImpl`, one program per stage."""
from __future__ import annotations

from perseus.runner.stages import StagedPlannedPrefill as SanaPlannedPrefill  # noqa: F401


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)
