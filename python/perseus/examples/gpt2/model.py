"""GPT-2's one-token decode: transformer.decode's model as is (its tensor names, layouts and folds are GPT-2's)."""
from __future__ import annotations

from perseus.transformer.decode import DecodeModel


Gpt2Model = DecodeModel


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)
