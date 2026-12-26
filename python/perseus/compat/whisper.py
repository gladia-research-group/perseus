"""examples.whisper.encoder.WhisperEncoder as it was: a VitPrefill, with GPT-2's arguments and decode half."""
from __future__ import annotations

from perseus.examples.whisper.encoder import SpeechEncoder

from .vit import VitPrefill


class WhisperEncoder(SpeechEncoder, VitPrefill):
    residual = None             # VIT_MASSIVE is ViT's
