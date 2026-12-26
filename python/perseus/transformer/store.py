"""A Hugging Face checkpoint read under the GPT-2 export's tensor names (float64)."""
from __future__ import annotations

import json
import os
import types

import numpy as np


class MappedStore:
    """tensor(name) for the names perseus.transformer reads, over the safetensors checkpoint in `path`. A model gives
    `_map(name)`: the tensor in the export's convention, KeyError when it has none."""

    def __init__(self, path):
        from safetensors.numpy import load_file
        self.path = path
        file = os.path.join(path, "model.safetensors")
        self.raw = load_file(file)
        with open(os.path.join(path, "config.json")) as f:
            self.config = json.load(f)
        self._zip = types.SimpleNamespace(filename=file)      # the file the weight caches key on, as RawStore's
        self._cache = {}

    def _map(self, name):
        raise NotImplementedError

    def r(self, n):
        """The checkpoint's own tensor `n`."""
        return np.asarray(self.raw[n], dtype=np.float64)

    def tensor(self, name):
        if name not in self._cache:
            self._cache[name] = self._map(name)
        return self._cache[name]

    def has(self, name):
        try:
            self.tensor(name)
            return True
        except KeyError:
            return False

    def shape(self, name):
        return list(self.tensor(name).shape)

    def names(self):
        return sorted(self.raw)
