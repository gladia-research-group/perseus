"""The ReLU of the default ResNet-20 plans: u / 2 + E(u) on u = x / B, E one even degree-30 Chebyshev series per site, B one
range per channel, plus one constant per channel (configs.json "lp": {"sites": {site: {"cheb", "B", "shift"}}}; `fit_relu.py`
writes it). Five levels (impl/relu.relu_direct). One image (mux.py) and 16 images (batch.py) use the same section."""
from __future__ import annotations

import json

import numpy as np


def load_lp(section):
    """The "lp" section, or the one of the configs.json it names."""
    if isinstance(section, str):
        from perseus._paths import resolve
        with open(resolve(section)) as f:
            return json.load(f)["lp"]
    return section


def lp_scales(spec):
    return {k: np.asarray(v["B"], dtype=np.float64) for k, v in spec["sites"].items()}


def lp_shifts(spec):
    return {} if spec is None else {k: np.asarray(v["shift"], dtype=np.float64) for k, v in spec["sites"].items()}


def lp_act(spec):
    """The networks' activation hook on inputs already divided by B; `mask`: the result times that slot vector."""
    from perseus.impl.relu import relu_direct, relu_direct_masked
    c = {k: [float(a) for a in v["cheb"]] for k, v in spec["sites"].items()}

    def act(ops, xs, site, gain=1.0, geom=None, mask=None):
        if mask is not None:
            return [relu_direct_masked(ops, x, c[site], mask, f"relu.{site}", gain) for x in xs]
        return [relu_direct(ops, x, c[site], gain) for x in xs]
    return act


def lp_reference(spec):
    """relu(t, site) in torch: what the encrypted series computes, noise-free (weights.reference)."""
    import torch
    from numpy.polynomial import chebyshev as C

    def relu(t, site):
        v = spec["sites"][site]
        b, k = (np.asarray(v[n], dtype=np.float64)[:, None, None] for n in ("B", "shift"))
        return torch.from_numpy(b * C.chebval(t.numpy() / b, v["cheb"]) + k)
    return relu


def per_channel(v, shape):
    """A scale as a factor of a weight tensor: a float, or one per channel along `shape`'s -1."""
    return np.reshape(np.asarray(v, dtype=np.float64), shape) if np.ndim(v) else float(v)
