"""The ReLU's approximation (and the max pool's comparisons), read from a model's configs.json, encrypted and in float:

- `Exact`: the max itself (plaintext runs);
- `Ladder` (section "relu"): x times a composite sign, one ladder of odd series for every site;
- `Series` (section "lp"): one Chebyshev series a site, one constant a channel, the pool's comparisons a ladder.

`act(ops, xs, site, gain)` takes inputs already divided by the site's scale (scales.py) and returns gain * ReLU (with `mask`,
a slot vector, times that, at no level: one copy of a map kept);
`act.compare(...)` the same for a pool comparison max(a, b) - b of d = a - b. `act.float`, `act.float_max`: what these
compute without noise, on torch tensors in true units."""
from __future__ import annotations

import copy
import json

import numpy as np

from perseus.impl.relu import relu_config, relu_direct, relu_direct_masked, relu_folded, relu_unit, unit_stages


def chebyshev(u, c):
    """sum_k c_k T_k(u) (Clenshaw), any array type."""
    b1 = b2 = 0.0 * u
    for a in c[:0:-1]:
        b1, b2 = 2.0 * u * b1 - b2 + a, b1
    return u * b1 - b2 + c[0]


def _ladder(u, stages):
    """(1 + sgn u) / 2 by a composite sign."""
    for c, h in stages:
        u = chebyshev(u / h, c)
    return u


def _channels(v, t):
    """A number or one value a channel, against maps t (n, C, H, H)."""
    import torch
    return torch.as_tensor(np.asarray(v), dtype=t.dtype, device=t.device).reshape(-1, 1, 1) if np.ndim(v) else v


class Exact:
    join_in_step = False        # a layout that packs its outputs does so in the activation's step: no refresh between
    hold = ()                   # blocks (name prefixes) that take no refresh before their first activation

    def __init__(self, scales=None):
        self.scales = dict(scales or {})        # {site: B}, a number or one a channel; none: 1
        self.shift = {}                         # {site: one constant a channel, added after the ReLU}
        self.pool_scale = 1.0                   # the comparisons' B
        self.pool_shift = {}

    def scale(self, site):
        """What the input of a site (or of a comparison, "mp.<k>") is divided by."""
        return self.pool_scale if site.startswith("mp.") else self.scales.get(site, 1.0)

    def __call__(self, ops, xs, site, gain=1.0, geom=None, mask=None):
        return [gain * np.maximum(x.real, 0.0) * (1.0 if mask is None else mask) for x in xs]

    compare = __call__

    def float(self, t, site):
        return t.clamp_min(0)

    def float_max(self, a, b, site):
        import torch
        return torch.maximum(a, b)

    def reorder(self, order, sites):
        """The same activation with the channels of the stem, the pool and `sites` in the order `order`."""
        out, per = copy.copy(self), lambda v: np.asarray(v)[order] if np.ndim(v) else v
        out.scales, out.shift = ({k: per(v) if k in sites else v for k, v in d.items()} for d in (self.scales, self.shift))
        out.pool_scale, out.pool_shift = per(self.pool_scale), {k: per(v) for k, v in self.pool_shift.items()}
        return out

    def empty(self, v, site):
        """What the activation makes of slots that hold no pixel, `v` before it (true units, a number or one a channel;
        numpy). A conv leaves 0 there; a series need not be 0 at 0."""
        return 0.0


class _Approximate(Exact):
    pool_unit = staticmethod(relu_folded)

    def __init__(self, scales, pool_stages, pool_own=None):
        super().__init__(scales)
        self.pool_stages, self.pool_own = pool_stages, pool_own or {}      # the comparisons' ladder, or their own by site

    def compare(self, ops, xs, site, gain=1.0, geom=None):
        c = unit_stages(self.pool_own.get(site, self.pool_stages))
        return [self.pool_unit(ops, x, c, gain) for x in xs]

    def float_max(self, a, b, site):
        d = a - b
        out = b + d * _ladder(d / _channels(self.pool_scale, d), self.pool_own.get(site, self.pool_stages))
        return out + _channels(self.pool_shift[site], d) if site in self.pool_shift else out


def _stages(section):
    return relu_config({"stages": section.get("stages", []), "sites": {}})[0]


class Ladder(_Approximate):
    def __init__(self, section):
        self.stages, scales = relu_config(section)
        super().__init__(scales, _stages(section["mp"]) if section.get("mp") else self.stages)
        self.coefs = unit_stages(self.stages)
        self.unit = self.pool_unit = relu_folded if section.get("eval") == "folded" else relu_unit
        self.pool_scale = 2.0 * scales["stem"]         # the stem ReLU reads the pool's output on [-1, 1]

    def __call__(self, ops, xs, site, gain=1.0, geom=None, mask=None):
        assert mask is None, "a layout that keeps one copy takes a series"
        return [self.unit(ops, x, self.coefs, gain) for x in xs]

    def float(self, t, site):
        return t * _ladder(t / _channels(self.scales[site], t), self.stages)


class Series(_Approximate):
    join_in_step = True

    def __init__(self, section):
        sites, pool = section["sites"], section.get("mp", {})
        arr = lambda v: np.asarray(v, dtype=np.float64)
        super().__init__({k: arr(v["B"]) for k, v in sites.items()}, _stages(pool),
                         {k: _stages(v) for k, v in pool.get("sites", {}).items()})
        self.coefs = {k: [float(c) for c in v["cheb"]] for k, v in sites.items()}
        self.t3 = {k for k, v in sites.items() if v.get("eval") == "t3" or v.get("t3")}     # relu.cheb_series_t3
        self.shift = {k: arr(v["shift"]) for k, v in sites.items() if "shift" in v}
        self.pool_scale = arr(pool["B"]) if "B" in pool else 1.0
        self.pool_shift = {k: arr(v) for k, v in pool.get("shift", {}).items()}
        self.hold = tuple(section.get("hold", ()))

    def __call__(self, ops, xs, site, gain=1.0, geom=None, mask=None):
        if mask is not None:
            return [relu_direct_masked(ops, x, self.coefs[site], mask, f"relu.{site}", gain) for x in xs]
        return [relu_direct(ops, x, self.coefs[site], gain, t3=site in self.t3) for x in xs]

    def float(self, t, site):
        b = _channels(self.scales[site], t)
        out = b * chebyshev(t / b, self.coefs[site])
        return out + _channels(self.shift[site], t) if site in self.shift else out

    def empty(self, v, site):       # the constants go to the pixels only
        return self.scales[site] * np.polynomial.chebyshev.chebval(np.asarray(v) / self.scales[site], self.coefs[site])


def lp_section(section):
    """The "lp" section, or the one of the configs.json it names."""
    if isinstance(section, str):
        from perseus._paths import resolve
        with open(resolve(section)) as f:
            return json.load(f)["lp"]
    return section


def from_configs(doc: dict):
    """The activation of a configs.json document."""
    if "lp" in doc:
        return Series(lp_section(doc["lp"]))
    if "relu" in doc:
        return Ladder(doc["relu"])
    raise ValueError("no activation in the configs: a \"relu\" (ladder) or \"lp\" (series) section")
