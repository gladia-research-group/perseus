"""The series of the "lp" section (activation.Series): one a site, least squares on [-1, 1] weighted by where the site's
inputs fall, and one constant a channel, the mean of what the approximations before and at the site leave."""
from __future__ import annotations

import numpy as np

from .weights import exact, exact_max, forward

BINS = 4000             # of the inputs' density on [-1, 1]


def grid(density, floor):
    """(points of [-1, 1], their weights in a least squares): the bins by the density, 400 Chebyshev nodes by `floor`, the
    least weight anywhere: a series stays bounded where no input falls."""
    u = (np.arange(BINS) + 0.5) / BINS * 2 - 1
    w = np.sqrt(density + floor * max(float(density.max()), 1.0) + floor)
    return np.concatenate([u, np.cos(np.linspace(0, np.pi, 400))]), np.concatenate([w, np.full(400, np.sqrt(floor))])


def relu_series(deg, density, form="half", floor=3e-3):
    """Chebyshev coefficients of r ~ ReLU on [-1, 1]. `form`: "half" x / 2 + E(x) with E even (ReLU = x / 2 + |x| / 2);
    "even" a x + E(x); "free" every degree. `floor`: `grid`'s."""
    from numpy.polynomial import chebyshev as C
    u, w = grid(density, floor)
    y = np.abs(u) / 2 if form == "half" else np.maximum(u, 0.0)
    k = {"half": np.arange(0, deg + 1, 2), "even": np.r_[1, np.arange(0, deg + 1, 2)], "free": np.arange(deg + 1)}[form]
    c = np.zeros(deg + 1)
    c[k] = np.linalg.lstsq(C.chebvander(u, deg)[:, k] * w[:, None], y * w, rcond=None)[0]
    if form == "half":
        c[1] = 0.5
    return c


def densities(net, X, B, batch=50):
    """{site: density of input / B on [-1, 1]} (BINS bins) of the float network over images X."""
    import torch
    H = {}

    def act(t, site):
        b = torch.as_tensor(B[site], dtype=t.dtype, device=t.device).reshape(-1, 1, 1)
        h = torch.histc((t / b).float(), BINS, -1, 1)
        H[site] = H[site] + h if site in H else h
        return exact(t, site)
    with torch.no_grad():
        for x in X.split(batch):
            forward(net, x, act)
    return {s: (h / h.sum() * BINS / 2).double().cpu().numpy() for s, h in H.items()}


def constants(net, act, X, dead=(), batch=50):
    """Set `act.shift` and `act.pool_shift`: at each site in turn, the mean over images X of the float network's
    activation less the approximate one's, on the approximate network's own inputs. One pass: the two networks' maps
    travel as the two halves of a batch."""
    import torch
    act.shift, act.pool_shift = {}, {}
    n = len(X)

    def step(true, near, into, site):
        near = torch.cat([near(i) for i in torch.arange(n).split(batch)])
        c = (true - near).mean((0, 2, 3))
        into[site] = c.double().cpu().numpy()
        near = near + c[:, None, None]
        if site == "stem" and len(dead):
            near[:, list(dead)] = 0.0
        return torch.cat([true, near])

    def relu(t, site):
        return step(exact(t[:n], site), lambda i: act.float(t[n:][i], site), act.shift, site)

    def mx(a, b, site):
        return step(exact_max(a[:n], b[:n], site), lambda i: act.float_max(a[n:][i], b[n:][i], site), act.pool_shift, site)
    with torch.no_grad():
        forward(net, torch.cat([X, X]), relu, mx, batch=batch)
