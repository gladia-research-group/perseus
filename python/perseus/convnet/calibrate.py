"""The approximations of a network from its training images: scales, series, constants, and the range rule: no image out
of range on training images the scales have not seen (as they are, flipped, shifted and both). A site that comes within
`slack` of its range there gets a wider margin and everything is fitted again; the result is counted once more on images
that no choice used."""
from __future__ import annotations

import dataclasses

from . import fit, ranges
from .activation import Series


@dataclasses.dataclass
class Settings:
    degree: int = 30
    form: str = "half"
    own: dict = dataclasses.field(default_factory=dict)     # {fnmatch pattern of sites: degree}, the last match wins
    t3: bool = False                                        # the even series on a shared T_3 (relu.cheb_series_t3)
    pool_degrees: tuple = (15, 15)
    pool_eps: float = 1 / 64
    margin: float = 1.5
    pool_margin: float = 1.25
    floor: float = 0.1                                      # least scale of a channel, of its site's largest
    weight_floor: float = 3e-3
    slack: float = 0.1                                      # a range ends at least this far past the largest input seen
    rounds: int = 6
    scale_images: int = 20000                               # rows of the training set, in this order
    check_images: int = 10000
    fresh_images: int = 20000
    fit_images: int = 2000                                  # the first of the scale images


def _section(net, X, top, margin, s: Settings, dead):
    """The "lp" section at these margins."""
    from fnmatch import fnmatchcase

    from perseus.calibrate.approximations.relu import fit_composite_sign
    from perseus.impl.poly import _cheb_trim
    B, B_pool = ranges.scales(top, net.arch.ties(), margin, s.floor)
    rho, sites = fit.densities(net, X, B), {}
    for k in net.arch.sites:
        deg = ([s.degree] + [d for pat, d in s.own.items() if fnmatchcase(k, pat)])[-1]
        c = fit.relu_series(deg, rho[k], s.form, s.weight_floor)
        t = [float(v) for v in _cheb_trim([float(v) for v in c])]       # as the encrypted evaluation trims it
        sites[k] = {"B": B[k].tolist(), "cheb": t + [0.0] * (deg + 1 - len(t)), "deg": deg}
        if s.t3:
            sites[k]["eval"] = "t3"
    lp = {"form": s.form, "sites": sites, "dead": [int(c) for c in dead]}
    if B_pool is not None:
        lp["pool"] = "own"
        lp["mp"] = {"degs": list(s.pool_degrees), "eps": s.pool_eps, "B": B_pool.tolist(), "stages":
                    [{"cheb": c.tolist(), "h": float(h)} for c, h in fit_composite_sign(s.pool_degrees, s.pool_eps)]}
    act = Series(lp)
    fit.constants(net, act, X, dead)
    for k, v in act.shift.items():
        sites[k]["shift"] = v.tolist()
    if B_pool is not None:
        lp["mp"]["shift"] = {k: v.tolist() for k, v in act.pool_shift.items()}
    return lp


def calibrate(net, images, s: Settings, dead=(), black=0.0, log=print):
    """({"lp": section}, whether the rule holds) for a network (float32 `Weights.to`); `images(start, n)` yields batches
    of normalized training images, torch float32, rows start .. start + n of a fixed order."""
    import torch
    top, logit = ranges.maxima(net, images(0, s.scale_images), black)
    X = torch.cat(list(images(0, min(s.fit_images, s.scale_images))))
    margin = {**dict.fromkeys(net.arch.sites, s.margin), "pool": s.pool_margin}
    for r in range(s.rounds):
        used = dict(margin)
        lp = _section(net, X, top, used, s, dead)
        seen = ranges.outside(net, Series(lp), images(s.scale_images, s.check_images), dead, black)
        log(f"[calibrate] round {r}, margins {min(used.values()):.2f} to {max(used.values()):.2f}: {seen}")
        for k, u in seen.largest.items():
            if u * (1 + s.slack) > 1.001:
                m = "pool" if k.startswith("mp.") else k
                margin[m] = max(margin[m], used[m] * u * (1 + s.slack))
        if margin == used:
            break
    fresh = ranges.outside(net, Series(lp), images(s.scale_images + s.check_images, s.fresh_images), dead, black)
    # none in n: a share below 3 / n at 95 % (n the images, not their copies)
    log(f"[calibrate] unseen images: {fresh}" + ("" if fresh.total else f"; share below {3 / s.fresh_images:.2g} (95 %)"))
    lp["margins"] = used
    lp["ranges"] = {k: {"images": v.images, "out": v.out, "largest": max(v.largest.values())} for k, v in
                    (("check", seen), ("unseen", fresh))}
    lp["guard"] = {"max_abs_logit": logit, "images": s.scale_images, "bound": 2.0 * logit}
    return {"lp": lp}, seen.total == 0 and fresh.total == 0
