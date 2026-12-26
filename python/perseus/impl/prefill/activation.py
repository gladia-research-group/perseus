"""GELU and the gated activations on both halves of a ciphertext."""
from __future__ import annotations

import math

import numpy as np

from perseus.settings import switch, switch_on

from ..poly import eval_chebyshev, im_cleanse
from .chunks import join, split
from .switches import _JOINT_FORCE

# PF_SILU_SINGLE=1 (with `us`): sigma(xmax t) - 1/2 as one odd Chebyshev series of degree 63 / 95 / 127, the smallest
# within PF_SILU_SINGLE_TOL x the composite's error (both as evaluated, trimmed; floor 1e-7) on t in [-1, 1]:
# no refresh in the GLU
_SILU_SINGLE = switch_on("PF_SILU_SINGLE", at_import=True)
_SILU_SINGLE_TOL = float(switch("PF_SILU_SINGLE_TOL", "2", at_import=True))
_SILU_SINGLE_EPS = float(switch("PF_SILU_SINGLE_EPS", "1e-8", at_import=True))       # the series' coefficient trim
_SILU_SINGLE_DEGS = [int(v) for v in switch("PF_SILU_SINGLE_DEGS", "63,95,127", at_import=True).split(",")]
_SILU_SINGLE_ABS = float(switch("PF_SILU_SINGLE_ABS", "0", at_import=True))   # else the last degree if within this abs error
# PF_SILU_SINGLE_ERR=<abs>: instead, the smallest degree whose |x| |series - f| stays within <abs> (composite-free)
_SILU_SINGLE_ERR = float(switch("PF_SILU_SINGLE_ERR", "0", at_import=True))
# PF_GLU_LEAN=1 (forced joint, single series): x u from the split halves as they are (no second cleanse; its 2 rides
# the series' coefficients)
_GLU_LEAN = switch_on("PF_GLU_LEAN", at_import=True)
_silu_single_cache = {}


def act_core(act: str):
    """f(x) - 1/2 of the activation x f(x) the single series fits (odd): SiLU's sigma, GELU-tanh's Phi."""
    if act == "silu":
        return lambda x: 1.0 / (1.0 + np.exp(-x)) - 0.5
    if act == "gelu_tanh":
        return lambda x: 0.5 * np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3))
    raise ValueError(f"single-series activation: {act!r} not ported")


def silu_single_coeffs(cfg, act: str = "silu"):
    """The single-series coefficients of f(xmax t) - 1/2 on t in [-1, 1] (f: act_core, SiLU's sigma by default), or
    None (keep the composite): the config's (single_cheb_coeffs), else derived here over PF_SILU_SINGLE_DEGS."""
    if cfg.single_cheb:
        return [float(v) for v in cfg.single_cheb]
    from numpy.polynomial import chebyshev as C

    from ..poly import _cheb_trim
    core = act_core(act)
    key = (act, float(cfg.xmax), tuple(cfg.thor_p1_cheb), tuple(cfg.thor_p2_cheb))
    if key not in _silu_single_cache:
        xm = float(cfg.xmax)
        t = np.linspace(-1.0, 1.0, 40001)
        f = core(xm * t)
        a1, b1, a2, b2 = cfg.thor_p1_a, cfg.thor_p1_b, cfg.thor_p2_a, cfg.thor_p2_b
        y1 = C.chebval((2 * t - (a1 + b1)) / (b1 - a1), _cheb_trim(cfg.thor_p1_cheb))
        comp = C.chebval((2 * y1 - (a2 + b2)) / (b2 - a2), _cheb_trim(cfg.thor_p2_cheb))
        tol = _SILU_SINGLE_ERR or max(_SILU_SINGLE_TOL * float((np.abs(comp - f) * np.abs(t) * xm).max()), 1e-7)
        best = None
        for n in _SILU_SINGLE_DEGS:
            c = C.chebinterpolate(lambda t: core(xm * t), n)
            c[0::2] = 0.0
            c = np.array(_cheb_trim(c, _SILU_SINGLE_EPS))
            err = float((np.abs(C.chebval(t, c) - f) * np.abs(t) * xm).max())
            if err <= tol or (n == _SILU_SINGLE_DEGS[-1] and err <= _SILU_SINGLE_ABS):
                best = [float(v) for v in c]
                break
        _silu_single_cache[key] = best
    return _silu_single_cache[key]


def gelu_pair(rt, H, cfg, gelu_fn):
    """2 (g(A) + i g(B)) of H = (A + i B) / 2."""
    ops, d = rt.ops, rt.dims
    A, B = split(ops, H)
    gA = im_cleanse(ops, gelu_fn(rt, A, cfg, lanes=d.tp_E))
    gB = im_cleanse(ops, gelu_fn(rt, B, cfg, lanes=d.tp_E))
    return join(ops, gA, gB)


def gelu_joint(rt, A, B, cfg, mask, us=None, act: str = "silu"):
    """Folded THOR GELU of real halves A, B (x / xmax) with one refresh of p1(A) + i p1(B) between P1 and P2.
    Returns (g(A), g(B)) times the mask; with `us` (forced joint only), (g(A) uA, g(B) uB) without the final cleanse."""
    ops = rt.ops
    if not (cfg.method == "thor_composite" and cfg.thor_p1_cheb and ops.gelu_fold):
        raise ValueError("gelu_joint: the folded THOR composite with Chebyshev P1 / P2 only")
    m = np.asarray(mask[1](1.0))
    if us is not None and not (_JOINT_FORCE and np.all(m == m.flat[0])):
        raise ValueError("gelu_joint: us needs the forced joint with a constant mask")
    if _JOINT_FORCE and np.all(m == m.flat[0]):
        # constant mask: P2's domain map and the split's 2 ride P1's coefficients, the mask P2's
        s_out = 0.5 * cfg.xmax * float(np.real(m.flat[0]))
        a2, b2 = cfg.thor_p2_a, cfg.thor_p2_b
        al, be = 2.0 / (b2 - a2), (a2 + b2) / (b2 - a2)
        c1 = [0.5 * al * float(c) for c in cfg.thor_p1_cheb]
        c1[0] -= 0.5 * be
        if us is not None:
            cs = silu_single_coeffs(cfg, act) if _SILU_SINGLE else None
            lean = _GLU_LEAN and cs is not None
            xu = [ops.mult(x if lean else im_cleanse(ops, x), u) for x, u in zip((A, B), us)]
            if cs is not None:
                so = 2.0 * s_out if lean else s_out
                cs = [so * c for c in cs]
                out = []
                for x, w in zip((A, B), xu):
                    g = ops.add(eval_chebyshev(ops, x, cs, -1.0, 1.0, _SILU_SINGLE_EPS), 0.5 * so)
                    if getattr(ops, "gelu_out_hint", False):   # GELU_OUT_HINT: the series' sum, before x u
                        ops.bootstrap_hint(g, ops.headroom(2), True)
                    out.append(ops.mult(g, w))
                return out
        p1 = [eval_chebyshev(ops, x, c1, cfg.thor_p1_a, cfg.thor_p1_b) for x in (A, B)]
        X = ops.add(p1[0], ops.mult_i(p1[1]))
        ops.bootstrap(X)
        ya, yb = split(ops, X)                                 # P2's domain variable
        c2 = [s_out * float(c) for c in cfg.thor_p2_cheb]
        if us is not None:
            return [ops.mult(ops.add(eval_chebyshev(ops, y, c2, -1.0, 1.0), 0.5 * s_out), w)
                    for w, y in zip(xu, (ya, yb))]
        return [ops.mult(ops.add(eval_chebyshev(ops, y, c2, -1.0, 1.0), 0.5 * s_out), im_cleanse(ops, x))
                for x, y in ((A, ya), (B, yb))]
    p1 = [eval_chebyshev(ops, x, cfg.thor_p1_cheb, cfg.thor_p1_a, cfg.thor_p1_b) for x in (A, B)]
    X = ops.add(p1[0], ops.mult_i(p1[1]))
    ops.bootstrap_hint(X, ops.headroom(4), True)
    p1a, p1b = split(ops, X)                                   # 2 p1(A), 2 p1(B)
    out = []
    for x, p in ((A, p1a), (B, p1b)):
        g = eval_chebyshev(ops, p, cfg.thor_p2_cheb, 2.0 * cfg.thor_p2_a, 2.0 * cfg.thor_p2_b)
        g = ops.add(g, 0.5)
        g = ops.mult(g, im_cleanse(ops, x))
        out.append(rt.mult_mask(g, (mask[0], cfg.xmax), lambda: mask[1](0.5 * cfg.xmax)))
    return out
