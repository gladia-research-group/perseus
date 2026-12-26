"""examples.sana.fit's fits that gained `align` in dit/fits.py: the earlier calls and the new ones. Without `align`, the
module's setting (fit.DEG_ALIGN) decides."""
from __future__ import annotations

from perseus.dit import fits
from perseus.examples.sana import fit


def fit_inv_sqrt(lo, hi, absmax_hint=None, target=1e-6, safety=2.0, align=None):
    """dit.fits.fit_inv_sqrt; `absmax_hint` was never read, a bool in its place is the new call's `align`."""
    if align is None:
        align = absmax_hint if isinstance(absmax_hint, bool) else fit.DEG_ALIGN
    return fits.fit_inv_sqrt(lo, hi, align, target, safety)


def fit_ln(lo, hi, absmax, *args, **kw):
    """dit.fits.fit_ln(lo, hi, absmax, align, target, safety, margin), or without align:
    (lo, hi, absmax, target, safety, margin)."""
    if not (args and isinstance(args[0], bool)):
        args = (kw.pop("align", fit.DEG_ALIGN),) + args
    return fits.fit_ln(lo, hi, absmax, *args, **kw)
