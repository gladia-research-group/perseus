"""A run against the float network: top-1, agreement, logit error, and the client's guard."""
from __future__ import annotations

import dataclasses

import numpy as np


def classes(logits, bound=None):
    """The class of each row; -1 where a logit is not finite or past `bound` (configs.json "lp" "guard"): an image that
    left an activation's range, whose logits mean nothing."""
    logits = np.asarray(logits)
    cls = np.nan_to_num(logits, nan=-np.inf).argmax(1)
    if bound is not None:
        cls[~(np.abs(np.nan_to_num(logits, nan=np.inf)).max(1) <= bound)] = -1
    return cls


@dataclasses.dataclass
class Result:
    images: int
    top1: int               # right answers
    float_top1: int         # the float network's
    agree: int              # the same class as the noise-free approximate network
    agree_float: int        # the same class as the float network
    rejected: int           # by the guard
    max_error: float        # largest |logit - the noise-free one|

    def __str__(self):
        n = self.images
        return (f"n={n} top1={self.top1}/{n} (float64 model {self.float_top1}/{n}) agree-with-ref={self.agree}/{n} "
                f"agree-with-float={self.agree_float}/{n} max|dlogit|={self.max_error:.3g} rejected={self.rejected}")


def compare(logits, reference, exact, labels, bound=None) -> Result:
    cls, labels = classes(logits, bound), np.asarray(labels)
    same = lambda v: int((cls == v).sum())
    return Result(len(cls), same(labels), int((exact.argmax(1) == labels).sum()), same(reference.argmax(1)),
                  same(exact.argmax(1)), int((cls < 0).sum()), float(np.abs(np.asarray(logits) - reference).max()))
