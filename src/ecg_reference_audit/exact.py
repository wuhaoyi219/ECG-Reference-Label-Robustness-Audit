"""Threshold-grouped, non-interpolated AP using integer counts and fractions."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from numbers import Integral

import numpy as np


def scores(values):
    values = np.asarray(values)
    if values.ndim != 1 or values.size == 0 or values.dtype.kind not in "iuf":
        raise ValueError("scores must be a nonempty real numeric vector")
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    return values


def indicator(values, n):
    values = np.asarray(values)
    if (
        values.shape != (n,)
        or values.dtype.kind not in "biu"
        or not np.isin(values, (0, 1)).all()
    ):
        raise ValueError("reference and eligibility require explicit binary indicators")
    return values.astype(bool)


def multiplicities(values, n):
    if values is None:
        return np.ones(n, dtype=np.int64)
    values = np.asarray(values)
    if values.shape != (n,) or values.dtype.kind not in "iu" or (values < 0).any():
        raise ValueError("weights require nonnegative integer multiplicities")
    # bincount in the frozen solver accumulates weights using binary64.
    if sum(map(int, values)) > 2**53 - 1:
        raise OverflowError("rank masses must be exactly representable in binary64")
    return values.astype(np.int64)


def independent_inputs(a, b, positive, eligible, weights):
    a, b = scores(a), scores(b)
    if len(a) != len(b):
        raise ValueError("score vectors have different lengths")
    y, c = indicator(positive, len(a)), indicator(eligible, len(a))
    if (y & c).any():
        raise ValueError("a reference positive cannot be an addition candidate")
    w = multiplicities(weights, len(a))
    return a, b, y, c, w


def exact_ap(score, positive, weights=None):
    """AP as a Fraction. All observations in a tied group enter together."""
    score = scores(score)
    positive = indicator(positive, len(score))
    weights = multiplicities(weights, len(score))
    totals = defaultdict(int)
    hits = defaultdict(int)
    for level, is_positive, weight in zip(score, positive, weights):
        weight = int(weight)
        if weight:
            totals[level] += weight
            if is_positive:
                hits[level] += weight
    mass = count = 0
    numerator = Fraction(0)
    for level in sorted(totals, reverse=True):
        mass += totals[level]
        added = hits[level]
        count += added
        if added:
            numerator += Fraction(added * count, mass)
    if not count:
        raise ValueError("AP is undefined without a positive of nonzero weight")
    return numerator / count


def margin_value(value):
    try:
        value = Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("margin must be a finite decimal on the 1e-9 grid") from exc
    if not 0 <= value <= 1 or (value * 10**9).denominator != 1:
        raise ValueError("margin must lie in [0,1] on the 1e-9 grid")
    return value


def meets(oriented_gap, margin):
    return oriented_gap >= margin if margin else oriented_gap > 0


def _small_pool(c, w, max_candidates):
    ids = np.flatnonzero(c & (w > 0)).tolist()
    if (
        not isinstance(max_candidates, Integral)
        or max_candidates < 0
        or len(ids) > max_candidates
    ):
        raise ValueError("pool exceeds the requested direct-enumeration limit")
    return ids


def _subset_gaps(a, b, y, w, ids, size):
    for rows in combinations(ids, size):
        ref = y.copy()
        ref[list(rows)] = True
        yield rows, exact_ap(a, ref, w) - exact_ap(b, ref, w)


def exact_gap_bounds(a, b, positive, eligible, weights=None, *, max_candidates=16):
    """Attainable min/max of un-oriented AP(A)-AP(B) at each size, by enumeration."""
    a, b, y, c, w = independent_inputs(a, b, positive, eligible, weights)
    ids = _small_pool(c, w, max_candidates)
    if not (y & (w > 0)).any():
        raise ValueError("extrema require an original positive of nonzero weight")
    table = []
    for size in range(len(ids) + 1):
        lowest = highest = None
        min_rows = max_rows = ()
        count = 0
        for rows, gap in _subset_gaps(a, b, y, w, ids, size):
            count += 1
            if lowest is None or gap < lowest:
                lowest, min_rows = gap, rows
            if highest is None or gap > highest:
                highest, max_rows = gap, rows
        table.append(
            dict(
                size=size,
                subsets=count,
                min_gap=lowest,
                max_gap=highest,
                min_rows=list(min_rows),
                max_rows=list(max_rows),
            )
        )
    return table


def exhaustive_check(
    a, b, positive, eligible, weights=None, *, margin=0, max_candidates=16
):
    """Direct, independent oracle for small pools; inspect subsets by increasing size."""
    a, b, y, c, w = independent_inputs(a, b, positive, eligible, weights)
    margin = margin_value(margin)
    ids = _small_pool(c, w, max_candidates)
    if not (y & (w > 0)).any():
        return {"status": "no_base", "checked": 0}
    original = exact_ap(a, y, w) - exact_ap(b, y, w)
    if not original:
        return {"status": "initial_tie", "checked": 0}
    direction = 1 if original < 0 else -1
    checked = 0
    for size in range(len(ids) + 1):
        for rows, raw_gap in _subset_gaps(a, b, y, w, ids, size):
            gap = direction * raw_gap
            checked += 1
            if meets(gap, margin):
                return {
                    "status": "exact",
                    "minimum": size,
                    "witness_rows": list(rows),
                    "oriented_gap": gap,
                    "checked": checked,
                }
    return {"status": "impossible", "checked": checked}
