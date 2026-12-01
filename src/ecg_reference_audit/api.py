"""Validated public entry point for the archived finite-cohort search."""

from decimal import Decimal
from numbers import Integral

import numpy as np

from . import _frozen
from .exact import exact_ap, independent_inputs, margin_value, meets


def _fraction_text(value):
    # Decimal(integer) remains exact even for integers beyond Python's str digit limit.
    if value.denominator == 1:
        return str(Decimal(value.numerator))
    return f"{Decimal(value.numerator)}/{Decimal(value.denominator)}"


def audit(a, b, positive, eligible, weights=None, *, margin=0, node_limit=2000):
    """Seek a reversal of the exact initial AP ordering. Costs count distinct rows."""
    a, b, y, c, w = independent_inputs(a, b, positive, eligible, weights)
    theta = margin_value(margin)
    if (
        isinstance(node_limit, bool)
        or not isinstance(node_limit, Integral)
        or node_limit < 0
    ):
        raise ValueError("node_limit must be a nonnegative integer")
    base = int(w[y].sum())
    pool = int(w[c].sum())
    summary = dict(
        n_weighted=int(w.sum()),
        base_count=base,
        eligible=int((c & (w > 0)).sum()),
        eligible_weight=pool,
        lower=None,
        upper=None,
    )
    if not base:
        return dict(
            summary, status="no_base", original_gap=None, original_gap_exact=None
        )
    initial = exact_ap(a, y, w) - exact_ap(b, y, w)
    summary.update(
        original_gap=float(initial), original_gap_exact=_fraction_text(initial)
    )
    if not initial:
        return dict(summary, status="initial_tie")
    direction = 1 if initial < 0 else -1
    summary["orientation"] = direction
    if not pool:
        return dict(summary, status="no_eligible")
    if 8 * (base + pool) ** 2 * _frozen.SCALE >= np.iinfo(np.int64).max:
        raise OverflowError("instance exceeds the frozen integer enclosure range")
    # Direction is supplied explicitly so that the original floating near-tie shortcut
    # cannot convert a small nonzero rational gap into a baseline tie.
    decimal_margin = Decimal(theta.numerator) / Decimal(theta.denominator)
    out = _frozen.analyze(
        a,
        b,
        y,
        c,
        w,
        delta=decimal_margin,
        orientation=direction,
        limit=int(node_limit),
        detail=True,
    )
    out.update(
        original_gap=summary["original_gap"],
        original_gap_exact=summary["original_gap_exact"],
    )
    if "witness_rows" in out:
        ref = y.copy()
        rows = out["witness_rows"]
        if len(set(rows)) != len(rows) or not (c[rows] & (w[rows] > 0)).all():
            raise ArithmeticError("solver returned an invalid addition set")
        ref[rows] = True
        gap = direction * (exact_ap(a, ref, w) - exact_ap(b, ref, w))
        if not meets(gap, theta):
            raise ArithmeticError(
                "returned witness failed independent rational rescoring"
            )
        out["exact_oriented_witness_gap"] = _fraction_text(gap)
    return out
