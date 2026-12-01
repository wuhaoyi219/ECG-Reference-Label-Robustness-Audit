"""Independent exhaustive two-margin oracle for generated K=20 cohorts."""

from fractions import Fraction
from itertools import combinations
from math import comb, lcm
import numpy as np
from scipy.stats import rankdata


class Thresholds:
    def __init__(self, score):
        self.order = np.argsort(-np.asarray(score), kind="stable")
        ordered = score[self.order]
        self.starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
        self.ends = np.r_[self.starts[1:], len(score)]

    def numerator(self, reference):
        hit = np.add.reduceat(reference[self.order].astype(int), self.starts)
        tp = np.cumsum(hit)
        return sum(
            (
                Fraction(int(hit[j] * tp[j]), int(self.ends[j]))
                for j in np.flatnonzero(hit)
            ),
            Fraction(0),
        )


def twice_midrank_difference(a, b):
    return (
        2 * rankdata(a, method="average") - 2 * rankdata(b, method="average")
    ).astype(np.int64)


def integer_polynomial(case):
    """Recover the degree-two AP numerator by direct scoring of 0, 1 and 2 additions."""
    ta, tb = Thresholds(case.a), Thresholds(case.b)
    ref = case.core.copy()
    candidates = np.flatnonzero(case.candidate)

    def numerator():
        return ta.numerator(ref) - tb.numerator(ref)

    base = numerator()
    single = []
    for idx in candidates:
        ref[idx] = True
        single.append(numerator() - base)
        ref[idx] = False
    pairs = {}
    for i, j in combinations(range(len(candidates)), 2):
        rows = candidates[[i, j]]
        ref[rows] = True
        pairs[i, j] = numerator() - base - single[i] - single[j]
        ref[rows] = False
    scale = lcm(*(f.denominator for f in [base, *single, *pairs.values()]))

    def integer(f):
        return f.numerator * (scale // f.denominator)

    return (
        scale,
        integer(base),
        [integer(f) for f in single],
        {ij: integer(f) for ij, f in pairs.items()},
    )


def subset_sums(weights):
    values = [0] * (1 << len(weights))
    for m in range(1, len(values)):
        bit = m & -m
        values[m] = values[m ^ bit] + weights[bit.bit_length() - 1]
    return values


def inside_totals(bits, linear, pairs):
    totals = subset_sums([linear[i] for i in bits])
    for i, j in combinations(range(len(bits)), 2):
        term = pairs[bits[i], bits[j]]
        both = (1 << i) | (1 << j)
        for mask in range(both, len(totals)):
            if mask & both == both:
                totals[mask] += term
    return totals


def enumerate_all(case):
    scale, base, linear, pairs = integer_polynomial(case)
    rows = np.flatnonzero(case.candidate)
    k = len(rows)
    assert k == 20
    n = int(case.core.sum())
    size = len(case.a)
    half = k // 2
    left = list(range(half))
    right = list(range(half, k))
    lval = inside_totals(left, linear, pairs)
    rval = inside_totals(right, linear, pairs)
    cross = [subset_sums([pairs[i, j] for i in left]) for j in right]
    ranks = twice_midrank_difference(case.a, case.b)
    roc_base = int(ranks[case.core].sum())
    rl = subset_sums([int(ranks[rows[i]]) for i in left])
    rr = subset_sums([int(ranks[rows[i]]) for i in right])
    orientation_ap = (base < 0) - (base > 0)
    orientation_roc = (roc_base < 0) - (roc_base > 0)
    extrema = [
        {
            "count": 0,
            "reversed_ap": 0,
            "margin_ap": 0,
            "reversed_auroc": 0,
            "lo": None,
            "hi": None,
            "roc_lo": None,
            "roc_hi": None,
        }
        for _ in range(k + 1)
    ]
    ap_values = np.empty(1 << k)
    auc_values = np.empty_like(ap_values)
    decisions = np.empty(1 << k, dtype=np.uint8)
    for l, local in enumerate(lval):
        link = subset_sums([v[l] for v in cross])
        rl0 = roc_base + rl[l]
        p0 = l.bit_count()
        ap0 = base + local
        for r, inside in enumerate(rval):
            mask = l | (r << half)
            m = p0 + r.bit_count()
            raw = ap0 + inside + link[r]
            rn = rl0 + rr[r]
            denom = scale * (n + m)
            ap_values[mask] = raw / denom
            auc_values[mask] = rn / (2 * (m + n) * (size - n - m))
            s = extrema[m]
            s["count"] += 1
            s["reversed_ap"] += orientation_ap * raw > 0
            s["margin_ap"] += 200 * orientation_ap * raw >= denom
            s["reversed_auroc"] += orientation_roc * rn > 0
            decisions[mask] = int(orientation_ap * raw > 0) | (
                int(200 * orientation_ap * raw >= denom) << 1
            )
            for field, value, test_min in (
                ("lo", raw, True),
                ("hi", raw, False),
                ("roc_lo", rn, True),
                ("roc_hi", rn, False),
            ):
                if s[field] is None or (
                    value < s[field] if test_min else value > s[field]
                ):
                    s[field] = value
                    s[field + "_mask"] = mask
    table = []
    for m, s in enumerate(extrema):
        assert s["count"] == comb(k, m)
        table.append(
            dict(
                m=m,
                subsets=s["count"],
                min_AP_gap=s["lo"] / (scale * (n + m)),
                min_AP_mask=s["lo_mask"],
                max_AP_gap=s["hi"] / (scale * (n + m)),
                max_AP_mask=s["hi_mask"],
                AP_strict_count=s["reversed_ap"],
                AP_strict_fraction=s["reversed_ap"] / s["count"],
                AP_margin_count=s["margin_ap"],
                AP_margin_fraction=s["margin_ap"] / s["count"],
                min_AUROC_gap=s["roc_lo"] / (2 * (n + m) * (size - n - m)),
                max_AUROC_gap=s["roc_hi"] / (2 * (n + m) * (size - n - m)),
                AUROC_strict_count=s["reversed_auroc"],
                AUROC_strict_fraction=s["reversed_auroc"] / s["count"],
            )
        )
    assert sum(s["subsets"] for s in table) == (1 << k)
    return table, ap_values, auc_values, decisions, orientation_ap, orientation_roc
