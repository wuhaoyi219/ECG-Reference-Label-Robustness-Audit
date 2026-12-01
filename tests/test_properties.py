"""Exhaustive small-instance properties and comparison with scikit-learn AP."""

import itertools
import unittest
from collections import Counter
from fractions import Fraction as F
import numpy as np
from sklearn.metrics import average_precision_score
from ecg_reference_audit._frozen import analyze, all_bounds, coefficients


def direct(score, ref, weight):
    """Use the definition of the precision-recall staircase at distinct thresholds."""
    n = sum(int(w) for w, y in zip(weight, ref) if y)
    if not n:
        raise ValueError("no reference positives")
    last = 0
    value = F(0)
    for threshold in sorted(set(score), reverse=True):
        mass = sum(int(w) for w, s in zip(weight, score) if s >= threshold)
        hits = sum(
            int(w) for w, s, y in zip(weight, score, ref) if y and s >= threshold
        )
        if hits > last:
            value += F(hits - last, n) * F(hits, mass)
        last = hits
    return value


def powers(k):
    return (s for size in range(k + 1) for s in itertools.combinations(range(k), size))


class Audit(unittest.TestCase):
    def test_boundaries(self):
        y = np.array([1, 0, 0, 0], bool)
        c = np.array([0, 1, 1, 0], bool)
        a = np.array([1, 2, 0, 3])
        b = np.array([3, 0, 2, 1])
        w = np.ones(4, int)
        self.assertEqual(analyze(a, a, y, c)["status"], "initial_tie")
        self.assertEqual(analyze(a, b, y, c & False)["status"], "no_eligible")
        self.assertEqual(analyze(a, b, y & False, c)["status"], "no_base")
        self.assertEqual(direct(np.ones(4), y, w), F(1, 4))
        # A margin attained exactly by the only admissible addition is inclusive.
        A = np.array([0, 3, 1, 2])
        B = np.array([2, 0, 1, 3])
        d = np.array([0, 1, 0, 0], bool)
        z = y | d
        self.assertLess(direct(A, y, w) - direct(B, y, w), 0)
        self.assertEqual(direct(A, z, w) - direct(B, z, w), F(1, 4))
        self.assertEqual(analyze(A, B, y, d, delta=0.25, scale=12)["status"], "exact")
        self.assertEqual(
            analyze(A, B, y, d, delta=0.5, scale=12)["status"], "impossible"
        )
        # Strict sign excludes the reference that is exactly tied after an addition.
        a = np.array([0, 1, 2, 3])
        b = np.array([1, 0, 2, 3])
        d = np.array([0, 1, 0, 0], bool)
        self.assertEqual(analyze(a, b, y, d, scale=12)["status"], "impossible")

    def test_properties(self):
        counts = Counter()
        for seed in range(96):
            rng = np.random.default_rng(np.random.SeedSequence([20261201, 47, seed]))
            k = 2 + seed % 6
            n = k + 5
            a, b = rng.integers(0, 6, (2, n))
            y = np.zeros(n, bool)
            y[:2] = True
            c = np.zeros(n, bool)
            c[2 : k + 2] = True
            w = np.ones(n, dtype=np.int64) if seed % 2 == 0 else rng.integers(1, 4, n)
            ids = np.flatnonzero(c)
            count0 = int(w[y].sum())
            g0 = direct(a, y, w) - direct(b, y, w)
            if g0 == 0:
                self.assertEqual(analyze(a, b, y, c, w)["status"], "initial_tie")
                counts["initial_tie_cases"] += 1
                continue
            sign = 1 if g0 < 0 else -1
            g = {}
            N = {}
            byp = {i: [] for i in range(k + 1)}
            for s in powers(k):
                z = y.copy()
                z[ids[list(s)]] = True
                pa, pb = direct(a, z, w), direct(b, z, w)
                self.assertAlmostEqual(
                    float(pa), average_precision_score(z, a, sample_weight=w), places=13
                )
                g[s] = sign * (pa - pb)
                N[s] = int(w[z].sum()) * g[s]
                byp[len(s)].append(g[s])
                counts["subset_checks"] += 1
            v = N[()]
            linear = [N[i,] - v for i in range(k)]
            pair = {
                (i, j): N[i, j] - v - linear[i] - linear[j]
                for i, j in itertools.combinations(range(k), 2)
            }
            for s in powers(k):
                self.assertEqual(
                    v
                    + sum(linear[i] for i in s)
                    + sum(pair[i, j] for i, j in itertools.combinations(s, 2)),
                    N[s],
                )
            for scale in (13, 10**9):
                A, B = (a, b) if sign == 1 else (b, a)
                aa = coefficients(A, y, c, w, scale)
                bb = coefficients(B, y, c, w, scale)
                low, up = [
                    (ac - bc, al - bl, ap - bp)
                    for (ac, al, ap), (bc, bl, bp) in zip(aa, bb[::-1])
                ]
                for exact, lo, hi in (
                    [(v, low[0], up[0])]
                    + [(linear[i], low[1][i], up[1][i]) for i in range(k)]
                    + [(val, low[2][i, j], up[2][i, j]) for (i, j), val in pair.items()]
                ):
                    self.assertLessEqual(int(lo), exact * scale)
                    self.assertLessEqual(exact * scale, int(hi))
                    counts["coefficient_enclosures"] += 1
                bounds = all_bounds(up)
                for s in powers(k):
                    self.assertLessEqual(2 * scale * N[s], bounds[len(s)])
                    counts["cardinality_bound_checks"] += 1
            if np.all(w == 1):
                for m in range(k + 1):
                    e = (
                        v
                        + F(m, k) * sum(linear)
                        + F(m * (m - 1), k * (k - 1)) * sum(pair.values())
                    ) / (count0 + m)
                    self.assertEqual(e, sum(byp[m], F(0)) / len(byp[m]))
                    counts["fixed_size_expectations"] += 1
            for delta in (0, 0.005, 0.125):
                minm = next(
                    (
                        m
                        for m in range(k + 1)
                        if any((g >= F(str(delta)) if delta else g > 0) for g in byp[m])
                    ),
                    None,
                )
                ans = analyze(a, b, y, c, w, delta=delta, detail=True)
                typ = ans["status"]
                counts[typ] += 1
                if typ == "exact":
                    self.assertEqual(ans["lower"], minm)
                    self.assertEqual(ans["upper"], minm)
                if typ == "impossible":
                    self.assertIsNone(minm)
                if ans.get("lower") is not None and minm is not None:
                    self.assertLessEqual(ans["lower"], minm)
                if ans.get("witness_rows"):
                    s = tuple(
                        sorted(np.flatnonzero(ids == i)[0] for i in ans["witness_rows"])
                    )
                    self.assertTrue(g[s] >= F(str(delta)) if delta else g[s] > 0)
        self.assertEqual(
            dict(counts),
            {
                "subset_checks": 4024,
                "coefficient_enclosures": 2832,
                "cardinality_bound_checks": 8048,
                "fixed_size_expectations": 234,
                "exact": 180,
                "impossible": 102,
                "initial_tie_cases": 2,
            },
        )
