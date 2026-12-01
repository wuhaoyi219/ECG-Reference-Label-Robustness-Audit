import csv
from fractions import Fraction
import io
from importlib.resources import files
import json
from contextlib import redirect_stdout
import unittest

import numpy as np

from ecg_reference_audit import audit, exact_ap, exact_gap_bounds, exhaustive_check
from ecg_reference_audit._frozen import check_size
from ecg_reference_audit.cli import main, read_table


class PublicAuditTests(unittest.TestCase):
    def setUp(self):
        with (
            files("ecg_reference_audit.examples")
            .joinpath("six_records.csv")
            .open() as f
        ):
            self.inputs, self.ids = read_table(f)

    def test_zero_margin_example(self):
        out = audit(*self.inputs)
        self.assertEqual(out["original_gap_exact"], "-1/3")
        self.assertEqual((out["status"], out["lower"], out["upper"]), ("exact", 1, 1))
        self.assertEqual([self.ids[i] for i in out["witness_rows"]], ["c"])
        self.assertEqual(out["exact_oriented_witness_gap"], "1/12")

    def test_positive_margin_example_and_direct_exclusion(self):
        for margin, status, minimum in [(".1", "exact", 2), (".2", "impossible", None)]:
            out = audit(*self.inputs, margin=margin)
            direct = exhaustive_check(*self.inputs, margin=margin)
            self.assertEqual((out["status"], out["lower"]), (status, minimum))
            self.assertEqual(
                (direct["status"], direct.get("minimum")), (status, minimum)
            )
            if minimum:
                self.assertEqual(out["exact_oriented_witness_gap"], "1/6")
            else:
                self.assertEqual(direct["checked"], 8)

    def test_attainable_extrema_and_witnesses(self):
        a, b, y, c, w = self.inputs
        result = exact_gap_bounds(a, b, y, c, w)
        self.assertEqual([r["subsets"] for r in result], [1, 3, 3, 1])
        self.assertEqual(result[0]["min_gap"], Fraction(-1, 3))
        self.assertEqual(result[1]["max_gap"], Fraction(1, 12))
        self.assertEqual(result[2]["max_gap"], Fraction(1, 6))
        for row in result:
            for side in ("min", "max"):
                z = np.array(y, dtype=bool)
                z[row[side + "_rows"]] = True
                self.assertEqual(exact_ap(a, z) - exact_ap(b, z), row[side + "_gap"])
        with self.assertRaises(ValueError):
            exact_gap_bounds(a, b, y, c, w, max_candidates=2)

    def test_tied_fractional_scores_and_reordering(self):
        s = np.array([0.15, 0.15, 0.09, 0.03])
        ref = np.array([0, 1, 1, 0])
        perm = [1, 0, 2, 3]
        self.assertEqual(exact_ap(s, ref), Fraction(7, 12))
        self.assertEqual(exact_ap(s[perm], ref[perm]), exact_ap(s, ref))
        self.assertEqual(exact_ap([0.101, 0.102], [1, 0]), Fraction(1, 2))

    def test_weight_zero_and_integer_expansion(self):
        s = np.array([0.15, 0.15, 0.09, 0.88])
        y, w = [0, 1, 1, 0], [3, 2, 1, 0]
        self.assertEqual(exact_ap(s, y, w), exact_ap(np.repeat(s, w), np.repeat(y, w)))
        a, b, y, c, _ = self.inputs
        weights = [1, 2, 1, 1, 0, 1]
        result, oracle = (
            audit(a, b, y, c, weights),
            exhaustive_check(a, b, y, c, weights),
        )
        self.assertEqual(
            (result["status"], result["upper"]),
            (oracle["status"], oracle.get("minimum")),
        )

    def test_swap_scores_and_monotone_transform(self):
        a, b, y, c, _ = self.inputs
        origin = audit(a, b, y, c)
        for x, z in ((b, a), (np.exp(a), np.exp(b))):
            changed = audit(x, z, y, c)
            self.assertEqual(
                (changed["lower"], changed["exact_oriented_witness_gap"]),
                (origin["lower"], origin["exact_oriented_witness_gap"]),
            )

    def test_zero_positive_empty_pool_and_original_tie(self):
        self.assertEqual(audit([1, 2], [1, 1], [0, 0], [1, 1])["status"], "no_base")
        self.assertEqual(
            audit([1, 2], [2, 1], [1, 0], [0, 1], [1, 0])["status"], "initial_tie"
        )
        self.assertEqual(audit([1, 2], [2, 1], [1, 0], [0, 0])["status"], "no_eligible")
        with self.assertRaises(ValueError):
            exact_ap([0], [0])

    def test_near_tie_never_claimed_as_exact_tie(self):
        out = audit(
            [1, 2, 3, 0], [2, 1, 3, 0], [1, 0, 0, 0], [0, 0, 0, 1], [1, 1, 10**9, 1]
        )
        self.assertNotEqual(out["status"], "initial_tie")
        self.assertLess(Fraction(out["original_gap_exact"]), 0)
        self.assertLess(abs(float(Fraction(out["original_gap_exact"]))), 1e-13)

    def test_invalid_inputs(self):
        for a, b, y, e, w in [
            ([1, float("nan")], [2, 1], [1, 0], [0, 1], None),
            ([1, 2], [2, 1], [1, -1], [0, 1], None),
            ([1, 2], [2, 1], [1, 0], [1, 0], None),
            ([1], [2, 1], [1, 0], [0, 1], None),
            ([1, 2], [2, 1], [1, 0], [0, 1], [1, 1.5]),
            ([1, 2], [2, 1], [1, 0], [0, 1], [1, -1]),
        ]:
            with self.subTest(a=a, y=y, w=w), self.assertRaises(ValueError):
                audit(a, b, y, e, w)
        for theta in ("1e-10", "-0.1", "NaN", "Infinity"):
            with self.assertRaises(ValueError):
                audit(*self.inputs, margin=theta)
        with self.assertRaises(OverflowError):
            audit([1, 2], [2, 1], [1, 0], [0, 1], [10000000, 1])
        with self.assertRaises(OverflowError):
            exact_ap([1, 2], [1, 0], [2**54, 1])

    def test_bounds_and_budget_status(self):
        q = (0, np.array([0, 0]), np.zeros((2, 2), dtype=int))
        state, witness, _ = check_size(q, q, 1, limit=0)
        self.assertEqual((state, witness), ("unknown", None))
        with self.assertRaises(ValueError):
            exhaustive_check(*self.inputs, max_candidates=2)

    def test_input_precision_and_ambiguous_ids(self):
        header = "score_a,score_b,positive,eligible,record_id\n"
        inp, _ = read_table(
            io.StringIO(header + "1.00000000000000000001,0,1,0,a\n1,0,0,1,b\n")
        )
        self.assertEqual(inp[0], [1, 0])
        for bad in (
            header + "1,2,1,0,a\n1,2,0,1,a\n",
            header + "1,1,0\n",
            header + "NaN,1,1,0,a\n",
            "score_a,score_b,positive,eligible,eligible\n",
        ):
            with self.assertRaises((ValueError, csv.Error)):
                read_table(io.StringIO(bad))

    def test_cli_installed_resources(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--example", "--exhaustive", "--margin", "0.1"])
        data = json.loads(buf.getvalue())
        self.assertEqual(set(data["witness_ids"]), {"b", "c"})
        self.assertEqual(data["direct_oracle"]["minimum"], 2)
