from collections import Counter
from contextlib import redirect_stderr
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ecg_reference_audit.benchmarks.archive import (
    RESULTS,
    check_archive,
    manifest,
    read_rows,
)
from ecg_reference_audit.benchmarks.cli import main
from ecg_reference_audit.benchmarks.generator import make


class SyntheticArchiveTests(unittest.TestCase):
    def test_hashes_grid_and_all_outcomes(self):
        result = check_archive()
        self.assertEqual(
            (
                result["method_runs"],
                result["case_margins"],
                result["certified_outcomes"],
            ),
            (2880, 720, 547),
        )
        self.assertEqual(
            result["specialized"],
            {"exact": 484, "impossible": 63, "bounded": 10, "timeout": 163},
        )
        self.assertEqual(sum(result["archived_witnesses_by_method"].values()), 2012)

    def test_every_generator_case(self):
        keys = {(k, p, r) for k, p, r, _ in manifest()}
        self.assertEqual(len(keys), 360)
        for k, p, r in sorted(keys):
            c = make(k, p, r)
            self.assertEqual(len(c.a), 4 * k)
            self.assertEqual(c.candidate.sum(), k)
            self.assertFalse(np.any(c.core & c.candidate))
            self.assertEqual(int(c.core.sum()), round((0.1, 0.2, 0.3)[p] * 4 * k))
        a, b = make(50, 1, 2), make(50, 1, 2)
        np.testing.assert_array_equal(a.a, b.a)
        np.testing.assert_array_equal(a.b, b.b)

    def test_timeouts_never_promoted(self):
        rows = read_rows(RESULTS / "specialized_720.csv")
        timeout = [r for r in rows if r["status"] == "timeout"]
        self.assertEqual(len(timeout), 163)
        self.assertTrue(
            all(r["upper"] == "" and r["verified_witness"] == "False" for r in timeout)
        )
        bounded = [r for r in rows if r["status"] == "bounded"]
        self.assertTrue(all(0 < int(r["lower"]) < int(r["upper"]) for r in bounded))

    def test_manifest_generator_and_exclusive_output(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "grid.csv"
            main(["manifest", "--output", str(path)])
            self.assertEqual(
                Counter(row["margin"] for row in read_rows(path)),
                {"0": 360, "0.005": 360},
            )
            original = path.read_bytes()
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main(["manifest", "--output", str(path)])
            self.assertEqual(original, path.read_bytes())
            small = path.with_name("cohort.csv")
            main(["generate", "--case", "20", "0", "0", "--output", str(small)])
            self.assertEqual(len(read_rows(small)), 80)
