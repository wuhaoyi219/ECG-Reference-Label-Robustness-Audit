"""Inspect, verify or regenerate the synthetic benchmark in a new file."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

from .archive import (
    RESULTS,
    SIZES,
    check_archive,
    manifest,
    read_rows,
    require,
    verify_archive,
)


def write_rows(path, keys, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(keys)
        writer.writerows(rows)


def oracle_rows(pairs):
    from .generator import make
    from .oracle import enumerate_all

    truth = {
        (int(r["profile"]), int(r["rep"]), r["margin"]): r
        for r in read_rows(RESULTS / "ground_truth_K20.csv")
    }
    for profile, rep in pairs:
        table, ap, _, _, orient, _ = enumerate_all(make(20, profile, rep))
        for margin, col in (("0", "AP_strict_count"), ("0.005", "AP_margin_count")):
            feasible = sum(r[col] for r in table)
            minimum = next((r["m"] for r in table if r[col]), "")
            status = (
                "initial_tie"
                if not orient
                else "impossible"
                if minimum == ""
                else "exact"
            )
            row = (profile, rep, margin, len(ap), minimum, feasible, status)
            require(
                tuple(map(str, row)) == tuple(truth[(profile, rep, margin)].values()),
                f"oracle differs: {profile}, {rep}, {margin}",
            )
            yield row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "summary", help="hashes, complete grid, archived statuses and K20 crosswalk"
    )
    verify = sub.add_parser(
        "verify", help="fresh independent rational witness and exclusion replay"
    )
    verify.add_argument("--workers", default=3, type=int)
    for name in ("manifest", "generate", "replay", "oracle"):
        cmd = sub.add_parser(name)
        cmd.add_argument(
            "--output", required=True, type=Path, help="new, non-existing output file"
        )
        if name in ("generate", "replay"):
            cmd.add_argument(
                "--case",
                nargs=3,
                type=int,
                metavar=("K", "PROFILE", "REP"),
                required=name == "generate",
                help="one generated cohort; both margins in replay",
            )
        if name == "oracle":
            cmd.add_argument("--case", nargs=2, type=int, metavar=("PROFILE", "REP"))
        if name == "replay":
            cmd.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    try:
        require(
            sys.flags.optimize == 0,
            "benchmark checks require ordinary Python without -O",
        )
        if getattr(args, "case", None):
            k, profile, rep = (
                (20, *args.case) if args.command == "oracle" else args.case
            )
            require(
                k in SIZES and profile in range(3) and rep in range(20),
                "invalid frozen case key",
            )
        if args.command == "summary":
            print(json.dumps(check_archive(), indent=2))
        elif args.command == "verify":
            print(json.dumps(verify_archive(args.workers), indent=2))
        elif args.command == "manifest":
            write_rows(args.output, ("K", "profile", "rep", "margin"), manifest())
        elif args.command == "generate":
            from .generator import make

            c = make(k, profile, rep)
            write_rows(
                args.output,
                ("record_id", "score_a", "score_b", "positive", "eligible"),
                (
                    (i, float(a), float(b), int(y), int(e))
                    for i, (a, b, y, e) in enumerate(zip(c.a, c.b, c.core, c.candidate))
                ),
            )
        elif args.command == "replay":
            # Spawn fresh single-thread workers. Sampling uses psutil on each host.
            for name in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ):
                os.environ[name] = "1"
            from ._worker import jobs, replay

            require(args.workers > 0, "workers must be positive")
            tasks = jobs()
            if args.case:
                tasks = [t for t in tasks if t[:3] == tuple(args.case)]
            replay(args.output, tasks, args.workers)
        else:
            pairs = (
                [args.case]
                if args.case
                else ((p, r) for p in range(3) for r in range(20))
            )
            write_rows(
                args.output,
                (
                    "profile",
                    "rep",
                    "margin",
                    "subsets",
                    "minimum",
                    "feasible",
                    "status",
                ),
                oracle_rows(pairs),
            )
    except (ValueError, OSError, RuntimeError, AssertionError) as exc:
        p.exit(1, f"Benchmark did not complete: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
