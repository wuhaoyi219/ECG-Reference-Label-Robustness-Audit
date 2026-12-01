"""Command-line audit of fixed scores or the bundled fictitious example."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
from importlib.resources import files
import json
from pathlib import Path

from . import audit, exact_gap_bounds, exhaustive_check


def read_table(stream):
    reader = csv.DictReader(stream)
    fields = reader.fieldnames or []
    required = {"score_a", "score_b", "positive", "eligible"}
    if not required.issubset(fields) or len(fields) != len(set(fields)):
        raise ValueError("missing required CSV fields or duplicate header")
    rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError("empty table or ragged row")
    ids = (
        [r["record_id"] for r in rows]
        if "record_id" in fields
        else list(range(len(rows)))
    )
    if len(set(ids)) != len(ids) or any(
        isinstance(i, str) and not i.strip() for i in ids
    ):
        raise ValueError("record IDs must be unique and nonempty")

    def levels(column):
        values = [Decimal(r[column]) for r in rows]
        if not all(x.is_finite() for x in values):
            raise ValueError("scores must be finite decimals")
        rank = {v: i for i, v in enumerate(sorted(set(values)))}
        return [rank[x] for x in values]

    return (
        levels("score_a"),
        levels("score_b"),
        [int(r["positive"]) for r in rows],
        [int(r["eligible"]) for r in rows],
        [int(r["weight"]) for r in rows] if "weight" in fields else None,
    ), ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="user-supplied CSV")
    src.add_argument(
        "--example", action="store_true", help="use the six fictitious rows"
    )
    parser.add_argument("--margin", default="0")
    parser.add_argument("--node-limit", type=int, default=2000)
    parser.add_argument(
        "--bounds",
        action="store_true",
        help="exact attainable AP-gap extrema at every size, K <= 16",
    )
    parser.add_argument(
        "--exhaustive", action="store_true", help="also run a direct oracle, K <= 16"
    )
    args = parser.parse_args(argv)
    path = args.input or files("ecg_reference_audit.examples").joinpath(
        "six_records.csv"
    )
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            inputs, ids = read_table(stream)
        result = audit(*inputs, margin=args.margin, node_limit=args.node_limit)
        if "witness_rows" in result:
            result["witness_ids"] = [ids[i] for i in result["witness_rows"]]
        if args.exhaustive:
            result["direct_oracle"] = exhaustive_check(*inputs, margin=args.margin)
        if args.bounds:
            result["attainable_gap_bounds"] = exact_gap_bounds(*inputs)
    except (ValueError, ArithmeticError, InvalidOperation, OSError) as exc:
        parser.exit(2, f"Audit input or computation error: {exc}\n")
    print(json.dumps(result, default=str, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
