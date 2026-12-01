"""Read-only accounting and independent proof replay for the synthetic archive."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from itertools import product
from pathlib import Path

RESULTS = Path(__file__).with_name("results")
SIZES = (20, 50, 100, 250, 500, 1000)
MARGINS = ("0", "0.005")
METHODS = ("specialized", "HiGHS", "greedy", "random")
DIGESTS = {
    "benchmark_raw.csv": "bc718f7020df59693823ac54738d012c1a335cf0260258ae036eeaa3483dc172",
    "specialized_720.csv": "e8e8b6eebab19ef6c60466142339f4b3db4a2aa9bc390e58f1bf7af2fb641c81",
    "ground_truth_K20.csv": "86a02ab9e23a04606d728c17ff64d257be50b90c113eb5702fb79986880e0609",
    "verification_720.csv": "72dd7eb431ac900e11aaebfdf0f5237c91279f0023a08ead270d62674235ed10",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def case_key(row):
    return int(row["K"]), int(row["profile"]), int(row["rep"]), str(row["margin"])


def manifest():
    return product(SIZES, range(3), range(20), MARGINS)


def check_archive(root=RESULTS):
    for name, expected in DIGESTS.items():
        require(
            hashlib.sha256((root / name).read_bytes()).hexdigest() == expected,
            f"file digest differs: {name}",
        )
    raw = read_rows(root / "benchmark_raw.csv")
    spec = [r for r in raw if r["method"] == "specialized"]
    require(
        spec == read_rows(root / "specialized_720.csv"),
        "specialized projection differs",
    )
    keyset = set(manifest())
    require(
        Counter((*case_key(r), r["method"]) for r in raw)
        == Counter((*k, m) for k in keyset for m in METHODS),
        "case/method grid differs",
    )
    verified = read_rows(root / "verification_720.csv")
    require(
        Counter(case_key(r) for r in verified) == Counter(keyset),
        "proof index grid differs",
    )
    index = {case_key(r): r for r in verified}
    for row in raw:
        name = row["method"]
        ref = index[case_key(row)]
        require(row["status"] == ref[name], "method status differs from audit index")
        if name == "specialized":
            require(
                all(row[col] == ref[col] for col in ("lower", "upper")), "bounds differ"
            )
            require(ref["unconfirmed_sizes"] == "[]", "unconfirmed archived exclusion")
    oracle = read_rows(root / "ground_truth_K20.csv")
    require(
        Counter((int(r["profile"]), int(r["rep"]), r["margin"]) for r in oracle)
        == Counter(product(range(3), range(20), MARGINS)),
        "K20 grid differs",
    )
    for r in oracle:
        s = index[(20, int(r["profile"]), int(r["rep"]), r["margin"])]
        require(
            int(r["subsets"]) == 2**20
            and r["status"] == s["specialized"]
            and r["minimum"] == s["upper"],
            "exhaustive K20 comparison differs",
        )
    statuses = Counter(r["status"] for r in spec)
    require(
        statuses == {"exact": 484, "impossible": 63, "bounded": 10, "timeout": 163},
        "specialized outcome counts differ",
    )
    witness_counts = Counter(
        r["method"] for r in raw if r["verified_witness"] == "True"
    )
    require(
        sum(witness_counts.values())
        == sum(int(r["verified_witnesses_all_methods"]) for r in verified),
        "witness accounting differs",
    )
    return dict(
        case_margins=len(keyset),
        method_runs=len(raw),
        specialized=dict(statuses),
        certified_outcomes=statuses["exact"] + statuses["impossible"],
        archived_witnesses_by_method=dict(witness_counts),
        exhaustive_rows=len(oracle),
    )


def verify_archive(workers=3, root=RESULTS):
    """Reconstruct generated data, rescore every saved witness and reprove reported exclusions."""
    from ._independent import one

    require(__debug__, "proof checks require ordinary Python; remove -O/PYTHONOPTIMIZE")
    require(workers > 0, "workers must be positive")
    summary = check_archive(root)
    groups = defaultdict(list)
    for row in read_rows(root / "benchmark_raw.csv"):
        groups[case_key(row)[:3]].append(row)
    expected = {case_key(row): row for row in read_rows(root / "verification_720.csv")}
    checked = 0
    excluded_sizes = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for pair in pool.map(one, sorted(groups.items())):
            for r in pair:
                if r["unconfirmed_sizes"] != "[]":
                    raise RuntimeError(
                        f"replay incomplete at {case_key(r)}: {r['unconfirmed_sizes']}"
                    )
                ref = expected[case_key(r)]
                require(
                    all(str(v) == ref[k] for k, v in r.items()),
                    "replay differs from frozen index",
                )
                excluded_sizes += max(0, int(r["exclusions_checked_through"]) + 1)
                checked += 1
    require(checked == len(expected), "incomplete proof replay")
    return dict(
        **summary,
        replayed_case_margins=checked,
        excluded_cardinalities_checked=excluded_sizes,
        witnesses_rescored=sum(summary["archived_witnesses_by_method"].values()),
    )
