"""Frozen comparators. The MILP optimization returns numerical solver statuses."""

from fractions import Fraction
import json
import math
import time
import warnings
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.metrics import average_precision_score
from ecg_reference_audit._frozen import SCALE, analyze, coefficients
from .oracle import Thresholds

CFG = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
BUDGET = CFG["budget_seconds_per_method"]


def highs(case, delta, start):
    """Minimize candidate count under the outward upper AP polynomial, using binary-continuous products."""
    core, candidate = case.core, case.candidate
    k = int(candidate.sum())
    ga = average_precision_score(core, case.a) - average_precision_score(core, case.b)
    if abs(ga) < 1e-13:
        return {"status": "initial_tie", "rows": []}
    a, b = (case.a, case.b) if ga < 0 else (case.b, case.a)
    w = np.ones(len(core), dtype=np.int64)
    upper = coefficients(a, core, candidate, w, SCALE)[1]
    lower = coefficients(b, core, candidate, w, SCALE)[0]
    c, l, p = [x - y for x, y in zip(upper, lower)]
    margin = int(round(delta * SCALE))
    c = (int(c) - margin * int(core.sum())) / SCALE
    l = (l - margin) / SCALE
    # One triangular sum per candidate avoids a binary product variable per pair.
    h = sparse.csr_array(np.triu(p, 1) / SCALE)
    lb = np.asarray(h.minimum(0).sum(axis=1)).ravel()
    ub = np.asarray(h.maximum(0).sum(axis=1)).ravel()
    il, iu = sparse.diags_array(lb), sparse.diags_array(ub)
    eye = sparse.eye_array(k)
    rows = sparse.vstack(
        (
            sparse.hstack((-iu, eye)),
            sparse.hstack((il, -eye)),
            sparse.hstack((-h - il, eye)),
            sparse.hstack((h + iu, -eye)),
            sparse.csr_array(np.r_[-l, -np.ones(k)][None, :]),
        ),
        format="csc",
    )
    upper_rhs = np.r_[np.zeros(2 * k), -lb, ub, c - (1 / SCALE if margin == 0 else 0)]
    options = {
        "time_limit": max(0.001, BUDGET - (time.perf_counter() - start) - 0.3),
        "mip_rel_gap": 0.0,
        "threads": 1,
        "presolve": True,
    }
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Unrecognized options detected.*threads.*",
            category=RuntimeWarning,
        )
        res = milp(
            np.r_[np.ones(k), np.zeros(k)],
            integrality=np.r_[np.ones(k, int), np.zeros(k, int)],
            bounds=Bounds(np.r_[np.zeros(k), lb], np.r_[np.ones(k), ub]),
            constraints=LinearConstraint(rows, -np.inf, upper_rhs),
            options=options,
        )
    dual = getattr(res, "mip_dual_bound", None)
    witness = None
    if res.x is not None:
        x = np.asarray(res.x[:k])
        if np.max(np.abs(x - np.rint(x))) < 1e-5:
            witness = np.flatnonzero(candidate)[x > 0.5].tolist()
    status = {
        0: "numeric_optimum",
        1: "solver_limit",
        2: "numeric_infeasible",
        3: "unbounded",
        4: "solver_error",
    }.get(res.status, "other")
    return dict(
        status=status,
        rows=witness,
        lower=max(0, int(math.ceil(float(dual) - 1e-6)))
        if dual is not None and np.isfinite(dual)
        else None,
        solver_message=str(res.message),
        mip_nodes=int(res.mip_node_count)
        if getattr(res, "mip_node_count", None) is not None
        else None,
    )


def terms(rank, core, eligible):
    """Add one candidate's own precision and its effect on previously positive records."""
    end = len(rank) - np.searchsorted(np.sort(rank), rank, side="left")
    dp, dc = end[core], end[eligible]
    constant = (np.searchsorted(np.sort(dp), dp, side="right") / dp).sum()
    singles = (1 + (dp[None, :] <= dc[:, None]).sum(axis=1)) / dc
    singles += ((dp[None, :] >= dc[:, None]) / dp[None, :]).sum(axis=1)
    ordered = (dc[None, :] <= dc[:, None]) / dc[:, None]
    pairs = ordered + ordered.T
    np.fill_diagonal(pairs, 0.0)
    return constant, singles, pairs


def gap(case, rows):
    ref = case.core.copy()
    ref[np.asarray(rows, int)] = True
    return (
        Thresholds(case.a).numerator(ref) - Thresholds(case.b).numerator(ref)
    ) / int(ref.sum())


def heuristic(case, delta, method, randseed):
    start = float(
        Thresholds(case.a).numerator(case.core)
        - Thresholds(case.b).numerator(case.core)
    )
    if start == 0:
        return dict(status="initial_tie", rows=None)
    sign = 1 if start < 0 else -1
    base, lin, pair = [
        sign * (u - v)
        for u, v in zip(
            terms(case.a, case.core, case.candidate),
            terms(case.b, case.core, case.candidate),
        )
    ]
    ids = np.flatnonzero(case.candidate)
    n = int(case.core.sum())
    rng = np.random.default_rng(randseed)
    best = None
    examined = 0
    for it in range(1 if method == "greedy" else CFG["random_permutations"]):
        order = rng.permutation(len(ids)) if method == "random" else None
        val = base
        gain = lin.copy()
        used = []
        end = len(ids) if best is None else len(best) - 1
        for m in range(1, end + 1):
            j = int(np.argmax(gain)) if order is None else int(order[m - 1])
            val += gain[j]
            used.append(j)
            examined += 1
            slack = val / (n + m) - delta
            if (
                slack > 1e-11
                or abs(slack) <= 1e-11
                and (
                    sign * gap(case, ids[used]) >= Fraction(str(delta))
                    if delta
                    else sign * gap(case, ids[used]) > 0
                )
            ):
                best = ids[used].tolist()
                break
            gain += pair[:, j]
            gain[j] = -np.inf
    return dict(
        status="heuristic_witness" if best else "unresolved",
        rows=best,
        examined_prefixes=examined,
    )


def solve(case, method, margin, key):
    if method == "specialized":
        result = analyze(
            case.a,
            case.b,
            case.core,
            case.candidate,
            delta=margin,
            limit=CFG["specialized_nodes_per_cardinality"],
            detail=True,
        )
        return dict(
            status=result["status"],
            lower=result.get("lower"),
            rows=result.get("witness_rows"),
            nodes=sum(row[2] for row in result.get("refinements", [])),
        )
    if method == "HiGHS":
        res = highs(case, margin, time.perf_counter())
        return dict(
            status=res["status"],
            rows=res.get("rows"),
            numeric_lower=res.get("lower"),
            nodes=res.get("mip_nodes"),
        )
    return heuristic(case, margin, method, np.random.SeedSequence([91234, *key]))
