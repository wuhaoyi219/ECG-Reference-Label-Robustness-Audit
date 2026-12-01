"""Time-limited warmed worker; regeneration budgets are hardware dependent."""

import csv
import itertools
import json
import multiprocessing as mp
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from threading import Lock, local
import numpy as np
import psutil
from scipy.stats import spearmanr
from .comparators import CFG, gap, solve
from .generator import make

CAP = CFG["budget_seconds_per_method"]
METHODS = ("specialized", "HiGHS", "greedy", "random")
tls = local()
processes = []
lock = Lock()


def rss(pid):
    return psutil.Process(pid).memory_info().rss / 2**20


def child(conn):
    conn.send("started")
    while True:
        task = conn.recv()
        if task is None:
            return
        k, p, s, margin, method = task
        case = make(k, p, s)
        conn.send("ready")
        conn.recv()
        tic = time.perf_counter()
        try:
            result = solve(case, method, margin, [k, p, s])
        except Exception as e:
            result = {"status": "error", "error": repr(e), "rows": None}
        conn.send((time.perf_counter() - tic, result))


def timed(task):
    if not getattr(tls, "proc", None) or not tls.proc.is_alive():
        ctx = mp.get_context("spawn")
        conn, c = ctx.Pipe()
        proc = ctx.Process(target=child, args=(c,), daemon=True)
        proc.start()
        c.close()
        with lock:
            processes.append((proc, conn))
        if not conn.poll(180) or conn.recv() != "started":
            raise RuntimeError("worker setup")
        tls.proc = proc
        tls.conn = conn
    proc, conn = tls.proc, tls.conn
    conn.send(task)
    if not conn.poll(120) or conn.recv() != "ready":
        raise RuntimeError("case setup")
    initial = rss(proc.pid)
    peak = initial
    tic = time.perf_counter()
    conn.send(True)
    while True:
        peak = max(peak, rss(proc.pid))
        if conn.poll(0.003):
            elapsed, r = conn.recv()
            if elapsed > CAP:
                elapsed, r = CAP, dict(status="timeout", rows=None)
            break
        if time.perf_counter() - tic >= CAP:
            elapsed, r = CAP, dict(status="timeout", rows=None)
            proc.terminate()
            proc.join()
            conn.close()
            break
    k, p, rep, margin, method = task
    case = make(k, p, rep)
    rows = r.get("rows")
    valid = False
    witnessgap = ""
    if rows:
        assert len(set(rows)) == len(rows) and case.candidate[rows].all()
        g0 = gap(case, [])
        d = gap(case, rows) * (1 if g0 < 0 else -1)
        valid = bool(d >= Fraction(str(margin))) if margin else bool(d > 0)
        witnessgap = str(d)
        if not valid:
            if method != "HiGHS":
                raise ValueError((method, task, "invalid witness"))
            r["status"] = "numerical_witness_rejected"
            rows = None
    assert r["status"] != "error", r
    guaranteed_lower = r.get("lower") if method == "specialized" else None
    upper = len(rows) if rows else None
    if guaranteed_lower is None and r["status"] not in ("initial_tie", "impossible"):
        guaranteed_lower = 1
    return dict(
        K=k,
        profile=p,
        rep=rep,
        margin=margin,
        method=method,
        status=r["status"],
        runtime_s=round(elapsed, 6),
        peak_working_set_MiB=round(peak, 3),
        initial_working_set_MiB=round(initial, 3),
        nodes=r.get("nodes"),
        lower=guaranteed_lower,
        upper=upper,
        integer_gap=(
            upper - guaranteed_lower
            if upper is not None and guaranteed_lower is not None
            else None
        ),
        HiGHS_numeric_lower=r.get("numeric_lower"),
        verified_witness=valid,
        witness_rows=json.dumps(rows) if rows else "",
        exact_oriented_witness_gap=witnessgap,
        prefixes=r.get("examined_prefixes"),
        baseline_positives=int(case.core.sum()),
        tied_fraction_A=1 - len(np.unique(case.a)) / len(case.a),
        tied_fraction_B=1 - len(np.unique(case.b)) / len(case.b),
        candidate_spearman=float(
            spearmanr(case.a[case.candidate], case.b[case.candidate]).statistic
        ),
    )


def jobs():
    return list(
        itertools.product(
            CFG["K"], range(3), range(CFG["replicates"]), CFG["margins"], METHODS
        )
    )


def replay(path, tasks=None, workers=8):
    """Exclusive output; never resume into or overwrite a frozen CSV."""
    tasks = jobs() if tasks is None else list(tasks)
    np.random.default_rng(83145).shuffle(tasks)
    try:
        with (
            path.open("x", newline="", encoding="utf-8") as f,
            ThreadPoolExecutor(workers) as pool,
        ):
            writer = None
            for future in as_completed([pool.submit(timed, t) for t in tasks]):
                row = future.result()
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
    finally:
        for proc, conn in processes:
            if proc.is_alive():
                try:
                    conn.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
                proc.join(3)
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
            conn.close()
        processes.clear()
