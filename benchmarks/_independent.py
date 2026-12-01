"""Certificate replay independent of the solver, its coefficients and its bounds."""

import json
import time
from fractions import Fraction as F
import numpy as np
from .generator import make

Q = 10**9


def data(score, y, ids):
    levels, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    ends = counts[::-1].cumsum()[::-1]
    hits = np.bincount(inv[y], minlength=len(counts))
    prefix = hits[::-1].cumsum()[::-1]
    suffix = F(0)
    linear = []
    for j in range(len(counts)):
        if hits[j]:
            suffix += F(int(hits[j]), int(ends[j]))
        linear.append(suffix + F(int(1 + prefix[j]), int(ends[j])))
    base = sum(
        (F(int(hits[j] * prefix[j]), int(ends[j])) for j in np.flatnonzero(hits)), F()
    )
    return (base, [linear[i] for i in inv[ids]], ends[inv[ids]], inv, ends)


def direct(rank, ref):
    inv, ends = rank
    h = np.bincount(inv[ref], minlength=len(ends))
    cum = h[::-1].cumsum()[::-1]
    return sum(
        (F(int(h[j] * cum[j]), int(ends[j])) for j in np.flatnonzero(h)), F()
    ) / int(ref.sum())


def ceilq(x):
    return -((-Q * x.numerator) // x.denominator)


def credits(p):
    k = len(p)
    others = p[~np.eye(k, dtype=bool)].reshape(k, k - 1)
    return np.column_stack(
        (np.zeros(k, np.int64), np.sort(others, axis=1)[:, ::-1].cumsum(axis=1))
    )


def proof(b, v, p, k, weak, until, pivot, known=None):
    if time.monotonic() > until:
        raise TimeoutError
    n = len(v)
    ex = lambda val: val < 0 if weak else val <= 0
    if k == 0:
        return ex(b)
    if k == n:
        return ex(2 * b + 2 * int(v.sum()) + int(p.sum()))
    if k < 0 or k > n:
        return True
    if known is None:
        if k == 1:
            scores = 2 * v
        else:
            others = p[~np.eye(n, dtype=bool)].reshape(n, n - 1)
            scores = 2 * v + np.partition(others, n - k, axis=1)[:, n - k :].sum(axis=1)
    else:
        scores = 2 * v + known[:, k - 1]
    perm = np.argsort(scores)[::-1]
    keep = perm[:k]
    drop = perm[k:]
    cap = 2 * b + int(scores[keep].sum())
    if ex(cap):
        return True
    inc = keep[[ex(cap - int(scores[i]) + int(scores[drop[0]])) for i in keep]]
    exc = drop[[ex(cap - int(scores[keep[-1]]) + int(scores[i])) for i in drop]]

    def sub(ii, ee):
        free = np.ones(n, bool)
        free[ii] = False
        free[ee] = False
        off = b + int(v[ii].sum()) + int(p[np.ix_(ii, ii)].sum()) // 2
        return proof(
            off,
            v[free] + p[np.ix_(free, ii)].sum(axis=1),
            p[np.ix_(free, free)],
            k - len(ii),
            weak,
            until,
            pivot,
        )

    if len(inc) or len(exc):
        return sub(inc, exc)
    j = keep[pivot]
    one = np.array([j])
    none = np.array([], int)
    return sub(one, none) and sub(none, one)


def one(task):
    (k, pr, rep), rows = task
    c = make(k, pr, rep)
    ids = np.flatnonzero(c.candidate)
    a = data(c.a, c.core, ids)
    b = data(c.b, c.core, ids)
    if a[0] > b[0]:
        a, b = b, a
    assert a[0] < b[0]
    count = int(c.core.sum())
    rawbase = a[0] - b[0]
    rawlin = [u - v for u, v in zip(a[1], b[1])]
    xa, xb = a[2], b[2]
    da = np.maximum.outer(xa, xa)
    db = np.maximum.outer(xb, xb)
    na = 1 + np.equal.outer(xa, xa)
    nb = 1 + np.equal.outer(xb, xb)
    pair = -np.floor_divide(-Q * (na * db - nb * da), da * db)
    np.fill_diagonal(pair, 0)
    assert (
        2 * (abs(ceilq(rawbase)) + k * max(map(lambda x: abs(ceilq(x)), rawlin)))
        + k * k * int(abs(pair).max())
        < 2**62
    )
    cr = None
    cache = {}
    res = []
    for margin in (0, 0.005):
        group = [r for r in rows if float(r["margin"]) == margin]
        assert len(group) == 4
        theta = F(str(margin))
        s = next(r for r in group if r["method"] == "specialized")
        nw = 0
        for r in group:
            assert int(r["baseline_positives"]) == count
            if not r["witness_rows"]:
                assert (
                    r["verified_witness"] != "True"
                    and not r["exact_oriented_witness_gap"]
                )
                continue
            idx = tuple(sorted(json.loads(r["witness_rows"])))
            assert (
                len(set(idx)) == len(idx) == int(r["upper"])
                and all(type(i) is int and 0 <= i < len(c.a) for i in idx)
                and c.candidate[list(idx)].all()
            )
            if idx not in cache:
                y = c.core.copy()
                y[list(idx)] = True
                cache[idx] = direct(a[3:], y) - direct(b[3:], y)
            d = cache[idx]
            assert (d >= theta if margin else d > 0) and d == F(
                r["exact_oriented_witness_gap"]
            )
            assert r["verified_witness"] == "True"
            nw += 1
        st = s["status"]
        lim = k if st == "impossible" else (int(s["lower"]) - 1 if s["lower"] else -1)
        if st == "exact":
            assert s["lower"] == s["upper"] and s["verified_witness"] == "True"
        if st == "bounded":
            assert 0 < int(s["lower"]) < int(s["upper"])
        if st == "timeout":
            lim = -1
        missed = []
        if lim >= 0:
            if cr is None:
                cr = credits(pair)
            off = ceilq(rawbase - count * theta)
            v = np.array([ceilq(t - theta) for t in rawlin], np.int64)
            for m in range(lim + 1):
                for pi, sec in ((0, 2.5), (-1, 2.5)):
                    try:
                        ok = proof(
                            off, v, pair, m, bool(theta), time.monotonic() + sec, pi, cr
                        )
                        break
                    except TimeoutError:
                        ok = False
                if not ok:
                    missed.append(m)
        res.append(
            dict(
                K=k,
                profile=pr,
                rep=rep,
                margin=margin,
                specialized=st,
                lower=s["lower"],
                upper=s["upper"],
                verified_witnesses_all_methods=nw,
                exclusions_checked_through=lim,
                unconfirmed_sizes=json.dumps(missed),
                HiGHS=next(r["status"] for r in group if r["method"] == "HiGHS"),
                greedy=next(r["status"] for r in group if r["method"] == "greedy"),
                random=next(r["status"] for r in group if r["method"] == "random"),
            )
        )
    return res
