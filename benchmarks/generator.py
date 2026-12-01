"""Frozen synthetic cohort construction. Row numbers index generated arrays."""

import math
from dataclasses import dataclass
import numpy as np


@dataclass
class Case:
    a: np.ndarray
    b: np.ndarray
    core: np.ndarray
    candidate: np.ndarray


def make(k, profile, rep):
    rng = np.random.default_rng(np.random.SeedSequence([20261201, k, profile, rep]))
    n = 4 * k
    prev, rho, step, shift = [
        (0.1, 0.2, 0, (1.1, -0.2)),
        (0.2, 0.75, 0.5, (0.1, 0.4)),
        (0.3, -0.35, 1, (0.55, 0.05)),
    ][profile]
    if profile == 0:
        z, e = rng.normal(size=(2, n))
    elif profile == 1:
        z, e = rng.standard_t(4, size=(2, n)) / math.sqrt(2)
    else:
        z, e = (rng.lognormal(0, 0.7, size=(2, n)) - math.exp(0.7**2 / 2)) * rng.choice(
            [-1, 1], size=(2, n)
        )
    order = rng.permutation(n)
    core = np.zeros(n, bool)
    cand = np.zeros(n, bool)
    core[order[: round(prev * n)]] = True
    cand[order[round(prev * n) : round(prev * n) + k]] = True
    a = z + 0.45 * core + shift[0] * cand
    b = rho * z + math.sqrt(1 - rho * rho) * e + 0.85 * core + shift[1] * cand
    if step:
        a, b = np.rint(a / step) * step, np.rint(b / step) * step
    return Case(a, b, core, cand)
