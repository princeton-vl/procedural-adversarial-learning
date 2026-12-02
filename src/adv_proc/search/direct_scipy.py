from __future__ import annotations

from collections.abc import Callable
import time

import numpy as np
from scipy.optimize import Bounds, direct

from . import Result

EPS = 1e-4
LOG_EVERY = 10_000


def direct_l(d: int, f: Callable[[np.ndarray], np.ndarray], budget: int) -> Result:
    """Maximise `f` over [0,1]^d with DIRECT-L, using at most `budget` evaluations."""
    used = 0
    best_so_far = -np.inf
    trace: list[tuple[int, float]] = []

    def objective(x: np.ndarray) -> float:
        nonlocal used, best_so_far
        used += 1
        if used % LOG_EVERY == 0:
            print(f"  {used} evaluations  [{time.strftime('%H:%M:%S')}]", flush=True)
        y = float(f(x[None, :])[0])
        best_so_far = max(best_so_far, y)
        return -y

    def step(_: np.ndarray) -> None:
        trace.append((used, best_so_far))

    res = direct(
        objective,
        Bounds([0.0] * d, [1.0] * d),
        eps=EPS,
        maxfun=budget,
        maxiter=budget,
        locally_biased=True,
        vol_tol=0.0,
        len_tol=0.0,
        callback=step,
    )
    if not trace or trace[-1][0] != used:
        trace.append((used, best_so_far))

    return Result(x=res.x, score=-res.fun, evals=res.nfev,
                  trace=np.asarray(trace, dtype=np.float64))
