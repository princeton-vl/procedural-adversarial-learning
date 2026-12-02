from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import differential_evolution

from . import Result

SEED = 314159
POPULATION = 500  # 1e6 evaluations = 500 initial + 1,999 generations of 500


def de(d: int, f: Callable[[np.ndarray], np.ndarray], budget: int) -> Result:
    """Maximise `f` over [0,1]^d with SciPy differential evolution (best1bin, F dithered in
    (0.5, 1), CR 0.7), using `budget` evaluations. Each generation is one call of `f`."""
    used = 0
    best_x, best_y = None, -np.inf
    trace: list[tuple[int, float]] = []

    def objective(x_t: np.ndarray) -> np.ndarray:
        nonlocal used, best_x, best_y
        x = np.ascontiguousarray(x_t.T)  # SciPy passes (d, n)
        y = np.asarray(f(x), dtype=np.float64)
        i = int(np.argmax(y))
        if y[i] > best_y:
            best_x, best_y = x[i].copy(), float(y[i])
        used += len(y)
        trace.append((used, best_y))
        return -y

    init = np.random.default_rng(SEED).random((POPULATION, d))
    differential_evolution(objective, [(0.0, 1.0)] * d, init=init,
                           maxiter=budget // POPULATION - 1, seed=SEED,
                           updating="deferred", vectorized=True, polish=False,
                           tol=0.0, atol=0.0)  # zero tolerances: always spend the budget
    return Result(x=best_x, score=best_y, evals=used,
                  trace=np.asarray(trace, dtype=np.float64))
