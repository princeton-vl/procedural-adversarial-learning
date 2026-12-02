from __future__ import annotations

from collections.abc import Callable
import time

import cma
import numpy as np

from . import Result

POPSIZE = 512
SIGMA0 = 0.25
SEED = 1
RESTARTS = 9
LOG_EVERY = 10_000


def cmaes(d: int, f: Callable[[np.ndarray], np.ndarray], budget: int) -> Result:
    """Maximise `f` over [0,1]^d with IPOP-CMA-ES, using about `budget` evaluations."""
    used = 0
    best_so_far = -np.inf
    trace: list[tuple[int, float]] = []

    def objective(points: list[np.ndarray]) -> list[float]:
        nonlocal used, best_so_far
        y = np.asarray(f(np.asarray(points, dtype=float)), dtype=float)
        used += len(y)
        best_so_far = max(best_so_far, float(y.max()))
        trace.append((used, best_so_far))
        if used // LOG_EVERY > (used - len(y)) // LOG_EVERY:
            print(f"  {used} evaluations  [{time.strftime('%H:%M:%S')}]", flush=True)
        return (-y).tolist()

    _, es = cma.fmin2(
        None,
        np.full(d, 0.5),
        SIGMA0,
        {
            "popsize": POPSIZE,
            "bounds": [0.0, 1.0],
            "seed": SEED,
            "maxfevals": budget,
            "verbose": -9,
            "verb_log": 0,
            "verb_disp": 0,
            "signals_filename": "",
        },
        parallel_objective=objective,
        restarts=RESTARTS,
        incpopsize=2,
    )

    best = es.all_best[0]
    return Result(x=best.x, score=-best.f, evals=used,
                  trace=np.asarray(trace, dtype=np.float64))
