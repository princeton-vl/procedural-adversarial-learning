from __future__ import annotations

from collections.abc import Callable

import numpy as np
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from . import Result

SEED = 1618033
POPULATION = 512  # the only change from pymoo's defaults


def ga(d: int, f: Callable[[np.ndarray], np.ndarray], budget: int) -> Result:
    """Maximise `f` over [0,1]^d with pymoo's GA (binary tournament, SBX crossover, polynomial
    mutation), stopping once `budget` evaluations are reached. Each generation is one call of `f`."""
    used = 0
    best_x, best_y = None, -np.inf
    trace: list[tuple[int, float]] = []

    class Objective(Problem):
        def __init__(self):
            super().__init__(n_var=d, n_obj=1, xl=0.0, xu=1.0)

        def _evaluate(self, x, out, *args, **kwargs):
            nonlocal used, best_x, best_y
            y = np.asarray(f(np.asarray(x, dtype=np.float32)), dtype=np.float64)
            i = int(np.argmax(y))
            if y[i] > best_y:
                best_x, best_y = np.array(x[i], dtype=np.float64), float(y[i])
            used += len(y)
            trace.append((used, best_y))
            out["F"] = -y[:, None]  # pymoo minimises

    minimize(Objective(), GA(pop_size=POPULATION), get_termination("n_eval", budget),
             seed=SEED, verbose=False)
    return Result(x=best_x, score=best_y, evals=used,
                  trace=np.asarray(trace, dtype=np.float64))
