from __future__ import annotations

from collections.abc import Callable

import numpy as np

from . import Result

SEED = 24680  # differs from the test set's seed
BATCH = 8192


def uniform(d: int, f: Callable[[np.ndarray], np.ndarray], budget: int) -> Result:
    """Maximise `f` over [0,1]^d with `budget` i.i.d. uniform samples."""
    rng = np.random.default_rng(SEED)
    best_x, best_y = None, -np.inf
    trace: list[tuple[int, float]] = []
    for start in range(0, budget, BATCH):
        n = min(BATCH, budget - start)
        x = rng.random((n, d), dtype=np.float32)
        y = np.asarray(f(x), dtype=np.float64)
        i = int(np.argmax(y))
        if y[i] > best_y:
            best_x, best_y = x[i].copy(), float(y[i])
        trace.append((start + n, best_y))
    return Result(x=best_x, score=best_y, evals=budget,
                  trace=np.asarray(trace, dtype=np.float64))
