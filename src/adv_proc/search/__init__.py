"""Strategies that maximise `f`, which maps (n, d) points in [0,1]^d to (n,) scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Result:
    x: np.ndarray      # best point
    score: float       # f(x)
    evals: int         # rows passed to f
    trace: np.ndarray  # (rows so far, max so far) after each optimizer step


from .cmaes import cmaes  # noqa: E402
from .de import de  # noqa: E402
from .direct_scipy import direct_l  # noqa: E402
from .ga import ga  # noqa: E402
from .turbo import turbo  # noqa: E402
from .uniform import uniform  # noqa: E402

__all__ = ["Result", "cmaes", "de", "direct_l", "ga", "turbo", "uniform"]
