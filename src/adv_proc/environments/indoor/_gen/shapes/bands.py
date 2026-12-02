"""Shared helpers for the class subspaces: weighted bands over ``[0, 1]`` and scalar maps."""

from __future__ import annotations

import math

# --------------------------------------------------------------------- primitives
def unit(name: str, value: float) -> float:
    """Validate and return a coordinate that must lie in ``[0, 1]``."""
    v = float(value)
    if not (0.0 <= v <= 1.0):
        raise ValueError(f"{name} must lie in [0, 1], got {v!r}")
    return v


def lerp(t: float, lo: float, hi: float) -> float:
    """``t in [0,1] -> [lo, hi]``, affine and endpoint-exact."""
    return lo + (hi - lo) * float(t)


def _normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def clip_gaussian_quantile(
    t: float, mu: float, sd: float, lo: float, hi: float, eps: float = 0.0
) -> float:
    """``t in [0,1] -> [lo, hi]``: the quantile function of Infinigen's ``clip_gaussian``.

    That is the inverse CDF of ``N(mu, sd)`` truncated to ``[lo, hi]``, by float64
    bisection. ``t`` is first clamped to ``[eps, 1 - eps]``; the tied map uses ``eps = 0``.
    """
    t = min(max(float(t), eps), 1.0 - eps)
    if t <= 0.0:
        return float(lo)
    if t >= 1.0:
        return float(hi)
    f_lo = _normal_cdf((lo - mu) / sd)
    p = f_lo + t * (_normal_cdf((hi - mu) / sd) - f_lo)
    a, b = float(lo), float(hi)
    for _ in range(200):
        m = 0.5 * (a + b)
        if m <= a or m >= b:
            break
        if _normal_cdf((m - mu) / sd) < p:
            a = m
        else:
            b = m
    return b


def regions(weights) -> tuple[tuple[float, float], ...]:
    """Consecutive ``[lo, hi)`` intervals tiling ``[0, 1]`` with widths ``weights / sum``."""
    w = [float(x) for x in weights]
    if not w or any(x <= 0.0 for x in w):
        raise ValueError(f"weights must be a non-empty sequence of positives, got {w!r}")
    total = sum(w)
    out = []
    lo = 0.0
    for i, x in enumerate(w):
        hi = 1.0 if i == len(w) - 1 else lo + x / total
        out.append((lo, hi))
        lo = hi
    return tuple(out)


def region_of(beta: float, bands) -> tuple[int, float]:
    """Locate ``beta`` in ``bands`` -> ``(index, local)``, ``local`` its position in the band.

    ``beta == 1.0`` lands in the last band.
    """
    b = unit("beta", beta)
    for i, (lo, hi) in enumerate(bands):
        if b < hi or i == len(bands) - 1:
            width = hi - lo
            return i, 0.0 if width <= 0.0 else min(1.0, (b - lo) / width)
    raise AssertionError("unreachable: bands tile [0, 1]")  # pragma: no cover


#: Mapping version recorded in every ``ShapeSpec.source``.
MAP_VERSION = "tied_v2"
