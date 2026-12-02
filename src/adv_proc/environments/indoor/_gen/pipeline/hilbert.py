"""2-D Hilbert curve index -> grid coordinate, matching the classic Wikipedia
`d2xy` reference implementation.

The grid is ``n x n`` with ``n = 2**order``.  Index ``d`` runs over ``[0, n*n)``.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

__all__ = ["d2xy", "hilbert_order_cells", "grid_size"]


def grid_size(order: int) -> int:
    if order < 1:
        raise ValueError(f"hilbert order must be >= 1, got {order}")
    return 1 << order


def d2xy(n: int, d: int) -> tuple[int, int]:
    """Convert a Hilbert distance ``d`` to grid coordinates ``(x, y)``."""
    if not (0 <= d < n * n):
        raise ValueError(f"d={d} out of range for n={n}")
    rx = ry = 0
    x = y = 0
    t = d
    s = 1
    while s < n:
        rx = 1 & (t // 2)
        ry = 1 & (t ^ rx)
        x, y = _rot(s, x, y, rx, ry)
        x += s * rx
        y += s * ry
        t //= 4
        s *= 2
    return x, y


def _rot(n: int, x: int, y: int, rx: int, ry: int) -> tuple[int, int]:
    if ry == 0:
        if rx == 1:
            x = n - 1 - x
            y = n - 1 - y
        x, y = y, x
    return x, y


@lru_cache(maxsize=None)
def hilbert_order_cells(order: int) -> np.ndarray:
    """``(n*n, 2)`` int array: row ``d`` holds the ``(x, y)`` cell at distance ``d``.

    The cached array is read-only.
    """
    n = grid_size(order)
    out = np.empty((n * n, 2), dtype=np.int32)
    for d in range(n * n):
        out[d] = d2xy(n, d)
    out.setflags(write=False)
    return out
