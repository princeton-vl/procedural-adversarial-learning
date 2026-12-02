"""Memoised index buffers and constant tensors keyed on small integers.

Each cached value is a pure function of its integer arguments (ring, point and loop
counts), so a cache hit returns exactly what a miss would build.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from ...vendor import fast_procfunc as fp
from .consts import _DEV, _DT

@lru_cache(maxsize=None)
def _arange(n: int) -> torch.Tensor:
    a = torch.arange(n, device=_DEV)
    a.requires_grad_(False)
    return a


@lru_cache(maxsize=None)
def _linspace01(n: int) -> torch.Tensor:
    """``torch.linspace(0, 1, n)``."""
    return torch.linspace(0.0, 1.0, n, device=_DEV, dtype=_DT)


@lru_cache(maxsize=None)
def _linspace_m11(n: int) -> torch.Tensor:
    return torch.linspace(-1.0, 1.0, n, device=_DEV, dtype=_DT)


@lru_cache(maxsize=None)
def _tube_topology(n_rail: int, m: int, count: int, caps: bool):
    """Quad + cap indices for ``count`` contiguous swept tubes of ``n_rail`` x ``m``.

    Same indices as :func:`fast_procfunc.sweep`, offset by ``n_rail * m`` per tube.
    """
    i = _arange(n_rail - 1)
    j = _arange(m)
    jn = (j + 1) % m
    a = (i[:, None] * m + j[None, :]).reshape(-1)
    b = (i[:, None] * m + jn[None, :]).reshape(-1)
    c = ((i[:, None] + 1) * m + jn[None, :]).reshape(-1)
    d = ((i[:, None] + 1) * m + j[None, :]).reshape(-1)
    q = torch.stack([a, b, c, d], -1)
    base = (_arange(count) * (n_rail * m))[:, None, None]
    quads = (q[None] + base).reshape(-1, 4)
    if not caps:
        return quads, torch.zeros((0, 3), dtype=torch.long, device=_DEV)
    j0 = _arange(m - 2) + 1
    off = (n_rail - 1) * m
    bot = torch.stack([torch.zeros_like(j0), j0 + 1, j0], -1)
    top = torch.stack([torch.full_like(j0, off), off + j0, off + j0 + 1], -1)
    cap = torch.cat([bot, top], 0)
    return quads, (cap[None] + base).reshape(-1, 3)


@lru_cache(maxsize=None)
def _grid_shell_topology(n_rows: int, n_points: int):
    """Front grid quads, reversed back-face quads and boundary rim quads of a slab."""
    q_front = fp.grid_quads(n_rows, n_points, _DEV)
    nv = n_rows * n_points
    q_back = q_front[:, [3, 2, 1, 0]] + nv
    idx = _arange(nv).reshape(n_rows, n_points)
    loop = torch.cat([idx[0, :], idx[1:, -1], idx[-1, :-1].flip(0), idx[1:-1, 0].flip(0)])
    nxt = torch.roll(loop, -1)
    q_rim = torch.stack([loop, nxt, nxt + nv, loop + nv], -1)
    return torch.cat([q_front, q_back, q_rim], 0), nv


@lru_cache(maxsize=None)
def _corner_box_topology(n0: int, n1: int, n2: int):
    """Shell topology of ``fast_procfunc.corner_box`` for per-axis vertex counts.

    Returns ``(ii, jj, kk, quads)``; ``ii/jj/kk`` are per-shell-vertex axis indices.
    """
    n = (n0, n1, n2)
    ii, jj, kk = torch.meshgrid(_arange(n0), _arange(n1), _arange(n2), indexing="ij")
    on_shell = (
        (ii == 0) | (ii == n0 - 1) | (jj == 0) | (jj == n1 - 1) | (kk == 0) | (kk == n2 - 1)
    )
    lin = (ii * n1 + jj) * n2 + kk
    keep = lin[on_shell]
    remap = torch.full((n0 * n1 * n2,), -1, dtype=torch.long, device=_DEV)
    remap[keep] = _arange(keep.shape[0])
    si, sj, sk = ii[on_shell], jj[on_shell], kk[on_shell]

    quads = []

    def face(fixed_axis: int, at_max: bool):
        axes = [a for a in range(3) if a != fixed_axis]
        na, nb = n[axes[0]], n[axes[1]]
        A, B = torch.meshgrid(_arange(na - 1), _arange(nb - 1), indexing="ij")
        f = n[fixed_axis] - 1 if at_max else 0

        def lin_of(a, b):
            coord = [0, 0, 0]
            coord[fixed_axis] = torch.full_like(a, f)
            coord[axes[0]] = a
            coord[axes[1]] = b
            return (coord[0] * n1 + coord[1]) * n2 + coord[2]

        c00 = remap[lin_of(A, B).reshape(-1)]
        c10 = remap[lin_of(A + 1, B).reshape(-1)]
        c11 = remap[lin_of(A + 1, B + 1).reshape(-1)]
        c01 = remap[lin_of(A, B + 1).reshape(-1)]
        order = [c00, c10, c11, c01] if at_max else [c00, c01, c11, c10]
        quads.append(torch.stack(order, -1))

    for ax in range(3):
        face(ax, False)
        face(ax, True)
    return si, sj, sk, torch.cat(quads, 0)


@lru_cache(maxsize=None)
def _corner_box_frac(n_axis: int, even_max: int) -> torch.Tensor:
    """``(arange(n) - 1) / (even_max - 1)`` from ``corner_box.axis_coords``."""
    idx = torch.arange(n_axis, device=_DEV, dtype=_DT)
    em = torch.as_tensor(float(even_max), device=_DEV, dtype=_DT)
    return (idx - 1.0) / (em - 1.0)


@lru_cache(maxsize=None)
def _corner_box_masks(n_axis: int):
    idx = torch.arange(n_axis, device=_DEV, dtype=_DT)
    return (idx == n_axis - 1).to(_DT) - (idx == 0).to(_DT)


@lru_cache(maxsize=None)
def _circle_profile12() -> torch.Tensor:
    return fp.circle_profile(12, 0.5, _DEV, _DT)


@lru_cache(maxsize=None)
def _fillet_arc(arc_samples: int):
    """``cos``/``sin`` of the four corner arcs of ``filleted_quad_profile``."""
    start_ang = torch.tensor(
        [-np.pi / 2, 0.0, np.pi / 2, np.pi], device=_DEV, dtype=_DT
    )
    a = torch.linspace(0.0, np.pi / 2, arc_samples, device=_DEV, dtype=_DT)
    ang = start_ang[:, None] + a[None, :]
    return torch.cos(ang), torch.sin(ang)


def _tris(q: torch.Tensor) -> torch.Tensor:
    return fp.quads_to_tris(q)
