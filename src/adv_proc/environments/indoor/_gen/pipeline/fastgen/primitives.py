"""Batched geometry primitives with a leading batch dimension."""

from __future__ import annotations

import torch

from ...vendor import fast_procfunc as fp
from .consts import _DEV, _DT
from .topology import _corner_box_frac, _corner_box_masks, _corner_box_topology, _fillet_arc, _linspace01

def _col(vals, dtype=_DT) -> torch.Tensor:
    """float64 python scalars -> a ``(B,)`` float32 tensor (one rounding, as in ``_t``)."""
    return torch.tensor(vals, device=_DEV, dtype=dtype)


def _bezier_b(p0, h0, h1, p1, resolution: int) -> torch.Tensor:
    """Batched procfunc ``bezier_segment``; ``p*`` are ``(B, 3)``."""
    t = _linspace01(resolution + 1)[None, :, None]
    mt = 1.0 - t
    return (
        mt**3 * p0[:, None]
        + 3 * mt**2 * t * h0[:, None]
        + 3 * mt * t**2 * h1[:, None]
        + t**3 * p1[:, None]
    )


def _arclength_b(pts: torch.Tensor) -> torch.Tensor:
    seg = torch.linalg.norm(pts[:, 1:] - pts[:, :-1], dim=-1)
    return torch.cat([torch.zeros_like(seg[:, :1]), seg.cumsum(-1)], -1)


def _interp_b(pts, s, target):
    """Batched procfunc ``_interp_polyline``.  ``target`` is ``(B, K)``."""
    idx = torch.searchsorted(s.contiguous(), target.contiguous(), right=True)
    idx = idx.clamp(1, pts.shape[1] - 1)
    s0 = torch.gather(s, 1, idx - 1)
    s1 = torch.gather(s, 1, idx)
    w = ((target - s0) / (s1 - s0).clamp(min=1e-12))[..., None]
    e = idx[..., None].expand(-1, -1, 3)
    p0 = torch.gather(pts, 1, e - 1)
    p1 = torch.gather(pts, 1, e)
    return p0 * (1 - w) + p1 * w


def _resample_b(pts: torch.Tensor, count: int) -> torch.Tensor:
    s = _arclength_b(pts)
    total = s[:, -1:].clamp(min=1e-12)
    target = _linspace01(count)[None] * total
    return _interp_b(pts, s, target)


def _sample_curve_factor_b(pts: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    """Batched procfunc ``sample_curve_factor``; ``factor`` is ``(B, N)``."""
    s = _arclength_b(pts)
    total = s[:, -1:].clamp(min=1e-12)
    return _interp_b(pts, s, factor.clamp(0.0, 1.0) * total)


def _sweep_b(rail: torch.Tensor, profile: torch.Tensor, n_rail: int, m: int):
    """Batched procfunc ``sweep`` vertices.

    ``rail`` is ``(B, ..., n_rail, 3)`` and ``profile`` broadcasts against
    ``(B, ..., n_rail, m, 3)``.  Index buffers come from :func:`_tube_topology`.
    """
    tan = torch.zeros_like(rail)
    tan[..., 1:-1, :] = rail[..., 2:, :] - rail[..., :-2, :]
    tan[..., 0, :] = rail[..., 1, :] - rail[..., 0, :]
    tan[..., -1, :] = rail[..., -1, :] - rail[..., -2, :]
    tan = tan / torch.linalg.norm(tan, dim=-1, keepdim=True).clamp(min=1e-12)
    shp = tan.shape
    x_ax, y_ax = fp.frames_from_tangent(tan.reshape(-1, 3))
    x_ax = x_ax.reshape(shp)[..., None, :]
    y_ax = y_ax.reshape(shp)[..., None, :]
    return rail[..., None, :] + profile[..., 0:1] * x_ax + profile[..., 1:2] * y_ax


def _filleted_quad_profile_b(width, aspect, fillet_ratio, arc_samples: int = 9):
    """Batched procfunc ``filleted_quad_profile``.  ``width`` is ``(B,)``."""
    cos_ang, sin_ang = _fillet_arc(arc_samples)
    hx = width * 0.35355339
    hy = width * 0.35355339 * aspect
    r = fillet_ratio * width
    # corner centres, (B, 4, 1)
    cxs = torch.stack([hx - r, hx - r, -hx + r, -hx + r], -1)[..., None]
    cys = torch.stack([-hy + r, hy - r, hy - r, -hy + r], -1)[..., None]
    rr = r[..., None, None]
    xs = cxs + rr * cos_ang
    ys = cys + rr * sin_ang
    b = width.shape[0]
    pts = torch.stack([xs.reshape(b, -1), ys.reshape(b, -1)], -1)
    return torch.cat([pts, torch.zeros(b, pts.shape[1], 1, device=_DEV, dtype=_DT)], -1)


def _corner_box_b(size: torch.Tensor, loops: tuple[int, int, int], offset: torch.Tensor):
    """Batched procfunc ``corner_box``.  ``size``/``offset`` are ``(B, 3)``."""
    n = (loops[0] + 4, loops[1] + 4, loops[2] + 4)
    even_max = (loops[0] + 2, loops[1] + 2, loops[2] + 2)
    half = size * 0.5
    coords = []
    for k in range(3):
        frac = _corner_box_frac(n[k], even_max[k])
        hk = half[:, k : k + 1]
        ok = offset[:, k : k + 1]
        even = -hk + frac[None] * (2.0 * hk)
        clamped = torch.clamp(even, -hk + ok, hk - ok)
        coords.append(clamped + _corner_box_masks(n[k])[None] * ok)
    si, sj, sk, quads = _corner_box_topology(*n)
    verts = torch.stack(
        [coords[0][:, si], coords[1][:, sj], coords[2][:, sk]], -1
    )
    return verts, quads
