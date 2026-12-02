"""Batched part builders: chair seats and backs, and the bases chair and table share.

Each builder reproduces the named procfunc part of the Infinigen-2 dining chair for a
batch of parameter sets; repeated sub-parts within an object (legs, frames) are batched too.
"""

from __future__ import annotations

import numpy as np
import torch

from functools import lru_cache

from ...vendor import chair_params as cp
from ...vendor import fast_procfunc as fp
from .consts import _DEV, _DT
from .primitives import _bezier_b, _col, _corner_box_b, _filleted_quad_profile_b, _resample_b, _sample_curve_factor_b, _sweep_b
from .topology import _arange, _grid_shell_topology, _linspace01, _linspace_m11, _tube_topology, _circle_profile12

# ---------------------------------------------------------------------------

_SEAT_POINTS, _SEAT_ROWS = 16, 9
_SOLID_POINTS, _SOLID_ROWS = 24, 17


def _seat_pan_b(P: list[cp.ChairParams]):
    """Batched procfunc ``seat_pan``.  Topology fixed at 288 v / 572 t."""
    x = _col([p.seat_depth_m for p in P])
    hw = _col([p.seat_width_m * 0.5 for p in P])
    th = _col([p.thickness_m for p in P])
    zh = _col([p.seat_height_m for p in P])
    bbow = _col([-p.back_bow_m for p in P])
    fbow = _col([p.front_bow_m for p in P])
    fdip = _col([p.front_dip_m for p in P])
    zero = torch.zeros_like(x)

    def edge(xc, bow, dip):
        p0 = torch.stack([xc, -hw, zero], -1)
        h0 = torch.stack([xc + bow, -hw * 0.33, -dip], -1)
        h1 = torch.stack([xc + bow, hw * 0.33, -dip], -1)
        p1 = torch.stack([xc, hw, zero], -1)
        return _bezier_b(p0, h0, h1, p1, resolution=16)

    back_edge = edge(-x * 0.5, bbow, zero)
    front_edge = edge(x * 0.5, fbow, fdip)

    left = _resample_b(back_edge, _SEAT_POINTS)
    right = _resample_b(front_edge, _SEAT_POINTS)
    factor = _linspace01(_SEAT_ROWS)[None, :, None, None]
    b = left.shape[0]
    top = (left[:, None] + (right - left)[:, None] * factor).reshape(b, -1, 3)
    bottom = top - torch.stack([zero, zero, th], -1)[:, None, :]
    verts = torch.cat([top, bottom], 1)
    lift = torch.stack([zero, zero, zh], -1)[:, None, :]
    verts = verts + lift
    quads, _nv = _grid_shell_topology(_SEAT_ROWS, _SEAT_POINTS)
    return verts, quads, back_edge + lift


def _slat_back_b(P: list[cp.ChairParams], n_slats: int):
    """Batched procfunc ``slat_back`` for a fixed ``n_slats`` (part of the branch key)."""
    b = len(P)
    dep = _col([p.slat_depth_m for p in P])
    wid = _col([p.slat_width_m for p in P])
    y = _col([p.seat_width_m for p in P])
    h = _col([p.back_height_m for p in P])
    crest_h = _col([p.crest_height_m for p in P])
    off = torch.tensor([list(p.crest_offset) for p in P], device=_DEV, dtype=_DT)
    span = _col([p.slat_span for p in P])

    slat_height = h - crest_h
    rail = torch.zeros(b, 17, 3, device=_DEV, dtype=_DT)
    rail[:, :, 2] = _linspace01(17)[None] * slat_height[:, None]
    profile = _circle_profile12()[None] * torch.stack(
        [dep, wid, torch.ones_like(dep)], -1
    )[:, None, :]
    sv = _sweep_b(rail, profile[:, None, :, :], 17, 12).reshape(b, 17 * 12, 3)
    sq, scap = _tube_topology(17, 12, 1, caps=True)

    half = ((y - wid) * 0.5 - off[:, 1]) * span
    ys = _linspace_m11(n_slats)[None] * half[:, None]
    centres = torch.stack([torch.zeros_like(ys), ys, torch.zeros_like(ys)], -1)
    slat_v = (sv[:, None] + centres[:, :, None, :]).reshape(b, n_slats * 17 * 12, 3)
    slat_q, slat_c = _tube_topology(17, 12, n_slats, caps=True)

    crest_size = torch.stack([dep, y, crest_h], -1)
    cv, cq = _corner_box_b(crest_size, (0, 16, 0), off)
    cv = cv + torch.stack(
        [torch.zeros_like(dep), torch.zeros_like(dep), h - crest_h * 0.5], -1
    )[:, None, :]
    return slat_v, slat_q, slat_c, cv, cq


def _solid_back_b(P: list[cp.ChairParams], depth: float, top_rise: float):
    """Batched procfunc ``solid_back_panel``.  Topology fixed (816 v / 1628 t)."""
    b = len(P)
    dep = _col([depth] * b)
    wid = _col([p.seat_width_m for p in P])
    hgt = _col([p.back_height_m for p in P])
    rise = _col([top_rise] * b)
    hw = wid * 0.5
    zero = torch.zeros_like(dep)

    bottom = torch.stack(
        [torch.stack([zero, -hw, zero], -1), torch.stack([zero, hw, zero], -1)], 1
    )
    top_curve = _bezier_b(
        torch.stack([zero, -hw, hgt], -1),
        torch.stack([zero, -hw * 0.33, hgt + rise], -1),
        torch.stack([zero, hw * 0.33, hgt + rise], -1),
        torch.stack([zero, hw, hgt], -1),
        resolution=16,
    )
    left = _resample_b(bottom, _SOLID_POINTS)
    right = _resample_b(top_curve, _SOLID_POINTS)
    factor = _linspace01(_SOLID_ROWS)[None, :, None, None]
    panel = (left[:, None] + (right - left)[:, None] * factor).reshape(b, -1, 3)
    offv = torch.stack([dep, zero, zero], -1)[:, None, :]
    verts = torch.cat([panel, panel + offv], 1)
    verts = verts - torch.stack([dep * 0.5, zero, zero], -1)[:, None, :]
    quads, _nv = _grid_shell_topology(_SOLID_ROWS, _SOLID_POINTS)
    return verts, quads


def _bend_and_shear_b(verts, P: list[cp.ChairParams], back_edge):
    """Batched procfunc ``bend_and_shear`` (``_bend_to_edge`` + ``_shear_back``)."""
    hw = _col([p.seat_width_m * 0.5 for p in P])
    z = _col([p.seat_height_m for p in P])
    h = _col([p.back_height_m for p in P])
    slant = -_col([p.slant for p in P])
    bend = _col([p.back_bend_m for p in P])
    zero = torch.zeros_like(z)

    f1 = ((verts[:, :, 1] + hw[:, None]) / (2.0 * hw[:, None])).clamp(0.0, 1.0)
    s1 = _sample_curve_factor_b(back_edge, f1)
    zs = torch.zeros_like(s1[..., 0])
    verts = verts + torch.stack([s1[..., 0], zs, zs], -1)

    top_x = slant * h
    spline = _bezier_b(
        torch.stack([zero, zero, zero], -1),
        torch.stack([top_x * 0.33 + bend, zero, h * 0.33], -1),
        torch.stack([top_x * 0.67 + bend, zero, h * 0.67], -1),
        torch.stack([top_x, zero, h], -1),
        resolution=32,
    )
    f2 = ((verts[:, :, 2] - z[:, None]) / h[:, None]).clamp(0.0, 1.0)
    s2 = _sample_curve_factor_b(spline, f2)
    zs2 = torch.zeros_like(s2[..., 0])
    return verts + torch.stack([s2[..., 0], zs2, zs2], -1)


# --- bases (shared by chair and table) --------------------------------------

_N_RAIL = 33
_N_STRETCH = 5


@lru_cache(maxsize=None)
def _straight_radius() -> torch.Tensor:
    tt = _linspace01(_N_RAIL)
    return (1 - tt) ** 2 * 1.0 + 2 * (1 - tt) * tt * 0.95 + tt**2 * 0.5


def _straight_base_b(bx, by, bz, d, bottom_scale, spos):
    """Batched procfunc ``straight_base``: all ``4B`` legs in one sweep, all stretchers in another."""
    b = bx.shape[0]
    profile = _filleted_quad_profile_b(d, torch.ones_like(d), torch.full_like(d, 0.1))
    m = profile.shape[1]
    tt = _linspace01(_N_RAIL)
    radius = _straight_radius()
    prof = profile[:, None] * radius[None, :, None, None]  # (B, n_rail, m, 3)

    sx = torch.tensor([1.0, 1.0, -1.0, -1.0], device=_DEV, dtype=_DT)
    sy = torch.tensor([1.0, -1.0, -1.0, 1.0], device=_DEV, dtype=_DT)
    ax = 0.4 * bx[:, None] * sx[None, :]
    ay = 0.4 * by[:, None] * sy[None, :]
    top = torch.stack([ax, ay, bz[:, None].expand(-1, 4)], -1)  # (B,4,3)
    bot = torch.stack([ax * bottom_scale[:, None], ay * bottom_scale[:, None],
                       torch.zeros_like(ax)], -1)
    rail = top[:, :, None, :] + (bot - top)[:, :, None, :] * tt[None, None, :, None]
    tan = torch.nn.functional.normalize((bot - top).reshape(-1, 3), dim=-1)
    xa, ya = fp.frames_from_tangent(tan)
    xa = xa.reshape(b, 4, 1, 1, 3)
    ya = ya.reshape(b, 4, 1, 1, 3)
    pr = prof[:, None]
    legs = (
        rail[:, :, :, None, :] + pr[..., 0:1] * xa + pr[..., 1:2] * ya
    ).reshape(b, 4 * _N_RAIL * m, 3)
    leg_q, leg_c = _tube_topology(_N_RAIL, m, 4, caps=True)

    zs = bz * spos
    frac = 1.0 - spos
    sc = 1.0 + (bottom_scale - 1.0) * frac
    ring = torch.stack([ax * sc[:, None], ay * sc[:, None], zs[:, None].expand(-1, 4)], -1)
    a0 = ring
    a1 = torch.roll(ring, -1, dims=1)
    t5 = _linspace01(_N_STRETCH)
    srail = a0[:, :, None, :] + (a1 - a0)[:, :, None, :] * t5[None, None, :, None]
    sprof = (profile * 0.5)[:, None, None]
    bars = _sweep_b(srail, sprof, _N_STRETCH, m).reshape(b, 4 * _N_STRETCH * m, 3)
    bar_q, bar_c = _tube_topology(_N_STRETCH, m, 4, caps=True)

    n_leg_v = legs.shape[1]
    verts = torch.cat([legs, bars], 1)
    quads = torch.cat([leg_q, bar_q + n_leg_v], 0)
    caps = torch.cat([leg_c, bar_c + n_leg_v], 0)
    return verts, quads, caps


def _rounded_rect_rail_b(width, cyclic: bool, arc_samples: int = 9):
    """Batched procfunc ``rounded_rect_rail`` at ``height = 1`` and ``r = 0.03``."""
    b = width.shape[0]
    h = torch.ones_like(width)
    r = torch.full_like(width, 0.03)
    zero = torch.zeros_like(width)
    corners = torch.stack(
        [
            torch.stack([width * 0.5, zero, -h], -1),
            torch.stack([width * 0.5, zero, zero], -1),
            torch.stack([-width * 0.5, zero, zero], -1),
            torch.stack([-width * 0.5, zero, -h], -1),
        ],
        1,
    )  # (B, 4, 3)
    n = 4
    order = list(range(n)) if cyclic else list(range(1, n - 1))
    prev = corners[:, [(i - 1) % n for i in order]]
    cur = corners[:, order]
    nxt = corners[:, [(i + 1) % n for i in order]]
    d0 = torch.nn.functional.normalize(prev - cur, dim=-1)
    d1 = torch.nn.functional.normalize(nxt - cur, dim=-1)
    t_len = r[:, None, None]
    p0 = cur + d0 * t_len
    p1 = cur + d1 * t_len
    centre = cur + torch.nn.functional.normalize(d0 + d1, dim=-1) * (
        r[:, None, None] * np.sqrt(2.0)
    )
    a0 = p0 - centre
    a1 = p1 - centre
    s = _linspace01(arc_samples)[:, None]
    ang = s * (np.pi / 2.0)
    u = torch.nn.functional.normalize(a0, dim=-1)
    v = torch.nn.functional.normalize(a1 - (a1 * u).sum(-1, keepdim=True) * u, dim=-1)
    arc = centre[:, :, None, :] + r[:, None, None, None] * (
        torch.cos(ang)[None, None] * u[:, :, None, :]
        + torch.sin(ang)[None, None] * v[:, :, None, :]
    )
    arc = arc.reshape(b, len(order) * arc_samples, 3)
    if cyclic:
        return arc
    return torch.cat([corners[:, 0:1], arc, corners[:, n - 1 : n]], 1)


def _square_base_b(x, y, z, leg_diameter, has_bottom_connector: bool):
    """Batched procfunc ``square_base`` (two box frames per object)."""
    b = x.shape[0]
    width = y * 0.8
    rail = _rounded_rect_rail_b(width, has_bottom_connector)
    rail = torch.stack([-rail[:, :, 1], rail[:, :, 0], rail[:, :, 2]], -1)

    profile = _filleted_quad_profile_b(
        leg_diameter, torch.full_like(leg_diameter, 0.5), torch.full_like(leg_diameter, 0.1)
    )
    c, s = np.cos(np.pi), np.sin(np.pi)
    roll = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=_DEV, dtype=_DT)
    profile = profile @ roll.T

    n, m = rail.shape[1], profile.shape[1]
    v = _sweep_b(rail, profile[:, None], n, m).reshape(b, n * m, 3)
    v = v * torch.stack([torch.ones_like(z), torch.ones_like(z), z], -1)[:, None, :]

    quads, caps = _tube_topology(n, m, 1, caps=not has_bottom_connector)
    if has_bottom_connector:
        j = _arange(m)
        jn = (j + 1) % m
        last = (n - 1) * m
        quads = torch.cat([quads, torch.stack([last + j, last + jn, jn, j], -1)], 0)
        caps = torch.zeros((0, 3), dtype=torch.long, device=_DEV)

    sgn = torch.tensor([1.0, -1.0], device=_DEV, dtype=_DT)
    shift = torch.stack(
        [0.4 * x[:, None] * sgn[None, :], torch.zeros(b, 2, device=_DEV, dtype=_DT),
         z[:, None].expand(-1, 2)], -1
    )
    verts = (v[:, None] + shift[:, :, None, :]).reshape(b, 2 * n * m, 3)
    base = (_arange(2) * (n * m))[:, None, None]
    quads = (quads[None] + base).reshape(-1, 4)
    caps = (caps[None] + base).reshape(-1, 3) if caps.shape[0] else caps
    return verts, quads, caps
