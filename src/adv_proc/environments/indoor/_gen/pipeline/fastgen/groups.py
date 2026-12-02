"""Whole-object builders, batched over a topology-qualified group.

``branch_key`` is topology-qualified (``...|slats=N``, ``...|connector=0/1``), so every
object in a group shares index buffers and differs only in vertex values; each builder
carries a leading batch dimension and runs once per group.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from ...shapes import chair as _chair
from ...shapes import cube as _cube
from ...shapes import desk as _desk
from ...shapes import table as _table
from ...shapes.mesh import ObjectMesh
from .parts import _bend_and_shear_b, _seat_pan_b, _slat_back_b, _solid_back_b, _square_base_b, _straight_base_b
from .primitives import _col, _corner_box_b
from .topology import _tris

def _anchor_and_pack(v_t: torch.Tensor, faces: np.ndarray, part_ids: np.ndarray,
                     mat_ids: np.ndarray, part_names, material_names):
    """``(B, V, 3)`` torch -> anchored :class:`ObjectMesh` list and their local dims.

    Anchoring centres x, y and puts the minimum z at 0, in float32.
    """
    v = v_t.to(torch.float32).numpy()
    lo = v.min(1)
    hi = v.max(1)
    shift = np.stack(
        [(lo[:, 0] + hi[:, 0]) * np.float32(0.5), (lo[:, 1] + hi[:, 1]) * np.float32(0.5), lo[:, 2]],
        axis=1,
    ).astype(np.float32)
    v = v - shift[:, None, :]
    # the face buffers are shared, so one validation covers the group
    _validate_group(v, faces, part_ids, mat_ids, part_names, material_names)
    all_dims = (v.max(1) - v.min(1)).astype(np.float64)
    meshes = [
        ObjectMesh(
            verts=np.ascontiguousarray(v[i], dtype=np.float32),
            faces=faces,
            face_part_ids=part_ids,
            face_material_ids=mat_ids,
            part_names=part_names,
            material_names=material_names,
        )
        for i in range(v.shape[0])
    ]
    return meshes, list(all_dims)


def _validate_group(v, faces, part_ids, mat_ids, part_names, material_names):
    if v.ndim != 3 or v.shape[2] != 3:
        raise ValueError(f"verts must be (B,V,3), got {v.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"faces must be (F,3), got {faces.shape}")
    if v.dtype != np.float32:
        raise ValueError("verts dtype must be float32")
    if faces.dtype != np.int32:
        raise ValueError("faces dtype must be int32")
    if faces.size and (faces.min() < 0 or faces.max() >= v.shape[1]):
        raise ValueError("face index out of range")
    if (
        (faces[:, 0] == faces[:, 1]).any()
        or (faces[:, 1] == faces[:, 2]).any()
        or (faces[:, 0] == faces[:, 2]).any()
    ):
        raise ValueError("degenerate face (repeated vertex index)")
    if part_ids.shape != (len(faces),) or mat_ids.shape != (len(faces),):
        raise ValueError("per-face label arrays must be (F,)")
    if part_ids.size and part_ids.max() >= len(part_names):
        raise ValueError("part id out of range")
    if mat_ids.size and mat_ids.max() >= len(material_names):
        raise ValueError("material id out of range")
    if not np.all(np.isfinite(v)):
        raise ValueError("non-finite vertex")


def _chair_group_specs(branch_key: str, family: str, n_slats: int, connector: bool | None,
                       P, extras):
    """Build every chair of one group from explicit ChairParams (Infinigen-2's dining chair)."""
    _, back_kind, base_kind = family.split("_")

    sv, sq, back_edge = _seat_pan_b(P)
    st = _tris(sq)
    n_seat_t = st.shape[0]

    if back_kind == "slat":
        slat_v, slat_q, slat_c, crest_v, crest_q = _slat_back_b(P, n_slats)
        back_v = torch.cat([slat_v, crest_v], 1)
        n_slat_t = slat_q.shape[0] * 2 + slat_c.shape[0]
        crest_t = _tris(crest_q) + slat_v.shape[1]
        back_t = torch.cat([_tris(slat_q), slat_c, crest_t], 0)
        back_mat = np.concatenate(
            [
                np.full(n_slat_t, _chair.MATERIAL_NAMES.index("slat_material")),
                np.full(len(crest_t), _chair.MATERIAL_NAMES.index("backrest_material")),
            ]
        )
    else:
        back_v, bq = _solid_back_b(P, _chair._SOLID_DEPTH_M, _chair._SOLID_TOP_RISE_M)
        back_t = _tris(bq)
        back_mat = np.full(len(back_t), _chair.MATERIAL_NAMES.index("backrest_material"))

    forward = -back_v[:, :, 0].min(dim=1).values
    zero = torch.zeros_like(forward)
    seat_h = _col([p.seat_height_m for p in P])
    back_v = back_v + torch.stack([forward, zero, seat_h], -1)[:, None, :]
    back_v = _bend_and_shear_b(back_v, P, back_edge)

    if base_kind == "straight":
        bd = [p.base_dimensions for p in P]
        base_v, bq2, bc2 = _straight_base_b(
            _col([d[0] for d in bd]), _col([d[1] for d in bd]), _col([d[2] for d in bd]),
            _col([p.leg_diameter_m for p in P]),
            _col([p.leg_bottom_scale for p in P]),
            _col([p.stretcher_pos for p in P]),
        )
    else:
        bd = [p.base_dimensions for p in P]
        base_v, bq2, bc2 = _square_base_b(
            _col([d[0] for d in bd]), _col([d[1] for d in bd]), _col([d[2] for d in bd]),
            _col([p.leg_diameter_m for p in P]), bool(connector),
        )
    base_t = torch.cat([_tris(bq2), bc2], 0)

    n_s, n_b = sv.shape[1], back_v.shape[1]
    verts = torch.cat([sv, back_v, base_v], 1)
    faces = torch.cat([st, back_t + n_s, base_t + n_s + n_b], 0).numpy().astype(np.int32)
    part_ids = np.concatenate(
        [
            np.full(n_seat_t, _chair._PART_SEAT),
            np.full(len(back_t), _chair._PART_BACK),
            np.full(len(base_t), _chair._PART_BASE),
        ]
    ).astype(np.int32)
    mat_ids = np.concatenate(
        [
            np.full(n_seat_t, _chair.MATERIAL_NAMES.index("seat_material")),
            back_mat,
            np.full(len(base_t), _chair.MATERIAL_NAMES.index("leg_material")),
        ]
    ).astype(np.int32)

    meshes, dims = _anchor_and_pack(
        verts, faces, part_ids, mat_ids, _chair.PART_NAMES, _chair.MATERIAL_NAMES
    )
    diags = [
        {
            "branch_family": family,
            "n_slats": int(p.n_slats) if back_kind == "slat" else 0,
            "has_bottom_connector": connector if base_kind == "square" else None,
            "seat_depth_m": p.seat_depth_m,
            "seat_width_m": p.seat_width_m,
            "seat_height_m": p.seat_height_m,
            **e,
        }
        for p, e in zip(P, extras, strict=True)
    ]
    return [(branch_key, m, d, g) for m, d, g in zip(meshes, dims, diags, strict=True)]


def _table_group_specs(branch_key: str, family: str, connector: bool | None, params, extras):
    """Build every table of one group from its tied measurements (:mod:`...shapes.tied`).

    Float64 expressions are rounded to float32 once, by ``_col``.
    """
    w = [x["width_m"] for x in params]
    depth = [x["width_m"] / x["aspect"] for x in params]
    th = [x["top_thickness_m"] for x in params]
    top_height = _col([x["height_m"] - x["top_thickness_m"] for x in params])
    x_ = _col(w)
    y = _col(depth)

    size = torch.stack([x_, y, _col(th)], -1)
    offset = _col(
        [
            [
                x["corner_x_frac"] * x["corner_shrink"] * x["width_m"],
                x["corner_y_frac"] * x["corner_shrink"] * x["width_m"] / x["aspect"],
                x["edge_frac"] * x["top_thickness_m"] * (1 - x["corner_shrink"]),
            ]
            for x in params
        ]
    )
    tv, tq = _corner_box_b(size, (0, 0, 0), offset)
    # the lift is formed in float64 and rounded once
    lift = _col(
        [[0.0, 0.0, x["top_thickness_m"] * 0.5 + (x["height_m"] - x["top_thickness_m"])]
         for x in params]
    )
    tv = tv + lift[:, None, :]
    tt = _tris(tq)

    if family == "dining_straight":
        bv, bq, bc = _straight_base_b(
            x_, y, top_height,
            _col([x["leg_diameter_m"] for x in params]),
            _col([x["leg_bottom_scale"] for x in params]),
            _col([x["stretcher_pos"] for x in params]),
        )
    else:
        bv, bq, bc = _square_base_b(
            x_, y, top_height, _col([x["leg_diameter_m"] for x in params]), bool(connector)
        )
    bt = torch.cat([_tris(bq), bc], 0)

    verts = torch.cat([tv, bv], 1)
    faces = torch.cat([tt, bt + tv.shape[1]], 0).numpy().astype(np.int32)
    part_ids = np.concatenate(
        [np.full(len(tt), _table._PART_TOP), np.full(len(bt), _table._PART_BASE)]
    ).astype(np.int32)
    mat_ids = np.concatenate(
        [
            np.full(len(tt), _table.MATERIAL_NAMES.index("top_material")),
            np.full(len(bt), _table.MATERIAL_NAMES.index("leg_material")),
        ]
    ).astype(np.int32)

    meshes, dims = _anchor_and_pack(
        verts, faces, part_ids, mat_ids, _table.PART_NAMES, _table.MATERIAL_NAMES
    )
    diags = [
        {
            "branch_family": family,
            "depth_m": d,
            **x,
            "has_bottom_connector": connector,
            "stretcher_increment": _table.SUPPORTED_STRETCHER_INCREMENT
            if family == "dining_straight"
            else None,
            **e,
        }
        for d, x, e in zip(depth, params, extras, strict=True)
    ]
    return [(branch_key, m, dd, g) for m, dd, g in zip(meshes, dims, diags, strict=True)]


@lru_cache(maxsize=None)
def _desk_topology(n: int):
    """Face buffer of the desk (box top + four ``n``-gon cylinders).  Pure integers."""
    tv_n = 8
    faces = [
        np.array(
            [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
             [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
            dtype=np.int64,
        )
    ]
    i = np.arange(n)
    j = (i + 1) % n
    side = np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)])
    k = np.arange(1, n - 1)
    bottom = np.stack([np.zeros_like(k), k + 1, k], 1)
    top = np.stack([np.full_like(k, n), n + k, n + k + 1], 1)
    leg = np.concatenate([side, bottom, top])
    off = tv_n
    for _ in range(4):
        faces.append(leg + off)
        off += 2 * n
    faces = np.concatenate(faces).astype(np.int32)
    n_top, n_leg = 12, len(leg)
    part_ids = np.concatenate(
        [np.full(n_top, _desk._PART_TOP), np.full(4 * n_leg, _desk._PART_LEGS)]
    ).astype(np.int32)
    mat_ids = np.concatenate(
        [
            np.full(n_top, _desk.MATERIAL_NAMES.index("top_material")),
            np.full(4 * n_leg, _desk.MATERIAL_NAMES.index("leg_material")),
        ]
    ).astype(np.int32)
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return faces, part_ids, mat_ids, np.cos(ang), np.sin(ang)


def _desk_group_specs(branch_key: str, params, extras):
    """Infinigen-2's desk from its tied measurements: one box top plus four cylinder legs."""
    n = _desk.CYLINDER_VERTICES
    faces, part_ids, mat_ids, cos_a, sin_a = _desk_topology(n)
    b = len(params)

    def col(name):
        return np.array([x[name] for x in params], dtype=np.float64)

    depth, width, height = col("depth_m"), col("width_m"), col("height_m")
    thickness = col("top_thickness_m")
    leg_radius = col("leg_radius_m")[:, None, None]
    leg_dist = col("leg_inset_m")[:, None]
    cyl_depth = height - thickness

    # top box
    cz = height - thickness * 0.5
    hx = width * 0.5
    hy = depth * 0.5
    hz = thickness * 0.5
    sx = np.array([-1, 1, 1, -1, -1, 1, 1, -1], dtype=np.float64)
    sy = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=np.float64)
    sz = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=np.float64)
    tv = np.stack(
        [hx[:, None] * sx[None], hy[:, None] * sy[None], cz[:, None] + hz[:, None] * sz[None]], -1
    ).astype(np.float32)

    # four cylinders
    ox = np.array([-1.0, -1.0, 1.0, 1.0])
    oy = np.array([-1.0, 1.0, -1.0, 1.0])
    cx = ox[None, :] * (width[:, None] * 0.5 - leg_dist)
    cy = oy[None, :] * (depth[:, None] * 0.5 - leg_dist)
    ring_x = cx[:, :, None] + leg_radius * cos_a[None, None, :]
    ring_y = cy[:, :, None] + leg_radius * sin_a[None, None, :]
    z0 = np.zeros((b, 4, n))
    z1 = np.broadcast_to(cyl_depth[:, None, None], (b, 4, n))
    lower = np.stack([ring_x, ring_y, z0], -1)
    upper = np.stack([ring_x, ring_y, z1], -1)
    legs = np.concatenate([lower, upper], axis=2).astype(np.float32).reshape(b, 4 * 2 * n, 3)

    v = np.concatenate([tv, legs], axis=1)
    v = np.stack([-v[:, :, 1], v[:, :, 0], v[:, :, 2]], axis=2).astype(np.float32)

    meshes, dims = _anchor_and_pack(
        torch.from_numpy(v), faces, part_ids, mat_ids, _desk.PART_NAMES, _desk.MATERIAL_NAMES
    )
    out = []
    for i in range(b):
        diag = {
            **params[i],
            "cylinder_vertices": n,
            "final_z_rotation_rad": 1.5708,
            **extras[i],
        }
        out.append((branch_key, meshes[i], dims[i], diag))
    return out


@lru_cache(maxsize=None)
def _cube_topology():
    faces = np.array(
        [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
         [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
        dtype=np.int32,
    )
    return faces, np.zeros(12, dtype=np.int32)


def _cube_group_specs(branch_key: str, dims_list, materials, extras):
    """The cube: an analytic box, so only the 8 corners move per instance."""
    faces, part_ids = _cube_topology()
    b = len(dims_list)
    dd = np.asarray(dims_list, dtype=np.float64)
    hx, hy, hz = dd[:, 0] * 0.5, dd[:, 1] * 0.5, dd[:, 2] * 0.5
    cz = dd[:, 2] * 0.5
    sx = np.array([-1, 1, 1, -1, -1, 1, 1, -1], dtype=np.float64)
    sy = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=np.float64)
    sz = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=np.float64)
    v = np.stack(
        [hx[:, None] * sx[None], hy[:, None] * sy[None], cz[:, None] + hz[:, None] * sz[None]],
        -1,
    ).astype(np.float32)
    out = []
    for i in range(b):
        material = materials[i]
        mat_ids = np.full(12, _cube.MATERIAL_NAMES.index(material), dtype=np.int32)
        _validate_group(v[i : i + 1], faces, part_ids, mat_ids,
                        _cube.PART_NAMES, _cube.MATERIAL_NAMES)
        mesh = ObjectMesh(
            verts=np.ascontiguousarray(v[i], dtype=np.float32),
            faces=faces,
            face_part_ids=part_ids,
            face_material_ids=mat_ids,
            part_names=_cube.PART_NAMES,
            material_names=_cube.MATERIAL_NAMES,
        )
        out.append(
            (branch_key, mesh, np.asarray(dd[i], dtype=np.float64),
             {"material": material, "side": float(dd[i][0]), **extras[i]})
        )
    return out


def _build_group_specs(class_name: str, key: str, specs):
    """Grouped build from :class:`~_gen.shapes.subspace.ShapeSpec` records sharing ``key``."""
    extras = [dict(sp.source) for sp in specs]
    if class_name == "chair":
        family = key.split("|")[0]
        n_slats, connector = 0, None
        for tok in key.split("|")[1:]:
            k, v = tok.split("=")
            if k == "slats":
                n_slats = int(v)
            else:
                connector = bool(int(v))
        return _chair_group_specs(
            key, family, n_slats, connector, [sp.chair_params for sp in specs], extras
        )
    if class_name == "table":
        family = key.split("|")[0]
        connector = bool(int(key.split("=")[1])) if "|" in key else None
        return _table_group_specs(key, family, connector, [sp.params for sp in specs], extras)
    if class_name == "desk":
        return _desk_group_specs(key, [sp.params for sp in specs], extras)
    if class_name == "cube":
        return _cube_group_specs(
            key, [sp.dims for sp in specs], [sp.material for sp in specs], extras
        )
    raise KeyError(class_name)
