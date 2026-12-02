"""Renderer-only floor and wall meshes for the room ``[0, W] x [0, D] x [0, WALL_HEIGHT]``.

Only walls the camera is inside of are drawn. Each wall's local frame starts at its lower
first corner, ``x`` along the wall and ``z`` up.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .ids import GROUND_ID, WALL_INSTANCE_OFFSET, WALL_PART_ID

__all__ = [
    "WALL_HEIGHT",
    "FLOOR_GRID",
    "WALL_GRID_U",
    "WALL_GRID_V",
    "WALL_NAMES",
    "ShellElement",
    "floor_element",
    "wall_element",
    "visible_wall_indices",
    "shell_elements",
    "floor_triangle_count",
    "wall_triangle_count",
]

#: Renderer-only wall height in metres.
WALL_HEIGHT = 3.6

#: Floor extension beyond each room boundary, in metres.
FLOOR_OVERHANG = 6.0

#: floor subdivision per axis
FLOOR_GRID = 12
#: wall subdivision, along the wall and up it
WALL_GRID_U = 12
WALL_GRID_V = 6

#: wall index -> name, in the fixed order used by the instance ids
WALL_NAMES = ("wall_x_min", "wall_x_max", "wall_y_min", "wall_y_max")


@dataclass(frozen=True)
class ShellElement:
    """One renderer-only shell surface, in the same shape the renderer wants."""

    name: str
    #: (V, 3) float32 world vertices
    verts: np.ndarray
    #: (V, 3) float32 local vertices, for the object-space noise field
    verts_local: np.ndarray
    #: (F, 3) int32 triangles, indices into `verts`
    faces: np.ndarray
    instance_id: int
    part_id: int


@lru_cache(maxsize=8)
def _grid(nu: int, nv: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit ``[0,1]^2`` grid: ``(u (V,), v (V,), faces (2*nu*nv, 3))``, cached read-only."""
    us = np.linspace(0.0, 1.0, nu + 1, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, nv + 1, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs, indexing="ij")  # (nu+1, nv+1)
    idx = np.arange((nu + 1) * (nv + 1), dtype=np.int32).reshape(nu + 1, nv + 1)
    a = idx[:-1, :-1].ravel()
    b = idx[1:, :-1].ravel()
    c = idx[1:, 1:].ravel()
    d = idx[:-1, 1:].ravel()
    faces = np.concatenate(
        [np.stack([a, b, c], 1), np.stack([a, c, d], 1)], axis=0
    ).astype(np.int32)
    u_flat, v_flat = uu.ravel(), vv.ravel()
    for a in (u_flat, v_flat, faces):
        a.flags.writeable = False
    return u_flat, v_flat, faces


def floor_triangle_count() -> int:
    return 2 * FLOOR_GRID * FLOOR_GRID


def wall_triangle_count() -> int:
    return 2 * WALL_GRID_U * WALL_GRID_V


def floor_element(room_width: float, room_depth: float) -> ShellElement:
    """The subdivided floor.  Instance and part id both stay :data:`GROUND_ID`."""
    u, v, faces = _grid(FLOOR_GRID, FLOOR_GRID)
    # The floor extends FLOOR_OVERHANG past every wall.
    o = float(FLOOR_OVERHANG)
    verts = np.stack(
        [
            u * (float(room_width) + 2.0 * o) - o,
            v * (float(room_depth) + 2.0 * o) - o,
            np.zeros_like(u),
        ],
        axis=1,
    ).astype(np.float32)
    return ShellElement(
        name="floor",
        verts=verts,
        verts_local=verts,  # the floor IS room-fixed; local frame == room frame
        faces=faces,
        instance_id=GROUND_ID,
        part_id=GROUND_ID,
    )


#: inward normal of each wall, in the fixed :data:`WALL_NAMES` order
_INWARD = np.array(
    [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]
)


def _wall_centre(w: int, room_width: float, room_depth: float) -> np.ndarray:
    hw, hd = 0.5 * room_width, 0.5 * room_depth
    return [
        np.array([0.0, hd, 0.5 * WALL_HEIGHT]),
        np.array([room_width, hd, 0.5 * WALL_HEIGHT]),
        np.array([hw, 0.0, 0.5 * WALL_HEIGHT]),
        np.array([hw, room_depth, 0.5 * WALL_HEIGHT]),
    ][w]


def wall_element(index: int, room_width: float, room_depth: float) -> ShellElement:
    """Wall ``index`` (0..3) of the room box.  Culling is a separate decision."""
    i = int(index)
    w_, d_ = float(room_width), float(room_depth)
    u, v, faces = _grid(WALL_GRID_U, WALL_GRID_V)
    z = v * WALL_HEIGHT
    spans = (d_, d_, w_, w_)  # how long each wall is, along its own local +x
    s = u * spans[i]
    zero = np.zeros_like(s)
    if i == 0:  # x = 0, runs along +Y
        world = np.stack([zero, s, z], 1)
    elif i == 1:  # x = W
        world = np.stack([np.full_like(s, w_), s, z], 1)
    elif i == 2:  # y = 0, runs along +X
        world = np.stack([s, zero, z], 1)
    elif i == 3:  # y = D
        world = np.stack([s, np.full_like(s, d_), z], 1)
    else:
        raise IndexError(f"wall index must be 0..3, got {index}")
    return ShellElement(
        name=WALL_NAMES[i],
        verts=world.astype(np.float32),
        verts_local=np.stack([s, zero, z], 1).astype(np.float32),
        faces=faces,
        instance_id=WALL_INSTANCE_OFFSET + i,
        part_id=WALL_PART_ID,
    )


def visible_wall_indices(
    camera_position, room_width: float, room_depth: float
) -> list[int]:
    """Indices of the walls with ``(eye - centre) . inward_normal > 0``, the ones safe to draw."""
    eye = np.asarray(camera_position, dtype=np.float64).reshape(3)
    keep = []
    for i in range(4):
        if float((eye - _wall_centre(i, room_width, room_depth)) @ _INWARD[i]) > 0.0:
            keep.append(i)
    return keep


def shell_elements(
    room_width: float,
    room_depth: float,
    camera_position=None,
    *,
    floor: bool = True,
    walls: bool = True,
) -> list[ShellElement]:
    """Floor first, then the visible walls in wall order; ``walls`` needs ``camera_position``."""
    out: list[ShellElement] = []
    if floor:
        out.append(floor_element(room_width, room_depth))
    if walls:
        if camera_position is None:
            raise ValueError(
                "walls need the render camera position to decide which of the four are "
                "on the camera's far side; pass camera_position or set walls=False"
            )
        out.extend(
            wall_element(i, room_width, room_depth)
            for i in visible_wall_indices(camera_position, room_width, room_depth)
        )
    return out
