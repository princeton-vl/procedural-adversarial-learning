"""Common mesh / object contract shared by every object class.

Conventions
-----------
* World frame: ``+X`` right, ``+Y`` depth, ``+Z`` up.  The floor is the plane ``z = 0``.
* Local frame: ``z_min == 0`` and the xy bbox is centred on ``(0, 0)``.  World transform
  is yaw about ``+Z`` after tilt about local ``+X``, then a translation that puts the
  tilted footprint back on the floor (see :func:`tilted_local_frame`).
* ``verts`` are ``float32 (V, 3)``; ``faces`` are ``int32 (F, 3)`` (winding unused).
* ``face_part_ids`` / ``face_material_ids`` are per-face ``int32 (F,)`` indices into
  ``part_names`` / ``material_names``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "ObjectMesh",
    "ObjectRecord",
    "yaw_matrix",
    "tilt_matrix",
    "tilted_local_frame",
    "world_vertices",
]


@dataclass(frozen=True)
class ObjectMesh:
    """Raw local-frame triangle mesh with per-face part/material labels."""

    verts: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) int32
    face_part_ids: np.ndarray  # (F,) int32
    face_material_ids: np.ndarray  # (F,) int32
    part_names: tuple[str, ...]
    material_names: tuple[str, ...]
    #: Optional ``(F,)`` int32 per-face colour id into :attr:`color_names`; ``None``
    #: colours by part.  Used by a dressed human, whose garment faces keep the covered
    #: body part's label but take the garment's colour.
    face_color_ids: np.ndarray | None = None
    color_names: tuple[str, ...] | None = None
    #: The first ``n_flat_verts`` vertices take no colour noise (which depends on ``u``).
    #: Zero except for the human, whose body vertices come first and shade to a fixed
    #: skin colour; no face straddles the body/garment boundary.
    n_flat_verts: int = 0
    #: Optional precomputed ``(3,)`` float64 extent; when set it must equal
    #: ``tilted_local_frame(verts, 0.0)[0]`` exactly.  ``None`` means recompute.
    local_extent: np.ndarray | None = None

    @property
    def color_table(self) -> tuple[str, ...]:
        return self.part_names if self.color_names is None else self.color_names

@dataclass(frozen=True)
class ObjectRecord:
    """Everything downstream code (placement, occlusion, renderer) needs per object."""

    class_name: str
    branch_key: str
    slot: int
    instance_id: int
    supported: bool
    status: str  # "ok" | "unsupported_branch" | ...
    source_params: dict = field(default_factory=dict)
    mesh: ObjectMesh | None = None
    #: yaw about +Z, radians
    yaw: float = 0.0
    #: lean about the object's local +X axis, radians, applied before yaw; the mesh
    #: itself is untouched.
    tilt: float = 0.0
    #: point of ``Rx(tilt) @ verts`` placed at :attr:`position` (xy centre, lowest z);
    #: zero when the tilt is zero.
    tilt_anchor: np.ndarray = field(default_factory=lambda: np.zeros(3))
    #: world position of the object's floor-level footprint centre; z is always 0
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    #: conservative ``(3,)`` (width_x, depth_y, height_z) of the yaw-rotated local bounds
    envelope: np.ndarray = field(default_factory=lambda: np.zeros(3))
    diagnostics: dict = field(default_factory=dict)

    @property
    def transform(self) -> np.ndarray:
        """``(4, 4)`` local->world matrix, ``T(position - Rz @ anchor) @ Rz @ Rx``."""
        rz = yaw_matrix(self.yaw)
        m = np.eye(4)
        m[:3, :3] = rz @ tilt_matrix(self.tilt)
        m[:3, 3] = np.asarray(self.position, dtype=np.float64) - rz @ np.asarray(
            self.tilt_anchor, dtype=np.float64
        )
        return m


def yaw_matrix(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def tilt_matrix(tilt: float) -> np.ndarray:
    """Rotation about local ``+X`` by ``tilt`` radians; zero returns exact identity."""
    c, s = np.cos(tilt), np.sin(tilt)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def tilted_local_frame(verts: np.ndarray, tilt: float) -> tuple[np.ndarray, np.ndarray]:
    """``(dims, anchor)`` of ``Rx(tilt) @ verts``.

    ``dims`` is the axis-aligned extent ``(w, d, h)`` of the tilted mesh; ``anchor`` is its
    xy centre and lowest ``z``.  Zero tilt returns the plain extent and a zero anchor.
    """
    v = np.asarray(verts)
    if float(tilt) == 0.0:
        f = v.astype(np.float64, copy=False)
        return f.max(0) - f.min(0), np.zeros(3)
    # Rotation about +X changes only y and z.
    c, s = np.cos(float(tilt)), np.sin(float(tilt))
    y = v[:, 1].astype(np.float64)
    z = v[:, 2].astype(np.float64)
    yp = y * c - z * s
    zp = y * s + z * c
    x = v[:, 0].astype(np.float64, copy=False)
    lo = np.array([x.min(), yp.min(), zp.min()])
    hi = np.array([x.max(), yp.max(), zp.max()])
    anchor = np.array([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, lo[2]])
    return hi - lo, anchor


def world_vertices(
    local: np.ndarray,
    yaw: float,
    position: np.ndarray,
    tilt: float = 0.0,
    tilt_anchor: np.ndarray | None = None,
) -> np.ndarray:
    """World-space float32 vertices of a mesh placed by ``yaw``, ``tilt`` and ``position``."""
    rz = yaw_matrix(yaw)
    r = (rz @ tilt_matrix(tilt)).astype(np.float32)
    t = np.asarray(position, dtype=np.float64)
    if tilt_anchor is not None:
        t = t - rz @ np.asarray(tilt_anchor, dtype=np.float64)
    return (local @ r.T + t.astype(np.float32)).astype(np.float32)
