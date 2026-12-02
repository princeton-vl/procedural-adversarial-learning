"""Shared decode core for every task's ``u -> SceneParams`` map.

Slot and scene records, the typed 8-wide furniture slot decode, discretisation, tilt
range and ``u`` validation.  Per-layout coordinate meanings live in ``_gen.tasks.*``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

__all__ = [
    "Task",
    "SlotParams",
    "SceneParams",
    "N_PER_SLOT",
    "N_PER_TYPED_SLOT",
    "FURNITURE_CLASSES",
    "TILT_RANGE",
    "TILT_MAX_RAD",
    "TILT_MAX_DEG",
    "N_ROOM_APPEARANCE",
    "check_u",
    "discretise",
    "lerp",
    "typed_slot",
]

#: Every layout ends with one room-appearance coordinate ``r``: the floor palette is read
#: at ``r``, the walls at ``tri(3 r)`` (``shapes.materials.wall_coordinate``).
N_ROOM_APPEARANCE = 1

#: Continuous coordinates per furniture slot: hilbert_offset, yaw, style, alpha, beta,
#: appearance, tilt.
N_PER_SLOT = 7

#: The furniture classes a typed slot can take, in class-coordinate bin order.
FURNITURE_CLASSES = ("chair", "table", "desk", "cube")

#: Coordinates per typed furniture slot: a leading class coordinate, then the
#: :data:`N_PER_SLOT` above.
N_PER_TYPED_SLOT = 1 + N_PER_SLOT

#: Object lean magnitude, radians, about the object's local +X axis (free yaw covers
#: every world lean direction).  Tilt is applied at pose assembly and never changes mesh
#: vertices; placement uses the extent of the leaning object (:func:`mesh.tilted_local_frame`).
TILT_MAX_DEG = 20.0
TILT_RANGE = (0.0, math.radians(TILT_MAX_DEG))
TILT_MAX_RAD = TILT_RANGE[1]


def lerp(u: np.ndarray | float, lo: float, hi: float):
    return lo + (hi - lo) * u


def discretise(t, k: int):
    """Map ``[0, 1]`` to integer indices ``[0, k)`` as ``min(k-1, floor(t*k))``."""
    return np.minimum(k - 1, np.floor(np.asarray(t, dtype=np.float64) * k)).astype(
        np.int64
    )


def check_u(u: np.ndarray, dim: int) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    if u.shape[-1] != dim:
        raise ValueError(f"expected last dim {dim}, got {u.shape[-1]}")
    if not np.all(np.isfinite(u)):
        raise ValueError("u contains non-finite values")
    if u.min() < 0.0 or u.max() > 1.0:
        raise ValueError("u must lie in [0,1]")
    return u


@dataclass(frozen=True)
class SlotParams:
    slot: int
    class_name: str
    hilbert_offset: float
    yaw: float
    #: shape 1.  Chair, table, desk: first tied number (``shapes.tied``); cube: side
    #: scale; human: stature.
    alpha: float
    #: shape 2.  Chair, table, desk: the second tied number; cube: form.
    beta: float
    #: renderer-only material key; inert on a human slot.
    appearance: float
    #: lean magnitude in radians about the object's local +X axis.
    tilt: float = 0.0
    #: unit coordinates for a human slot, ``None`` otherwise.
    human_block: np.ndarray | None = None
    #: picks the discrete form (chair six, table three) with Infinigen's probabilities.
    #: Inert on a desk, a cube and a human.
    style: float = 0.0


@dataclass(frozen=True)
class SceneParams:
    u: np.ndarray
    room_width: float
    room_depth: float
    slots: tuple[SlotParams, ...]
    #: the classes this layout can request, for zero-filled count reports
    class_names: tuple[str, ...]
    #: camera azimuth, radians; the camera fields are consumed by ``camera.make_camera``
    camera_azimuth: float
    #: elevation of the camera above the horizontal, radians
    camera_pitch: float
    #: vertical field of view, radians
    camera_fov_y: float
    #: height of the look-at point above the floor, metres
    camera_target_height: float
    #: width of the frame at the look-at plane, metres
    camera_extent: float
    #: renderer-only room-shell colour key ``r`` in ``[0, 1]``, the layout's last coordinate.
    room_appearance: float

    @property
    def camera_target(self) -> np.ndarray:
        """The look-at point: the room centre at the sampled height."""
        return np.array(
            [0.5 * self.room_width, 0.5 * self.room_depth, self.camera_target_height]
        )


def typed_slot(
    u_block: np.ndarray, slot: int, class_edges: tuple[float, ...] | None = None
) -> SlotParams:
    """Decode one :data:`N_PER_TYPED_SLOT`-wide furniture block.

    ``[class, hilbert_offset, yaw, style, alpha, beta, appearance, tilt]``; the class
    is ``discretise(u_block[0], 4)`` over :data:`FURNITURE_CLASSES`, or, given
    ``class_edges`` (the three interior interval edges, increasing), the number of edges
    at or below ``u_block[0]``.
    """
    if class_edges is None:
        k = int(discretise(u_block[0], len(FURNITURE_CLASSES)))
    else:
        k = int(np.searchsorted(class_edges, u_block[0], side="right"))
    return SlotParams(
        slot=slot,
        class_name=FURNITURE_CLASSES[k],
        hilbert_offset=float(u_block[1]),
        yaw=float(u_block[2] * 2.0 * np.pi),
        style=float(u_block[3]),
        alpha=float(u_block[4]),
        beta=float(u_block[5]),
        appearance=float(u_block[6]),
        tilt=float(lerp(u_block[7], *TILT_RANGE)),
    )


@dataclass(frozen=True)
class Task:
    """One parameter layout, as the generator sees it; picklable for spawn workers."""

    name: str
    param_dim: int
    n_slots: int
    decode: Callable[[np.ndarray], SceneParams]
    decode_batch: Callable[[np.ndarray], list]
    #: ceiling on accumulated screen-rect occlusion burden
    tau: float
    #: whether this layout can request a ``human`` slot
    has_human: bool = False
    #: slot classes required to be wholly inside the frame to be placeable
    in_frame_classes: tuple[str, ...] = ()
    #: minimum fraction of a candidate's projected envelope rectangle that must lie in
    #: the image; 0.0 disables the filter (multi-object layouts).
    min_in_frame_fraction: float = 0.0
    #: how a slot's ``t`` picks its cell from the valid set: ``"rank"`` or ``"snap"``
    #: (see ``layout``).
    placement_rule: str = "rank"
