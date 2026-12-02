"""The two chair-segmentation layouts: 69-D (eight slots) and 13-D (one object).

Both are three globals, ``n`` typed slots (:func:`_gen.pipeline.params.typed_slot`),
camera pitch, then room appearance.

``u`` at 69-D::

    index  name                 range                meaning
    0      room_width           [5.0, 7.0] m         room extent along +X
    1      room_depth           [5.0, 7.0] m         room extent along +Y
    2      camera_azimuth       [-15, 15] deg        yaw offset of the camera
    3+8i+0 class                4 equal bins         chair / table / desk / cube
    3+8i+1 hilbert_offset       [0, 1)               where in Hilbert order slot i scans
    3+8i+2 yaw                  [0, 2pi)             object yaw about +Z
    3+8i+3 style                [0, 1]               discrete form, Infinigen's weights
    3+8i+4 shape 1              [0, 1]               first tied measurement coordinate
    3+8i+5 shape 2              [0, 1]               second tied measurement coordinate
    3+8i+6 appearance           [0, 1]               light-to-dark material colour
    3+8i+7 tilt                 [0, 20 deg] rad      lean about the object's own +X
    67     camera_pitch         [6, 26] deg          camera elevation
    68     room_appearance      [0, 1]               floor colour; walls loop 3x

A scene may hold any multiset of classes, including none of the target class.

``u`` at 13-D is the same globals (azimuth over [-0.35, 0.35] rad), one typed slot, pitch
at ``u[11]`` and room appearance at ``u[12]``; its class coordinate gives chair half the
interval (:data:`CLASS_EDGES_SINGLE`).  The camera depends on ``u`` alone.
"""

from __future__ import annotations

import math

import numpy as np

from ..pipeline.params import (
    FURNITURE_CLASSES,
    N_PER_TYPED_SLOT,
    N_ROOM_APPEARANCE,
    SceneParams,
    Task,
    check_u,
    discretise,
    lerp,
    typed_slot,
)

__all__ = [
    "TASK",
    "TASK_SINGLE",
    "PARAM_DIM",
    "PARAM_DIM_SINGLE",
    "N_SLOTS",
    "N_SLOTS_SINGLE",
    "N_GLOBAL",
    "N_GLOBAL_SINGLE",
    "CLASS_NAMES",
    "ROOM_WIDTH_RANGE_SINGLE",
    "ROOM_DEPTH_RANGE_SINGLE",
    "PITCH_INDEX",
    "PITCH_INDEX_SINGLE",
    "ROOM_APPEARANCE_INDEX",
    "ROOM_APPEARANCE_INDEX_SINGLE",
    "CAMERA_INSET",
    "CAMERA_PITCH_RANGE",
    "CAMERA_FOV_Y",
    "CAMERA_TARGET_HEIGHT",
    "decode",
    "decode_batch",
    "decode_single",
    "decode_batch_single",
    "class_index_from_u",
    "CLASS_EDGES_SINGLE",
]

N_SLOTS = 8
#: room width, room depth, camera azimuth; shared by both layouts
N_GLOBAL = 3
#: 3 global + 8 typed slots x 8 + 1 camera pitch + 1 room appearance.
PARAM_DIM = N_GLOBAL + N_SLOTS * N_PER_TYPED_SLOT + 1 + N_ROOM_APPEARANCE  # 69
#: index of the pitch coordinate in both layouts: second to last
PITCH_INDEX = PARAM_DIM - 2  # 67
#: index of the room-appearance coordinate in both layouts: always last
ROOM_APPEARANCE_INDEX = PARAM_DIM - 1  # 68

N_GLOBAL_SINGLE = N_GLOBAL
N_SLOTS_SINGLE = 1
PARAM_DIM_SINGLE = (
    N_GLOBAL_SINGLE + N_SLOTS_SINGLE * N_PER_TYPED_SLOT + 1 + N_ROOM_APPEARANCE
)  # 13
PITCH_INDEX_SINGLE = PARAM_DIM_SINGLE - 2  # 11
ROOM_APPEARANCE_INDEX_SINGLE = PARAM_DIM_SINGLE - 1  # 12

CLASS_NAMES = FURNITURE_CLASSES
N_CLASSES = len(CLASS_NAMES)

#: Interior edges of the 13-D layout's class intervals over :data:`CLASS_NAMES`: chair
#: ``[0, 1/2)``, table ``[1/2, 2/3)``, desk ``[2/3, 5/6)``, cube ``[5/6, 1]``.
CLASS_EDGES_SINGLE = (1.0 / 2.0, 2.0 / 3.0, 5.0 / 6.0)

# Room size in metres.
ROOM_WIDTH_RANGE = (5.0, 7.0)
ROOM_DEPTH_RANGE = (5.0, 7.0)

#: Room size for the 13-D single-object layout, in metres.
ROOM_WIDTH_RANGE_SINGLE = (2.2, 2.9)
ROOM_DEPTH_RANGE_SINGLE = (2.2, 2.9)

#: Camera yaw offset for the 69-D layout; at 15 degrees the camera stays inside the room.
CAMERA_AZIMUTH_RANGE = (-math.radians(15.0), math.radians(15.0))
#: Camera yaw offset for the 13-D layout.
CAMERA_AZIMUTH_RANGE_SINGLE = (-0.35, 0.35)

#: Metres trimmed off each side of the room to get the frame width at the look-at plane.
CAMERA_INSET = 0.75
#: Camera pitch range.
CAMERA_PITCH_RANGE = (math.radians(6.0), math.radians(26.0))
#: Fixed vertical field of view.
CAMERA_FOV_Y = math.radians(40.0)
#: Look-at height, metres (roughly furniture mid-height).
CAMERA_TARGET_HEIGHT = 0.9

#: Minimum fraction of the single object's screen rectangle inside the image for a cell
#: to be placeable (13-D layout only).
MIN_IN_FRAME_FRACTION_SINGLE = 0.6

#: Maximum pairwise occlusion burden for placement.
TAU = 0.6


def camera_extent(room_width: float, room_depth: float) -> float:
    """Frame width at the look-at plane, metres: the room diagonal less ``CAMERA_INSET`` per side."""
    inset = 2.0 * CAMERA_INSET
    return float(np.hypot(room_width - inset, room_depth - inset))


def class_index_from_u(t: float, single: bool = False) -> int:
    """Map ``[0,1]`` to a class index: four equal-width intervals at 69-D, or
    :data:`CLASS_EDGES_SINGLE` at 13-D (``single``)."""
    if single:
        return int(np.searchsorted(CLASS_EDGES_SINGLE, t, side="right"))
    return int(discretise(t, N_CLASSES))


def _scene(u_row, room_w, room_d, cam_az, pitch_u, room_u, slots) -> SceneParams:
    room_w = float(room_w)
    room_d = float(room_d)
    return SceneParams(
        u=np.asarray(u_row, dtype=np.float64).copy(),
        room_width=room_w,
        room_depth=room_d,
        slots=slots,
        class_names=CLASS_NAMES,
        camera_azimuth=float(cam_az),
        camera_pitch=float(lerp(pitch_u, *CAMERA_PITCH_RANGE)),
        camera_fov_y=CAMERA_FOV_Y,
        camera_target_height=CAMERA_TARGET_HEIGHT,
        camera_extent=camera_extent(room_w, room_d),
        room_appearance=float(room_u),
    )


def _decode(
    u, n_slots, room_w_range, room_d_range, az_range, class_edges=None
) -> SceneParams:
    slots = tuple(
        typed_slot(u[N_GLOBAL + N_PER_TYPED_SLOT * i :], i, class_edges)
        for i in range(n_slots)
    )
    return _scene(
        u,
        lerp(u[0], *room_w_range),
        lerp(u[1], *room_d_range),
        lerp(u[2], *az_range),
        u[-2],  # camera pitch
        u[-1],  # room appearance
        slots,
    )


def decode(u: np.ndarray) -> SceneParams:
    """Decode a single ``(69,)`` unit vector."""
    u = check_u(u, PARAM_DIM)
    if u.ndim != 1:
        raise ValueError(f"decode expects a 1-D vector, got shape {u.shape}")
    return _decode(u, N_SLOTS, ROOM_WIDTH_RANGE, ROOM_DEPTH_RANGE, CAMERA_AZIMUTH_RANGE)


def decode_batch(u_batch: np.ndarray) -> list[SceneParams]:
    """Batch decode of ``(B, 69)``, row for row identical to :func:`decode`."""
    u_batch = check_u(u_batch, PARAM_DIM)
    if u_batch.ndim != 2:
        raise ValueError(f"decode_batch expects (B, {PARAM_DIM}), got {u_batch.shape}")
    return [
        _decode(row, N_SLOTS, ROOM_WIDTH_RANGE, ROOM_DEPTH_RANGE, CAMERA_AZIMUTH_RANGE)
        for row in u_batch
    ]


def decode_single(u: np.ndarray) -> SceneParams:
    """Decode a single ``(13,)`` unit vector into the same :class:`SceneParams`."""
    u = check_u(u, PARAM_DIM_SINGLE)
    if u.ndim != 1:
        raise ValueError(f"decode_single expects a 1-D vector, got shape {u.shape}")
    return _decode(
        u, N_SLOTS_SINGLE, ROOM_WIDTH_RANGE_SINGLE, ROOM_DEPTH_RANGE_SINGLE,
        CAMERA_AZIMUTH_RANGE_SINGLE, CLASS_EDGES_SINGLE,
    )


def decode_batch_single(u_batch: np.ndarray) -> list[SceneParams]:
    """Batch decode of ``(B, 13)``, row for row identical to :func:`decode_single`."""
    u_batch = check_u(u_batch, PARAM_DIM_SINGLE)
    if u_batch.ndim != 2:
        raise ValueError(
            f"decode_batch_single expects (B, {PARAM_DIM_SINGLE}), got {u_batch.shape}"
        )
    return [
        _decode(
            row, N_SLOTS_SINGLE, ROOM_WIDTH_RANGE_SINGLE, ROOM_DEPTH_RANGE_SINGLE,
            CAMERA_AZIMUTH_RANGE_SINGLE, CLASS_EDGES_SINGLE,
        )
        for row in u_batch
    ]


TASK = Task(
    name="chair",
    param_dim=PARAM_DIM,
    n_slots=N_SLOTS,
    decode=decode,
    decode_batch=decode_batch,
    tau=TAU,
    placement_rule="snap",
)

TASK_SINGLE = Task(
    name="chair_single",
    param_dim=PARAM_DIM_SINGLE,
    n_slots=N_SLOTS_SINGLE,
    decode=decode_single,
    decode_batch=decode_batch_single,
    tau=TAU,
    min_in_frame_fraction=MIN_IN_FRAME_FRACTION_SINGLE,
)
