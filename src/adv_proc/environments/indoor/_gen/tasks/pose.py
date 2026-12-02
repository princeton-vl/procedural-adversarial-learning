"""The 49-D human-pose layout: one person plus three typed furniture slots.

Layout of ``u`` (``PARAM_DIM = 49``)::

    index  name                 range                meaning
    0      room_width           [3.0, 4.2] m         room extent along +X
    1      room_depth           [3.0, 4.2] m         room extent along +Y
    2      camera_azimuth       [-11, 11] deg        yaw offset of the camera
    3..5   human slot 0         3 wide               hilbert_offset, yaw, alpha
    6..29  furniture slots 1-3  8 wide each          class, hilbert_offset, yaw, style,
                                                     shape 1, shape 2, appearance, tilt
    30..43 human block          14 wide              identity (30..34), pose (35..43)
    44     camera_pitch         [6, 26] deg
    45     camera_fov_y         [30, 55] deg
    46     camera_target_height [0.7, 1.3] m
    47     camera_extent        [3.0, 3.6] m
    48     room_appearance      [0, 1]               floor colour; walls loop 3x

The human is slot 0. The slot stride is not uniform, so index ``u`` by slot through
:data:`SLOT_BLOCKS`. The camera is not derived from the room or the placed geometry.
"""

from __future__ import annotations

import math

import numpy as np

from ..human.spec import HUMAN_BLOCK_DIM
from ..pipeline.params import (
    FURNITURE_CLASSES,
    N_PER_TYPED_SLOT,
    N_ROOM_APPEARANCE,
    SceneParams,
    SlotParams,
    Task,
    check_u,
    lerp,
    typed_slot,
)

__all__ = [
    "TASK",
    "PARAM_DIM",
    "N_SLOTS",
    "CLASS_NAMES",
    "CAMERA_PITCH_RANGE",
    "CAMERA_FOV_Y_RANGE",
    "CAMERA_TARGET_HEIGHT_RANGE",
    "CAMERA_EXTENT_RANGE",
    "HUMAN_BLOCK_DIM",
    "HUMAN_BLOCK_OFFSET",
    "CAMERA_BLOCK_OFFSET",
    "ROOM_APPEARANCE_INDEX",
    "SLOT_BLOCKS",
    "decode",
    "decode_batch",
    "human_block_of",
    "human_yaw",
]

N_SLOTS = 4
N_GLOBAL = 3

#: A human slot is ``(hilbert_offset, yaw, alpha)``; beta, appearance and tilt are fixed.
N_PER_HUMAN_SLOT = 3

#: ``(start, width)`` of each slot's block within ``u``, slot 0 (the human) first.
SLOT_BLOCKS: tuple[tuple[int, int], ...] = tuple(
    (
        N_GLOBAL + (N_PER_HUMAN_SLOT if _i > 0 else 0) + max(0, _i - 1) * N_PER_TYPED_SLOT,
        N_PER_HUMAN_SLOT if _i == 0 else N_PER_TYPED_SLOT,
    )
    for _i in range(N_SLOTS)
)
#: coordinates for the global block and the slots together
SLOT_DIM = SLOT_BLOCKS[-1][0] + SLOT_BLOCKS[-1][1]  # 30

MAX_HUMANS = 1
MIN_HUMANS = 1
HUMAN_BLOCK_OFFSET = SLOT_DIM  # 30
N_CAMERA = 4
CAMERA_BLOCK_OFFSET = SLOT_DIM + MAX_HUMANS * HUMAN_BLOCK_DIM  # 44
#: the room-appearance coordinate, appended after the camera block
ROOM_APPEARANCE_INDEX = CAMERA_BLOCK_OFFSET + N_CAMERA  # 48
PARAM_DIM = ROOM_APPEARANCE_INDEX + N_ROOM_APPEARANCE  # 49

CLASS_NAMES = FURNITURE_CLASSES + ("human",)

ROOM_WIDTH_RANGE = (3.0, 4.2)
ROOM_DEPTH_RANGE = (3.0, 4.2)
#: Camera yaw offset; at 11 degrees the camera stays inside the side walls of every room.
CAMERA_AZIMUTH_RANGE = (-math.radians(11.0), math.radians(11.0))

CAMERA_PITCH_RANGE = (math.radians(6.0), math.radians(26.0))
#: The standoff is solved from the extent, so fov changes only perspective, not scale.
CAMERA_FOV_Y_RANGE = (math.radians(30.0), math.radians(55.0))
#: Look-at height, hip to chest.
CAMERA_TARGET_HEIGHT_RANGE = (0.7, 1.3)
#: Width of the frame at the look-at plane, in metres.
CAMERA_EXTENT_RANGE = (3.0, 3.6)

#: Human yaw is ``camera_azimuth + pi * (2u - 1)**3``: the full circle, denser facing the
#: camera, with u = 0.5 facing it exactly.
HUMAN_YAW_WARP = 3

#: Maximum pairwise occlusion burden for placement.
TAU = 0.4


def human_yaw(camera_azimuth: float, u_yaw: float) -> float:
    """``u_yaw`` in [0,1] -> a world yaw biased towards the camera.  See :data:`HUMAN_YAW_WARP`."""
    t = 2.0 * float(u_yaw) - 1.0
    return float(camera_azimuth) + math.pi * (t**HUMAN_YAW_WARP)


def human_block_of(u: np.ndarray) -> np.ndarray:
    """The human's coordinate block, a copy of ``u[HUMAN_BLOCK_OFFSET:CAMERA_BLOCK_OFFSET]``."""
    return np.asarray(u[HUMAN_BLOCK_OFFSET:CAMERA_BLOCK_OFFSET], dtype=np.float64)


def _scene(u_row, room_w, room_d, cam_az, slots) -> SceneParams:
    return SceneParams(
        u=np.asarray(u_row, dtype=np.float64).copy(),
        room_width=float(room_w),
        room_depth=float(room_d),
        slots=slots,
        class_names=CLASS_NAMES,
        camera_azimuth=float(cam_az),
        camera_pitch=float(lerp(u_row[CAMERA_BLOCK_OFFSET + 0], *CAMERA_PITCH_RANGE)),
        camera_fov_y=float(lerp(u_row[CAMERA_BLOCK_OFFSET + 1], *CAMERA_FOV_Y_RANGE)),
        camera_target_height=float(
            lerp(u_row[CAMERA_BLOCK_OFFSET + 2], *CAMERA_TARGET_HEIGHT_RANGE)
        ),
        camera_extent=float(lerp(u_row[CAMERA_BLOCK_OFFSET + 3], *CAMERA_EXTENT_RANGE)),
        room_appearance=float(u_row[ROOM_APPEARANCE_INDEX]),
    )


def _decode(u: np.ndarray) -> SceneParams:
    cam_az = float(lerp(u[2], *CAMERA_AZIMUTH_RANGE))
    b, _ = SLOT_BLOCKS[0]
    human = SlotParams(
        slot=0,
        class_name="human",
        hilbert_offset=float(u[b + 0]),
        yaw=human_yaw(cam_az, u[b + 1]),
        alpha=float(u[b + 2]),
        beta=0.0,
        appearance=0.0,
        tilt=0.0,
        human_block=human_block_of(u),
    )
    furniture = tuple(typed_slot(u[SLOT_BLOCKS[i][0] :], i) for i in range(1, N_SLOTS))
    return _scene(
        u,
        lerp(u[0], *ROOM_WIDTH_RANGE),
        lerp(u[1], *ROOM_DEPTH_RANGE),
        cam_az,
        (human,) + furniture,
    )


def decode(u: np.ndarray) -> SceneParams:
    """Decode a single ``(49,)`` unit vector."""
    u = check_u(u, PARAM_DIM)
    if u.ndim != 1:
        raise ValueError(f"decode expects a 1-D vector, got shape {u.shape}")
    return _decode(u)


def decode_batch(u_batch: np.ndarray) -> list[SceneParams]:
    """Batch decode of ``(B, 49)``, row for row identical to :func:`decode`."""
    u_batch = check_u(u_batch, PARAM_DIM)
    if u_batch.ndim != 2:
        raise ValueError(f"decode_batch expects (B, {PARAM_DIM}), got {u_batch.shape}")
    return [_decode(row) for row in u_batch]


#: The human must be wholly in frame to be placeable; furniture may fall outside.
TASK = Task(
    name="pose",
    param_dim=PARAM_DIM,
    n_slots=N_SLOTS,
    decode=decode,
    decode_batch=decode_batch,
    tau=TAU,
    has_human=True,
    in_frame_classes=("human",),
    placement_rule="snap",
)
