"""Global label tables for the rendered instance and part buffers.

Class-local part names map to one flat, append-only global part table. Scene-local
instance ids: 0 background, 1 floor, 2 + slot (slots 0..7), 10 + wall (walls 0..3).
The room shell (floor and walls) is renderer-only: layout and camera never see it.
"""

from __future__ import annotations

__all__ = [
    "BACKGROUND_ID",
    "GROUND_ID",
    "INSTANCE_SLOT_OFFSET",
    "N_SLOT_INSTANCES",
    "WALL_PART_ID",
    "WALL_INSTANCE_OFFSET",
    "N_WALLS",
    "WALL_INSTANCE_IDS",
    "GLOBAL_PARTS",
    "PART_NAME_TO_ID",
    "global_part_id",
    "PART_COLORS",
    "GROUND_COLOR",
    "WALL_COLOR",
    "BACKGROUND_COLOR",
]

BACKGROUND_ID = 0
GROUND_ID = 1
#: instance id of slot `k` is `INSTANCE_SLOT_OFFSET + k`
INSTANCE_SLOT_OFFSET = 2
#: eight object slots occupy instance ids 2..9
N_SLOT_INSTANCES = 8
#: instance id of renderer-only wall `w` is `WALL_INSTANCE_OFFSET + w`, w in 0..3
WALL_INSTANCE_OFFSET = INSTANCE_SLOT_OFFSET + N_SLOT_INSTANCES  # 10
N_WALLS = 4
WALL_INSTANCE_IDS: tuple[int, ...] = tuple(
    WALL_INSTANCE_OFFSET + w for w in range(N_WALLS)
)

#: Append-only global part table.  Index == part id.
GLOBAL_PARTS: tuple[tuple[str, str], ...] = (
    ("background", "background"),  # 0
    ("ground", "ground"),  # 1
    ("chair", "seat"),  # 2
    ("chair", "back"),  # 3
    ("chair", "base"),  # 4
    ("table", "top"),  # 5
    ("table", "base"),  # 6
    ("desk", "top"),  # 7
    ("desk", "legs"),  # 8
    ("cube", "body"),  # 9
    ("room", "wall"),  # 10
    # 11..26: human limb parts in `human.HUMAN_PARTS` order, from the rig's skinning weights
    ("human", "pelvis"),  # 11
    ("human", "torso"),  # 12
    ("human", "neck"),  # 13
    ("human", "head"),  # 14
    ("human", "upperarm.L"),  # 15
    ("human", "upperarm.R"),  # 16
    ("human", "forearm.L"),  # 17
    ("human", "forearm.R"),  # 18
    ("human", "hand.L"),  # 19
    ("human", "hand.R"),  # 20
    ("human", "thigh.L"),  # 21
    ("human", "thigh.R"),  # 22
    ("human", "shank.L"),  # 23
    ("human", "shank.R"),  # 24
    ("human", "foot.L"),  # 25
    ("human", "foot.R"),  # 26
)

PART_NAME_TO_ID: dict[tuple[str, str], int] = {
    key: i for i, key in enumerate(GLOBAL_PARTS)
}


def global_part_id(class_name: str, part_name: str) -> int:
    """Map a class-local part name to its global id; raises on an unregistered pair."""
    try:
        return PART_NAME_TO_ID[(class_name, part_name)]
    except KeyError:
        raise KeyError(
            f"part ({class_name!r}, {part_name!r}) is not in the global part table; "
            f"add it to GLOBAL_PARTS (append only, never renumber)"
        ) from None


#: Label-visualisation colour per global part id, linear 0-1 RGB (index == part id).
#: The RGB renderer uses :mod:`_gen.shapes.materials` instead.
PART_COLORS: tuple[tuple[float, float, float], ...] = (
    (0.06, 0.07, 0.09),  # 0 background
    (0.72, 0.70, 0.66),  # 1 ground
    (0.82, 0.29, 0.36),  # 2 chair seat
    (0.62, 0.18, 0.25),  # 3 chair back
    (0.40, 0.12, 0.17),  # 4 chair base
    (0.18, 0.53, 0.67),  # 5 table top
    (0.11, 0.33, 0.44),  # 6 table base
    (0.25, 0.64, 0.30),  # 7 desk top
    (0.15, 0.42, 0.20),  # 8 desk legs
    (0.94, 0.64, 0.01),  # 9 cube body
    (0.78, 0.80, 0.84),  # 10 room wall
    # 11..26 human limbs: one hue ramp; left/right differ by lightness
    (0.86, 0.34, 0.52),  # 11 pelvis
    (0.78, 0.26, 0.62),  # 12 torso
    (0.66, 0.30, 0.74),  # 13 neck
    (0.54, 0.34, 0.84),  # 14 head
    (0.42, 0.44, 0.88),  # 15 upperarm.L
    (0.24, 0.30, 0.70),  # 16 upperarm.R
    (0.32, 0.60, 0.88),  # 17 forearm.L
    (0.18, 0.42, 0.70),  # 18 forearm.R
    (0.28, 0.76, 0.82),  # 19 hand.L
    (0.16, 0.56, 0.62),  # 20 hand.R
    (0.30, 0.78, 0.56),  # 21 thigh.L
    (0.18, 0.58, 0.38),  # 22 thigh.R
    (0.52, 0.82, 0.36),  # 23 shank.L
    (0.36, 0.62, 0.22),  # 24 shank.R
    (0.80, 0.82, 0.30),  # 25 foot.L
    (0.60, 0.60, 0.18),  # 26 foot.R
)
assert len(PART_COLORS) == len(GLOBAL_PARTS)

BACKGROUND_COLOR = PART_COLORS[BACKGROUND_ID]
GROUND_COLOR = PART_COLORS[GROUND_ID]
WALL_PART_ID = PART_NAME_TO_ID[("room", "wall")]
WALL_COLOR = PART_COLORS[WALL_PART_ID]
