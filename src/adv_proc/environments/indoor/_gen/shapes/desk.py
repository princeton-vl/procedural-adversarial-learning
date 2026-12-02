"""Desk branch, part, material, and calibrated geometry constants.

Port of Infinigen-2 (github.com/princeton-vl/infinigen, src/infinigen2 @ 3f58bb8),
objects/desk.py:134 (`_desk_geometry`) and :195 (`desk_rand`).
"""

from __future__ import annotations

__all__ = [
    "DESK_BRANCHES",
    "UNSUPPORTED_DESK_BRANCHES",
    "PART_NAMES",
    "MATERIAL_NAMES",
]


#: Exactly one desk shape, with 4 legs.
DESK_BRANCHES = ("desk_v2_4leg",)
#: Desk branch keys unsupported by this backend.
UNSUPPORTED_DESK_BRANCHES = ("desk_v1_simple_desk_with_drawers",)

PART_NAMES = ("top", "legs")
#: Material slots from `desk_rand`.
MATERIAL_NAMES = ("top_material", "leg_material")

_PART_TOP, _PART_LEGS = 0, 1

# The ``desk_rand`` draws are the ``DESK`` rows of :mod:`.tied`.
CYLINDER_VERTICES = 32  # upstream constant
