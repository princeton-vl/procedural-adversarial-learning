"""Chair branch, part, material, and calibrated geometry constants."""

from __future__ import annotations

from .bands import clip_gaussian_quantile

__all__ = [
    "CHAIR_BRANCHES",
    "UNSUPPORTED_CHAIR_BRANCHES",
    "PART_NAMES",
    "MATERIAL_NAMES",
]

CHAIR_BRANCHES = (
    "dining_slat_straight",
    "dining_slat_square",
    "dining_solid_straight",
    "dining_solid_square",
)
#: Chair branch keys unsupported by this backend.
UNSUPPORTED_CHAIR_BRANCHES = (
    "dining_slat_wheeled",
    "dining_solid_wheeled",
    "office_curvy_straight",
    "office_curvy_square",
    "office_curvy_wheeled",
    "office_round_straight",
    "office_round_square",
    "office_round_wheeled",
)

PART_NAMES = ("seat", "back", "base")
#: Material *slot* names from ``dining_chair_rand``.
MATERIAL_NAMES = ("seat_material", "backrest_material", "slat_material", "leg_material")

_PART_SEAT, _PART_BACK, _PART_BASE = 0, 1, 2

#: Solid-back dimensions in metres, pinned at the upstream ``_dining_solid_back`` medians.
_SOLID_DEPTH_M = clip_gaussian_quantile(0.5, 0.05, 0.015, 0.03, 0.10)
_SOLID_TOP_RISE_M = clip_gaussian_quantile(0.5, 0.03, 0.04, 0.0, 0.15)
