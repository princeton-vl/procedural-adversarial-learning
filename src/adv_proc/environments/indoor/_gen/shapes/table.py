"""Table branch, part, material, and calibrated geometry constants.

Port of Infinigen-2 (github.com/princeton-vl/infinigen, src/infinigen2 @ 3f58bb8),
objects/table.py:910 (`dining_table_rand`) and util/mesh.py:604 (`corner_box`).
"""

from __future__ import annotations

__all__ = [
    "TABLE_BRANCHES",
    "UNSUPPORTED_TABLE_BRANCHES",
    "UNSUPPORTED_STRETCHER_INCREMENTS",
    "PART_NAMES",
    "MATERIAL_NAMES",
]

TABLE_BRANCHES = ("dining_straight", "dining_square")
UNSUPPORTED_TABLE_BRANCHES = (
    "dining_pedestal",
    "side_table",
    "coffee_table",
    "cocktail_table",
)
#: Unsupported stretcher increments: 0 is degenerate and 2 is a skip-one ring.
UNSUPPORTED_STRETCHER_INCREMENTS = (0, 2)
SUPPORTED_STRETCHER_INCREMENT = 1

PART_NAMES = ("top", "base")
#: Material slot names from `dining_table_rand`.
MATERIAL_NAMES = ("top_material", "leg_material")

_PART_TOP, _PART_BASE = 0, 1

# The draws themselves (``dining_table_rand``, ``table_top``, ``base_straight_rand``,
# ``base_square_rand``) are the ``TABLE`` rows of :mod:`.tied`.
