"""Cube primitive: part/material names, branch table and side range.

The boxes themselves are emitted by :mod:`_gen.pipeline.fastgen.groups`.
"""

from __future__ import annotations

__all__ = ["CUBE_BRANCHES", "PART_NAMES", "MATERIAL_NAMES"]

PART_NAMES = ("body",)
MATERIAL_NAMES = ("cube_a", "cube_b", "cube_c", "cube_d")

#: Discrete branches. ``uniform`` is a true cube; ``slab`` is a wide flat box;
#: ``pillar`` is a tall narrow box.  All three share the same topology (12 tris).
CUBE_BRANCHES = ("cube_uniform", "cube_slab", "cube_pillar")

_SIDE_RANGE = (0.30, 0.70)
