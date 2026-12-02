"""Geometry: the five object classes, their label ids and their appearance.

Every backend returns geometry in the *anchored* frame (xy bbox centred, lowest vertex
on ``z = 0``) and is a pure function of its parameters -- placement is never an input.

    mesh        ``ObjectMesh`` / ``ObjectRecord`` and the local-frame helpers
    chair table desk cube   the four furniture classes' part/branch vocabularies
    bands       the shared ``(alpha, beta)`` discretisation vocabulary
    subspace    ``(alpha, beta)`` -> ``ShapeSpec``, one table per class
    ids         the global, append-only part / instance id tables
    materials   deterministic palette colour + bounded jitter + object-space noise
    shell       the renderer-only room shell (floor treatment + four walls)

The human is the fifth class but lives in :mod:`.._gen.human`.
"""

from .mesh import ObjectMesh, ObjectRecord
from .subspace import ShapeSpec, slot_spec
from .ids import GLOBAL_PARTS, global_part_id

__all__ = [
    "GLOBAL_PARTS",
    "ObjectMesh",
    "ObjectRecord",
    "ShapeSpec",
    "global_part_id",
    "slot_spec",
]
