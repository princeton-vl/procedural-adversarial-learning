"""Batched geometry generation grouped by topology-qualified keys.

    topology    integer-topology caching
    primitives  the batched geometry primitives the part builders are written in
    parts       batched chair parts and the bases chair and table share
    groups      whole-object builders, batched over a topology-qualified group
    api         the public entry points and the grouping that feeds them
"""

from .api import (
    build_specs_fast,
    generate_scenes_fast,
)

__all__ = [
    "build_specs_fast",
    "generate_scenes_fast",
]
