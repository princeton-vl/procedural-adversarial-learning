"""Batch-level human geometry, built before placement and addressed by spec key."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..shapes.mesh import ObjectMesh
from ..shapes.subspace import ShapeSpec
from .bank import BodyBatch, forward_humans
from .build import build_human_mesh
from .spec import HumanSpec
from .taxonomy import branch_key

__all__ = [
    "HumanTable",
    "human_specs_of_batch",
    "build_human_table",
]


@dataclass
class HumanTable:
    """Built bodies for one batch, keyed by :attr:`HumanSpec.key` (exact, deduplicated)."""

    #: spec key -> ``(branch_key, ObjectMesh, local_dims (3,), diagnostics)``
    entries: dict[tuple, tuple]
    #: the order the bodies were sent to anny in
    order: list[tuple]
    #: the batch's forward-pass output; ``None`` on a :meth:`subset`
    body_batch: BodyBatch | None

    def subset(self, params) -> "HumanTable":
        """Return entries needed by ``params`` without the batch-wide ``body_batch``."""
        keys = {s.key for s in human_specs_of_batch(params)}
        return HumanTable(
            entries={k: v for k, v in self.entries.items() if k in keys},
            order=[k for k in self.order if k in keys],
            body_batch=None,
        )

    def lookup(self, spec: ShapeSpec):
        """The ``build=`` hook's human branch; raises on a miss."""
        try:
            return self.entries[spec.human.key]
        except KeyError:
            raise KeyError(
                "this human is not in the batch's body table; the table must be built "
                "from the same u_batch the scenes are generated from (a miss here "
                "would otherwise be silently patched by a fresh anny call, which is "
                "exactly the per-scene call this design exists to avoid)"
            ) from None


def human_specs_of_batch(params) -> list[HumanSpec]:
    """Every distinct body requested by decoded ``SceneParams``, in first-appearance order."""
    from ..shapes.subspace import slot_spec

    seen: dict[tuple, HumanSpec] = {}
    for p in params:
        for s in p.slots:
            if s.class_name != "human":
                continue
            spec = slot_spec("human", s.alpha, s.beta, s.human_block).human
            seen.setdefault(spec.key, spec)
    return list(seen.values())


def build_human_table(
    params,
    *,
    device: str = "cuda",
) -> HumanTable:
    """Build every body of a batch with one anny call and wrap each as an ``ObjectMesh``."""
    return _table_from_specs(
        human_specs_of_batch(params), device=device
    )


def _table_from_specs(specs, *, device: str) -> HumanTable:
    bb = forward_humans(specs, device=device)
    key = branch_key()
    entries: dict[tuple, tuple] = {}
    for i, spec in enumerate(specs):
        mesh: ObjectMesh = build_human_mesh(bb.verts[i], bb.local_dims[i])
        diag = {
            "stance": spec.stance,
            "phenotype": list(spec.phenotype),
            "modifiers": list(spec.modifiers),
            "latent": list(spec.latent),
            "rotvecs": np.asarray(spec.rotvecs, dtype=np.float64),
            "posed_dims": bb.dims[i].tolist(),
            # (23, 3) in the same local frame as mesh.verts
            "keypoints_local": bb.keypoints_local[i],
            "anny_anchor": bb.anchor[i].tolist(),
        }
        diag.update(spec.source)
        entries[spec.key] = (key, mesh, np.asarray(bb.dims[i], dtype=np.float64), diag)
    return HumanTable(entries=entries, order=[s.key for s in specs], body_batch=bb)
