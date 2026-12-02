"""Cached draw topology for a posed body and its garments as one indexed mesh."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..shapes.mesh import ObjectMesh
from .garment import outfit
from .taxonomy import HUMAN_MATERIALS, HUMAN_PARTS, N_VERTICES, human_topology

# ------------------------------------------------------------------------ mesh build
@dataclass(frozen=True)
class DrawTopology:
    """Body faces not hidden by clothing, then garment faces, in one indexed vertex array."""

    faces: np.ndarray  # (F, 3) int32 into the concatenated vertex array
    face_part_ids: np.ndarray  # (F,) int32 into HUMAN_PARTS -- the label channel
    face_material_ids: np.ndarray  # (F,) int32 into HUMAN_MATERIALS
    #: ``None`` when nude (coloured by part); when dressed, the material id, so a sleeve
    #: is coloured apart from the forearm it covers while sharing its part label.
    face_color_ids: np.ndarray | None
    n_verts: int  # 13718 + sum of garment vertex counts
    n_body_faces_kept: int
    outfit_key: str


@lru_cache(maxsize=4)
def human_draw_topology() -> DrawTopology:
    """Body topology + the worn outfit, welded into one indexed mesh."""
    topo = human_topology()
    wear = outfit()
    hidden = wear.hidden_body_faces
    keep = np.ones(len(topo.faces), dtype=bool)
    if hidden.size:
        if int(hidden.max()) >= len(topo.faces):
            raise AssertionError(
                "a garment hides a body face index outside the committed taxonomy; the "
                "artifact and assets/human_part_faces.npz disagree on face order"
            )
        keep[hidden] = False
    faces = [topo.faces[keep]]
    parts = [topo.face_part_ids[keep]]
    # Dressed bodies use skin for retained body faces; nude bodies use part-derived materials.
    mats = [
        np.zeros(int(keep.sum()), dtype=np.int32)
        if wear.garments
        else topo.face_material_ids[keep]
    ]
    off = N_VERTICES
    for g in wear.garments:
        if tuple(g.meta["part_names"]) != HUMAN_PARTS:
            raise AssertionError(f"{g.name} part table != HUMAN_PARTS")
        if tuple(g.meta["material_names"]) != HUMAN_MATERIALS:
            raise AssertionError(f"{g.name} material table != HUMAN_MATERIALS")
        # Sorting by part gives contiguous colour runs; faces index only garment vertices.
        order = np.argsort(g.face_part_ids, kind="stable")
        faces.append(g.faces[order].astype(np.int32) + off)
        parts.append(g.face_part_ids[order])
        mats.append(g.face_material_ids[order])
        off += g.n_verts
    mat_ids = np.ascontiguousarray(np.concatenate(mats), dtype=np.int32)
    return DrawTopology(
        faces=np.ascontiguousarray(np.concatenate(faces), dtype=np.int32),
        face_part_ids=np.ascontiguousarray(np.concatenate(parts), dtype=np.int32),
        face_material_ids=mat_ids,
        face_color_ids=mat_ids if wear.garments else None,
        n_verts=off,
        n_body_faces_kept=int(keep.sum()),
        outfit_key=wear.key,
    )


def build_human_mesh(
    local_verts: np.ndarray, local_extent: np.ndarray | None = None
) -> ObjectMesh:
    """Wrap anchored local vertices in the shared topology.

    ``local_verts`` is ``(V, 3)`` float32, body then garment vertices, xy-centred with
    ``z_min == 0``.
    """
    topo = human_draw_topology()
    v = np.ascontiguousarray(local_verts, dtype=np.float32)
    if v.shape != (topo.n_verts, 3):
        raise ValueError(f"expected ({topo.n_verts}, 3) vertices, got {v.shape}")
    mesh = ObjectMesh(
        verts=v,
        faces=topo.faces,
        face_part_ids=topo.face_part_ids,
        face_material_ids=topo.face_material_ids,
        part_names=HUMAN_PARTS,
        material_names=HUMAN_MATERIALS,
        face_color_ids=topo.face_color_ids,
        color_names=None if topo.face_color_ids is None else HUMAN_MATERIALS,
        # The whole human shades flat, without the u-dependent noise field.
        n_flat_verts=topo.n_verts,
        # Precomputed by the batched forward.
        local_extent=(
            None if local_extent is None
            else np.asarray(local_extent, dtype=np.float64)
        ),
    )
    return mesh
