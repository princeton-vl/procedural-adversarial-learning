"""Clothing: a fixed, unparametrised outfit welded onto the human body mesh.

A top and a bottom from ``assets/garments/`` (CC0 MakeHuman/MPFB2), named by
``capsule.json``.  Each ``.npz`` is a fixed sparse affine map from the unposed
19,158-vertex MakeHuman body to the garment vertices, plus a sparse LBS table.  Garment
vertices are appended to the human mesh and carry the person's instance id.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

__all__ = [
    "GARMENT_DIR",
    "CAPSULE_PATH",
    "Garment",
    "Outfit",
    "load_garment",
    "outfit",
    "outfit_key",
    "resolve_outfit",
]

GARMENT_DIR = Path(__file__).with_name("assets") / "garments"
CAPSULE_PATH = GARMENT_DIR / "capsule.json"

#: Full MakeHuman base-mesh vertex count (``topology="anny-full"``), addressed by every
#: ``ref_idx``; these indices are not valid into the reduced 13,718-vertex body.
N_FULL_VERTS = 19158


@lru_cache(maxsize=1)
def capsule() -> dict:
    """``capsule.json``: which compiled garments are worn, and their hashes."""
    if not CAPSULE_PATH.exists():
        raise FileNotFoundError(
            f"{CAPSULE_PATH} is missing; the garment capsule is a committed asset"
        )
    return json.loads(CAPSULE_PATH.read_text())


@dataclass(frozen=True)
class Garment:
    """One compiled garment artifact."""

    name: str
    slot: str  # "top" | "bottom"
    #: (Vg, 3) int32 -- three full-mesh body vertices per garment vertex
    ref_idx: np.ndarray
    #: (Vg, 3) float32 -- their weights. Rows sum to 1 and are not confined to [0, 1].
    ref_w: np.ndarray
    #: (Vg, 3) float32 -- rest offset, scaled at runtime by the body's own measurements
    offset: np.ndarray
    scale_pairs: np.ndarray  # (3, 2) int32
    scale_den: np.ndarray  # (3,) float32
    scale_sign: np.ndarray  # (3,) float32
    faces: np.ndarray  # (F, 3) int32 into this garment's own vertices
    lbs_idx: np.ndarray  # (Vg, 8) int32 into anny's 104 bones
    lbs_w: np.ndarray  # (Vg, 8) float32, non-negative, rows sum to 1
    #: (H,) int32 body face indices hidden by this garment (``human_part_faces.npz`` order)
    hidden_faces: np.ndarray
    face_part_ids: np.ndarray  # (F,) int32 into HUMAN_PARTS
    face_material_ids: np.ndarray  # (F,) int32 into HUMAN_MATERIALS
    body_sel_idx: np.ndarray  # (13718,) int32 into the full mesh
    meta: dict

    @property
    def n_verts(self) -> int:
        return int(self.ref_idx.shape[0])

    @property
    def n_tris(self) -> int:
        return int(self.faces.shape[0])


def _artifact_path(name: str) -> Path:
    p = GARMENT_DIR / f"{name}.npz"
    if not p.exists():
        have = sorted(q.stem for q in GARMENT_DIR.glob("*.npz"))
        raise FileNotFoundError(f"no compiled garment {name!r} in {GARMENT_DIR}; have {have}")
    return p


@lru_cache(maxsize=8)
def load_garment(name: str) -> Garment:
    """Load and validate one artifact.  Cached per process."""
    z = np.load(_artifact_path(name), allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    g = Garment(
        name=name,
        slot=str(meta["slot"]),
        ref_idx=np.ascontiguousarray(z["ref_idx"], dtype=np.int64),
        ref_w=np.ascontiguousarray(z["ref_w"], dtype=np.float32),
        offset=np.ascontiguousarray(z["offset"], dtype=np.float32),
        scale_pairs=np.ascontiguousarray(z["scale_pairs"], dtype=np.int64),
        scale_den=np.ascontiguousarray(z["scale_den"], dtype=np.float32),
        scale_sign=np.ascontiguousarray(z["scale_sign"], dtype=np.float32),
        faces=np.ascontiguousarray(z["faces"], dtype=np.int32),
        lbs_idx=np.ascontiguousarray(z["lbs_idx"], dtype=np.int64),
        lbs_w=np.ascontiguousarray(z["lbs_w"], dtype=np.float32),
        hidden_faces=np.ascontiguousarray(z["hidden_faces"], dtype=np.int64),
        face_part_ids=np.ascontiguousarray(z["part_id"], dtype=np.int32),
        face_material_ids=np.ascontiguousarray(z["material_id"], dtype=np.int32),
        body_sel_idx=np.ascontiguousarray(z["body_sel_idx"], dtype=np.int64),
        meta=meta,
    )
    if int(g.ref_idx.max()) >= N_FULL_VERTS or int(g.scale_pairs.max()) >= N_FULL_VERTS:
        raise AssertionError(
            f"{name}: a body reference index is outside the {N_FULL_VERTS}-vertex full "
            "mesh, so this artifact was not compiled against topology='anny-full'"
        )
    if meta.get("parametrized", False) or int(meta.get("param_dim_unchanged", 44)) != 44:
        raise AssertionError(f"{name} claims to be parameterized; clothing must not read u")
    return g


@dataclass(frozen=True)
class Outfit:
    """The garments worn, in render order."""

    key: str
    garments: tuple[Garment, ...]

    @property
    def n_verts(self) -> int:
        return sum(g.n_verts for g in self.garments)

    @property
    def hidden_body_faces(self) -> np.ndarray:
        """Union of per-garment hidden body faces."""
        if not self.garments:
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.concatenate([g.hidden_faces for g in self.garments]))

    @property
    def body_sel_idx(self) -> np.ndarray | None:
        return self.garments[0].body_sel_idx if self.garments else None


def resolve_outfit() -> tuple[str, tuple[str, ...]]:
    """``(key, garment names in render order)``: bottom then top, from ``capsule.json``."""
    cap = capsule()
    return "capsule", (cap["selected"]["bottom"], cap["selected"]["top"])


@lru_cache(maxsize=4)
def outfit() -> Outfit:
    """The worn outfit.  Cached."""
    key, names = resolve_outfit()
    gs = tuple(load_garment(n) for n in names)
    if gs:
        sel = gs[0].body_sel_idx
        for g in gs[1:]:
            if not np.array_equal(g.body_sel_idx, sel):
                raise AssertionError(
                    f"{g.name} and {gs[0].name} disagree on body_sel_idx; they were not "
                    "compiled against the same body and cannot be worn together"
                )
        if len({g.slot for g in gs}) != len(gs):
            raise AssertionError(f"two garments in slot(s) {[g.slot for g in gs]}")
    return Outfit(key=key, garments=gs)


def outfit_key() -> str:
    """Short outfit tag used in :func:`_gen.human.taxonomy.branch_key`."""
    o = outfit()
    return "nude" if not o.garments else "+".join(g.name for g in o.garments)
