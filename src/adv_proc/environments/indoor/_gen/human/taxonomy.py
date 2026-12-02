"""Pinned body constants: anny version and topology, parts and materials.

Also loads the committed part-taxonomy asset ``assets/human_part_faces.npz``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .garment import outfit_key

# ------------------------------------------------------------------ pinned constants
#: The anny release the part taxonomy, keypoint regressor and pose axes were derived from.
ANNY_VERSION = "0.6.0"
ANNY_TOPOLOGY = "anny"
#: Fit topology: the 19,158-vertex ``base.obj`` order addressed by garment MHCLOs.
#: Rendered bodies use :data:`ANNY_TOPOLOGY`.
ANNY_FIT_TOPOLOGY = "anny-full"
ANNY_RIG = "anny"
POSE_PARAMETERIZATION = "local-ref"
KEYPOINT_SET = "coco23"
DECIMATION = "none"

#: Pinned topology dimensions for anny 0.6.0.
N_VERTICES = 13718
N_FULL_VERTICES = 19158
N_TRIANGLES = 27420
N_BONES = 104
N_PHENOTYPES = 6
N_LOCAL_MODIFIERS = 254
N_KEYPOINTS = 23

#: 16 limb-level parts; must match the committed asset's table (asserted below).
HUMAN_PARTS: tuple[str, ...] = (
    "pelvis", "torso", "neck", "head",
    "upperarm.L", "upperarm.R", "forearm.L", "forearm.R", "hand.L", "hand.R",
    "thigh.L", "thigh.R", "shank.L", "shank.R", "foot.L", "foot.R",
)

#: Three materials: bare skin, an upper garment, a lower garment.  A face's material is
#: derived from its part via :data:`GARMENT_REGION`.
HUMAN_MATERIALS: tuple[str, ...] = ("skin", "top", "bottom")

#: Part -> garment region at maximal garment extent (long sleeves, full-length legs).
#: Shorter garments are a colour decision (skin-coloured forearms), so
#: ``face_material_ids`` stays a constant of the topology.
GARMENT_REGION: dict[str, str] = {
    "neck": "skin", "head": "skin", "hand.L": "skin", "hand.R": "skin",
    "foot.L": "skin", "foot.R": "skin",
    "torso": "top", "upperarm.L": "top", "upperarm.R": "top",
    "forearm.L": "top", "forearm.R": "top",
    "pelvis": "bottom", "thigh.L": "bottom", "thigh.R": "bottom",
    "shank.L": "bottom", "shank.R": "bottom",
}
#: Parts whose covering varies by garment variant, and the region they revert to.
GARMENT_OPTIONAL: dict[str, str] = {
    "forearm.L": "skin", "forearm.R": "skin", "shank.L": "skin", "shank.R": "skin",
}

#: One topology, therefore one branch.
HUMAN_BRANCHES: tuple[str, ...] = ("human_anny",)
UNSUPPORTED_HUMAN_BRANCHES: tuple[str, ...] = ()

_ASSET = Path(__file__).with_name("assets") / "human_part_faces.npz"


def branch_key() -> str:
    """``branch_key`` encoding topology, rig, pose parameterization, keypoints, decimation
    and outfit; bodies sharing a key share one face buffer."""
    return (
        f"human_{ANNY_TOPOLOGY}_{ANNY_RIG}_{POSE_PARAMETERIZATION}"
        f"_{KEYPOINT_SET}_dec-{DECIMATION}_wear-{outfit_key()}"
    )


# ------------------------------------------------------------------------- topology
@dataclass(frozen=True)
class HumanTopology:
    """The constants of the shared body topology, loaded once from the asset."""

    faces: np.ndarray  # (F, 3) int32, sorted so part ids form 16 runs
    face_part_ids: np.ndarray  # (F,) int32 into HUMAN_PARTS
    face_material_ids: np.ndarray  # (F,) int32 into HUMAN_MATERIALS
    face_permutation: np.ndarray  # (F,) int64 into anny's native face order
    meta: dict


@lru_cache(maxsize=1)
def human_topology() -> HumanTopology:
    """Load the committed part-taxonomy asset (cached)."""
    if not _ASSET.exists():
        raise FileNotFoundError(
            f"{_ASSET} is missing; it is a committed asset"
        )
    z = np.load(_ASSET, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    if tuple(meta["parts"]) != HUMAN_PARTS:
        raise AssertionError(
            f"asset part table {meta['parts']} != HUMAN_PARTS {list(HUMAN_PARTS)}; "
            "regenerate the asset and the label table together"
        )
    if meta["anny_version"] != ANNY_VERSION or meta["topology"] != ANNY_TOPOLOGY:
        raise AssertionError(
            f"asset was built against anny {meta['anny_version']}/{meta['topology']}, "
            f"this module pins {ANNY_VERSION}/{ANNY_TOPOLOGY}"
        )
    faces = np.ascontiguousarray(z["faces"], dtype=np.int32)
    part = np.ascontiguousarray(z["face_part_ids"], dtype=np.int32)
    if len(faces) != N_TRIANGLES or int(faces.max()) >= N_VERTICES:
        raise AssertionError("asset topology does not match the pinned constants")
    # Material id is derived from the part id.
    mat_of_part = np.array(
        [HUMAN_MATERIALS.index(GARMENT_REGION[p]) for p in HUMAN_PARTS], dtype=np.int32
    )
    return HumanTopology(
        faces=faces,
        face_part_ids=part,
        face_material_ids=mat_of_part[part],
        face_permutation=np.ascontiguousarray(z["face_permutation"], dtype=np.int64),
        meta=meta,
    )
