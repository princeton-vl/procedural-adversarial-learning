"""2-D and 3-D keypoints with per-keypoint visibility labels.

A keypoint is occluded when the surface at its pixel is strictly nearer (no tolerance)
and is not one of the joint's own limbs (:data:`KEYPOINT_OWN_PARTS`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..render.render import project_to_pixels
from ..shapes.ids import INSTANCE_SLOT_OFFSET, global_part_id
from ..shapes.mesh import world_vertices

__all__ = [
    "KEYPOINT_OWN_PARTS",
    "COCO17",
    "COCO17_SKELETON",
    "PersonLabels",
    "person_labels",
    "scene_person_labels",
]

#: Limbs incident to each keypoint (names from :data:`_gen.human.taxonomy.HUMAN_PARTS`);
#: a front-most surface on any of them leaves the keypoint visible.
KEYPOINT_OWN_PARTS: dict[str, tuple[str, ...]] = {
    "nose": ("head",),
    "left_eye": ("head",),
    "right_eye": ("head",),
    "left_ear": ("head",),
    "right_ear": ("head",),
    "left_shoulder": ("torso", "upperarm.L", "neck"),
    "right_shoulder": ("torso", "upperarm.R", "neck"),
    "left_elbow": ("upperarm.L", "forearm.L"),
    "right_elbow": ("upperarm.R", "forearm.R"),
    "left_wrist": ("forearm.L", "hand.L"),
    "right_wrist": ("forearm.R", "hand.R"),
    "left_hip": ("pelvis", "thigh.L"),
    "right_hip": ("pelvis", "thigh.R"),
    "left_knee": ("thigh.L", "shank.L"),
    "right_knee": ("thigh.R", "shank.R"),
    "left_ankle": ("shank.L", "foot.L"),
    "right_ankle": ("shank.R", "foot.R"),
    "left_heel": ("foot.L", "shank.L"),
    "right_heel": ("foot.R", "shank.R"),
    "left_big_toe": ("foot.L",),
    "right_big_toe": ("foot.R",),
    "left_small_toe": ("foot.L",),
    "right_small_toe": ("foot.R",),
}

#: The 17 COCO points, a subset of anny's 23 (which add six COCO-WholeBody foot points).
COCO17: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)


#: COCO-17 skeleton edges, by label name.
COCO17_SKELETON: tuple[tuple[str, str], ...] = (
    ("left_ankle", "left_knee"), ("left_knee", "left_hip"),
    ("right_ankle", "right_knee"), ("right_knee", "right_hip"),
    ("left_hip", "right_hip"), ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"), ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow"),
    ("left_elbow", "left_wrist"), ("right_elbow", "right_wrist"),
    ("left_eye", "right_eye"), ("nose", "left_eye"), ("nose", "right_eye"),
    ("left_eye", "left_ear"), ("right_eye", "right_ear"),
    ("left_ear", "left_shoulder"), ("right_ear", "right_shoulder"),
)


@dataclass
class PersonLabels:
    """Every pose label for one placed body in one rendered image."""

    scene_index: int
    slot: int
    instance_id: int
    global_instance_id: int
    stance: str
    keypoint_labels: list[str]
    #: (K, 3) world frame, metres
    keypoints_world: np.ndarray
    #: (K, 3) camera frame (``+X`` right, ``+Y`` up, camera looks down ``-Z``)
    keypoints_cam: np.ndarray
    #: (K, 2) pixels, origin at the top-left of the image, matching the rendered buffers
    keypoints_2d: np.ndarray
    #: (K,) outside the frame / hidden by this body / hidden by something else;
    #: mutually exclusive in that priority order.
    out_of_frame: np.ndarray
    self_occluded: np.ndarray
    scene_occluded: np.ndarray
    visible: np.ndarray
    #: (K,) COCO convention: 0 = not labelled, 1 = labelled but not visible, 2 = visible
    coco_v: np.ndarray
    #: (K,) metres behind the front-most surface at the keypoint's pixel; NaN where
    #: nothing is rendered. Diagnostic only.
    depth_excess: np.ndarray
    #: (K,) whether that front-most surface belongs to this person
    front_is_self: np.ndarray
    #: (K,) global part id of the front-most surface at the keypoint's pixel; -1 out of frame
    front_part: np.ndarray
    #: (4,) amodal 2-D box from the projected keypoints, ``[x0, y0, x1, y1]`` pixels
    bbox_amodal_kp: np.ndarray
    #: (4,) modal box from this instance's rendered pixels, or all-NaN when it has none
    bbox_modal: np.ndarray
    #: rendered pixel count of this instance
    modal_pixels: int
    notes: dict = field(default_factory=dict)

def _own_part_ids(keypoint_labels) -> list[np.ndarray]:
    """Per-keypoint array of global part ids that count as that keypoint's own surface."""
    out = []
    for name in keypoint_labels:
        try:
            parts = KEYPOINT_OWN_PARTS[name]
        except KeyError:
            raise KeyError(
                f"keypoint {name!r} has no entry in KEYPOINT_OWN_PARTS; add the limbs "
                f"incident to it (known: {sorted(KEYPOINT_OWN_PARTS)})"
            ) from None
        out.append(np.array([global_part_id("human", q) for q in parts], dtype=np.int64))
    return out


def person_labels(record, scene, render, keypoint_labels, scene_index: int) -> PersonLabels:
    """Labels for one placed human, given its record and its scene's rendered buffers."""
    kp_local = np.asarray(record.diagnostics["backend"]["keypoints_local"], dtype=np.float32)
    kp_world = world_vertices(
        kp_local, record.yaw, record.position, record.tilt, record.tilt_anchor
    ).astype(np.float64)

    cam = scene.camera
    pc = kp_world @ np.asarray(cam.view)[:3, :3].T + np.asarray(cam.view)[:3, 3]
    h, w = render.instance.shape
    px, z = project_to_pixels(cam, kp_world, h, w)
    # Top-left-corner origin: pixel i covers [i, i+1), so the containing pixel is floor(px).
    xi = np.floor(px[:, 0]).astype(np.int64)
    yi = np.floor(px[:, 1]).astype(np.int64)
    inside = (z > 0) & (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    xc, yc = np.clip(xi, 0, w - 1), np.clip(yi, 0, h - 1)

    front_inst = render.instance[yc, xc]
    front_part = render.part[yc, xc]
    front_z = render.depth[yc, xc]
    mine = INSTANCE_SLOT_OFFSET + record.slot

    out_of_frame = ~inside
    # Occluded iff a surface is rendered at the pixel (depth 0 is background) and is
    # strictly nearer than the keypoint.
    nearer = inside & (front_z > 0) & (front_z < z)
    # A joint whose own incident limb is in front is visible however deep it sits.
    own_limb = np.zeros(len(px), dtype=bool)
    for k, ids in enumerate(_own_part_ids(keypoint_labels)):
        own_limb[k] = bool(np.isin(front_part[k], ids))
    self_occluded = nearer & (front_inst == mine) & ~own_limb
    scene_occluded = nearer & (front_inst != mine)
    visible = inside & ~self_occluded & ~scene_occluded
    coco_v = np.where(visible, 2, 1).astype(np.int64)
    coco_v[out_of_frame] = 0

    modal = render.instance == mine
    n_modal = int(modal.sum())
    if n_modal:
        ys, xs = np.nonzero(modal)
        bbox_modal = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float64)
    else:
        bbox_modal = np.full(4, np.nan)

    vis_kp = px[inside]
    bbox_kp = (
        np.array([vis_kp[:, 0].min(), vis_kp[:, 1].min(), vis_kp[:, 0].max(), vis_kp[:, 1].max()])
        if len(vis_kp)
        else np.full(4, np.nan)
    )

    return PersonLabels(
        scene_index=scene_index,
        slot=record.slot,
        instance_id=mine,
        global_instance_id=record.instance_id,
        stance=record.diagnostics["backend"].get("stance", "?"),
        keypoint_labels=list(keypoint_labels),
        keypoints_world=kp_world,
        keypoints_cam=pc,
        keypoints_2d=px,
        out_of_frame=out_of_frame,
        self_occluded=self_occluded,
        scene_occluded=scene_occluded,
        visible=visible,
        coco_v=coco_v,
        depth_excess=np.where(inside & (front_z > 0), z - front_z, np.nan),
        front_is_self=inside & (front_inst == mine),
        front_part=np.where(inside, front_part, -1),
        bbox_amodal_kp=bbox_kp,
        bbox_modal=bbox_modal,
        modal_pixels=n_modal,
        notes={
            "render_hw": [int(h), int(w)],
            "visibility_rule": "part-buffer ownership; no depth tolerance",
            "pixel_convention": "floor(px), top-left-corner origin",
            "keypoints_on_background": int((inside & (front_z <= 0)).sum()),
            "keypoints_front_is_own_limb": int(own_limb[inside].sum()),
            "amodal_mask": "not computed",
        },
    )


def scene_person_labels(scene, render, keypoint_labels, scene_index: int) -> list[PersonLabels]:
    """Labels for every placed human in one scene. Unplaced slots produce nothing."""
    return [
        person_labels(o, scene, render, keypoint_labels, scene_index)
        for o in scene.objects
        if o.class_name == "human" and o.status == "ok" and o.mesh is not None
    ]
