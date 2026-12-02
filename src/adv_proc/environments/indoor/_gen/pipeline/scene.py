"""Single-scene generation: ``u -> typed objects -> Hilbert placement -> records``.

Layout-agnostic: slot count, classes, ``u`` dimension and ``tau`` come from the
:class:`params.Task`. Slots are attempted once each in their decoded order, and the scene
is the placed prefix (``status`` "ok" or "partial"). Placement sees the axis-aligned extent
of each object in its tilted pose; tilt is applied at pose assembly, not in the mesh.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from .camera import Camera, make_camera
from .layout import LayoutConfig, place_sequential, rotated_footprint
from ..shapes.mesh import ObjectRecord, tilted_local_frame
from ..shapes.subspace import slot_spec
from .params import SceneParams, SlotParams, Task

__all__ = ["Scene", "generate_scene"]

#: Instance ids are ``scene_index * _ID_STRIDE + slot + 1``, unique across a batch with
#: 0 reserved for background. Must be >= the largest ``n_slots`` (8) of any layout.
_ID_STRIDE = 8


@dataclass
class Scene:
    status: str  # "ok" | "partial" (an empty prefix is "partial")
    params: SceneParams
    #: A pure function of ``u``; both the occlusion-ledger camera and the render camera.
    camera: Camera
    tau: float
    objects: list[ObjectRecord]
    diagnostics: dict = field(default_factory=dict)

    @property
    def n_placed(self) -> int:
        return sum(1 for o in self.objects if o.status == "ok")

    @property
    def placed_objects(self) -> list[ObjectRecord]:
        """The successfully placed prefix, in slot order."""
        return [o for o in self.objects if o.status == "ok"]


class _Built(NamedTuple):
    """One slot's finished geometry, before it has anywhere to stand."""

    slot: SlotParams
    branch_key: str
    mesh: object
    #: axis-aligned ``(w, d, h)`` extent of the object in its leaned pose
    dims: np.ndarray
    diag: dict
    #: offset that puts the leaning mesh back on the floor and on its placement cell
    anchor: np.ndarray


def generate_scene(
    u: np.ndarray,
    task: Task,
    *,
    tau: float | None = None,
    layout: LayoutConfig | None = None,
    scene_index: int = 0,
    with_mesh: bool = True,
    build,
) -> Scene:
    """Generate one scene from a unit vector, under ``task``'s layout.

    ``build`` maps ``ShapeSpec -> (branch_key, mesh, local_dims, diagnostics)``.
    ``tau`` defaults to the task's own ceiling.
    """
    tau = task.tau if tau is None else float(tau)
    p = task.decode(u)
    cam = make_camera(
        p.camera_target,
        p.camera_azimuth,
        pitch=p.camera_pitch,
        fov_y=p.camera_fov_y,
        extent=p.camera_extent,
    )
    built = _build_slot_geometry(p.slots, build)
    placed = place_sequential(
        p.room_width,
        p.room_depth,
        cam,
        [_placement_request(b, task) for b in built],
        tau=tau,
        config=layout,
    )
    records = _assemble_records(built, placed, scene_index, with_mesh)
    return Scene(
        status=placed.status,
        params=p,
        camera=cam,
        tau=tau,
        objects=records,
        diagnostics=_scene_diagnostics(placed, records),
    )


def _build_slot_geometry(slots, builder) -> list[_Built]:
    """Build every slot's geometry and the ``(w, d, h)`` extent used by placement."""
    out: list[_Built] = []
    for s in slots:
        spec = slot_spec(s.class_name, s.alpha, s.beta, s.human_block, style=s.style)
        branch_key, mesh, local_dims, diag = builder(spec)
        # The mesh is untilted; placement needs the extent of the leaning object and the
        # anchor that puts it back on the floor.
        if float(s.tilt) == 0.0 and getattr(mesh, "local_extent", None) is not None:
            # At zero tilt the builder's precomputed extent is exact.
            tdims, anchor = mesh.local_extent, np.zeros(3)
        else:
            tdims, anchor = tilted_local_frame(mesh.verts, s.tilt)
        out.append(
            _Built(s, branch_key, mesh, tdims, diag, anchor)
        )
    return out


def _placement_request(b: _Built, task: Task) -> dict:
    """One slot's ask of ``layout``: an extent, a yaw, a placement parameter and rule,
    and the framing requests."""
    return {
        "slot": b.slot.slot,
        "class_name": b.slot.class_name,
        "branch_key": b.branch_key,
        "local_dims": b.dims,
        "yaw": b.slot.yaw,
        "t": b.slot.hilbert_offset,
        "rule": task.placement_rule,
        # Which classes must be in frame is set by `Task.in_frame_classes`.
        "in_frame": b.slot.class_name in task.in_frame_classes,
        "min_in_frame": task.min_in_frame_fraction,
    }


def _assemble_records(built, placed, scene_index: int, with_mesh: bool) -> list[ObjectRecord]:
    """One :class:`ObjectRecord` per requested slot; slots after a failure are ``not_attempted``."""
    by_slot = {sp.slot: sp for sp in placed.slots}
    records: list[ObjectRecord] = []
    for b in built:
        s = b.slot
        sp = by_slot.get(s.slot)
        common = dict(
            class_name=s.class_name,
            branch_key=b.branch_key,
            slot=s.slot,
            instance_id=scene_index * _ID_STRIDE + s.slot + 1,  # 0 is background
            supported=True,
            source_params={
                "style": s.style,
                "alpha": s.alpha,
                "beta": s.beta,
                "appearance": s.appearance,
                "yaw": s.yaw,
                "tilt": s.tilt,
                "hilbert_offset": s.hilbert_offset,
            },
            mesh=b.mesh if with_mesh else None,
            yaw=s.yaw,
            tilt=s.tilt,
            tilt_anchor=b.anchor,
        )
        if sp is None:
            records.append(
                ObjectRecord(
                    **common,
                    status="not_attempted",
                    diagnostics={"local_dims": b.dims.tolist(), "backend": b.diag,
                                 "reason": "an earlier slot had no valid placement"},
                )
            )
            continue
        env = np.zeros(3)
        if sp.placed:
            wd = rotated_footprint(b.dims, s.yaw)
            env = np.array([wd[0], wd[1], b.dims[2]])
        records.append(
            ObjectRecord(
                **common,
                status="ok" if sp.placed else "no_valid_placement",
                position=sp.position if sp.position is not None else np.zeros(3),
                envelope=env,
                diagnostics={
                    "local_dims": b.dims.tolist(),
                    "tilt_rad": s.tilt,
                    "tilt_anchor": b.anchor.tolist(),
                    "cell": sp.cell,
                    "hilbert_d": sp.hilbert_d,
                    "valid_count": sp.valid_count,
                    "chosen_rank": sp.chosen_rank,
                    "occlusion_burden": sp.occlusion_burden,
                    "screen_rect": None if sp.screen_rect is None else sp.screen_rect.tolist(),
                    "rejects": dict(sp.rejects),
                    "backend": b.diag,
                },
            )
        )
    return records


def _scene_diagnostics(placed, records) -> dict:
    """Return placement diagnostics for the scene and its slot records."""
    return {
        **placed.diagnostics,
        "failed_slot": placed.failed_slot,
        "n_placed": int(sum(1 for r in records if r.status == "ok")),
        "n_not_attempted": int(sum(1 for r in records if r.status == "not_attempted")),
    }
