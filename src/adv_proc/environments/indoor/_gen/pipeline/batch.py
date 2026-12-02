"""Batched scene generation with optional CPU process parallelism and mesh grouping.

Scene ``k`` is a pure function of row ``k`` of ``u_batch``, ``tau`` and the layout config,
so results do not depend on the worker count.  ``workers > 1`` uses a cached spawn pool
over contiguous chunks.  Placed meshes are grouped by the topology-qualified key
``(class_name, branch_key)``, so each group shares one face buffer; groups are sorted.
"""

from __future__ import annotations

import atexit
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch

from .layout import LayoutConfig
from .params import Task
from .scene import Scene

__all__ = [
    "MeshGroup",
    "BatchResult",
    "generate_batch",
    "GroupKey",
    "shutdown_pool",
    "DEFAULT_WORKERS",
]

#: Default number of scene-level CPU worker processes; callers may override it.
DEFAULT_WORKERS = 6

#: Reusable spawn pool per worker count, created lazily for the process lifetime.
_POOLS: dict[int, ProcessPoolExecutor] = {}


def shutdown_pool(workers: int | None = None) -> None:
    """Shut down the cached worker pool(s).  Safe to call when none exist."""
    keys = list(_POOLS) if workers is None else [int(workers)]
    for k in keys:
        ex = _POOLS.pop(k, None)
        if ex is not None:
            ex.shutdown(wait=True)


def _pool(workers: int) -> ProcessPoolExecutor:
    ex = _POOLS.get(workers)
    if ex is None:
        ex = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
        )
        _POOLS[workers] = ex
    return ex


atexit.register(shutdown_pool)

GroupKey = tuple[str, str]  # (class_name, branch_key)


@dataclass
class MeshGroup:
    """All instances of one ``(class_name, branch_key)`` across the batch."""

    class_name: str
    branch_key: str
    #: (N, V, 3) float32 -- local vertices, one row per instance
    verts: torch.Tensor
    #: (F, 3) int32 -- shared by every instance in the group
    faces: torch.Tensor
    #: (F,) int32 -- shared part ids, indexing `part_names`
    face_part_ids: torch.Tensor
    #: (F,) int32 -- shared material ids, indexing `material_names`
    face_material_ids: torch.Tensor
    part_names: tuple[str, ...]
    material_names: tuple[str, ...]
    #: (N,) int64 index of the scene each instance belongs to
    scene_idx: torch.Tensor
    #: (N,) int64 slot within that scene
    slot_idx: torch.Tensor
    #: (N,) int64 globally unique instance id (matches ObjectRecord.instance_id)
    instance_id: torch.Tensor
    #: (N, 4, 4) float32 local -> world transforms
    xform: torch.Tensor
    #: (F,) int32 shared colour ids indexing `color_names`, or ``None`` to colour by part
    face_color_ids: torch.Tensor | None = None
    color_names: tuple[str, ...] | None = None
    #: see :attr:`_gen.shapes.mesh.ObjectMesh.n_flat_verts`
    n_flat_verts: int = 0

    def to(self, device) -> "MeshGroup":
        d = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in self.__dict__.items()
        }
        return MeshGroup(**d)


@dataclass
class BatchResult:
    tau: float
    status: list[str]
    scenes: list[Scene]
    groups: dict[GroupKey, MeshGroup] = field(default_factory=dict)
    workers: int = 1
    #: the batch's human body table (``None`` when the task has no human)
    human_table: object | None = None

    def to(self, device) -> "BatchResult":
        """Move every group tensor to ``device``."""
        return BatchResult(
            tau=self.tau,
            status=list(self.status),
            scenes=self.scenes,
            groups={k: g.to(device) for k, g in self.groups.items()},
            workers=self.workers,
            human_table=self.human_table,
        )


def _init_worker() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)


def _run_chunk(arg):
    """Worker entry point: a contiguous chunk of scenes, returned in order."""
    u_chunk, task, start, tau, order, wall_margin, clearance, human_table = arg
    _init_worker()
    cfg = LayoutConfig(order=order, wall_margin=wall_margin, footprint_clearance=clearance)
    from .fastgen import generate_scenes_fast

    return generate_scenes_fast(
        u_chunk, task, tau=tau, layout=cfg, scene_index_offset=start,
        human_table=human_table,
    )


def generate_batch(
    u_batch: np.ndarray,
    task: Task,
    *,
    tau: float | None = None,
    workers: int = 1,
    device: str | torch.device = "cpu",
    layout: LayoutConfig | None = None,
    chunk: int | None = None,
    human_device: str = "cuda",
) -> BatchResult:
    """Generate ``B`` scenes from ``(B, task.param_dim)`` unit vectors, in input order.

    ``workers`` is the number of CPU processes; ``workers=1`` runs in-process.
    """
    u_batch = np.asarray(u_batch, dtype=np.float64)
    if u_batch.ndim != 2 or u_batch.shape[1] != task.param_dim:
        raise ValueError(f"u_batch must be (B, {task.param_dim}), got {u_batch.shape}")
    b = len(u_batch)
    cfg = layout or LayoutConfig()
    workers = max(1, int(workers))
    tau = task.tau if tau is None else float(tau)

    # Build all human bodies in one batched call before placement, so the occlusion
    # ledger sees each posed envelope.
    human_table = None
    params = None
    if task.has_human:
        from ..human.bodies import build_human_table

        params = task.decode_batch(u_batch)
        human_table = build_human_table(
            params, device=human_device
        )

    if workers == 1 or b < 2:
        scenes = _run_chunk(
            (
                u_batch, task, 0, tau, cfg.order, cfg.wall_margin,
                cfg.footprint_clearance, human_table,
            )
        )
    else:
        n = min(workers, b)
        size = chunk if chunk else -(-b // n)
        bounds = list(range(0, b, size))
        args = [
            (
                u_batch[s : s + size],
                task,
                s,
                tau,
                cfg.order,
                cfg.wall_margin,
                cfg.footprint_clearance,
                None if human_table is None else human_table.subset(params[s : s + size]),
            )
            for s in bounds
        ]
        ex = _pool(n)
        scenes = [s for part in ex.map(_run_chunk, args) for s in part]

    groups = _group(scenes)
    result = BatchResult(
        tau=tau,
        status=[s.status for s in scenes],
        scenes=scenes,
        groups=groups,
        workers=workers,
        human_table=human_table,
    )
    dev = torch.device(device)
    return result if dev.type == "cpu" else result.to(dev)


def _group(scenes: list[Scene]) -> dict[GroupKey, MeshGroup]:
    """Bucket every placed (``status == "ok"``) object by ``(class_name, branch_key)``."""
    buckets: dict[GroupKey, list] = {}
    for si, sc in enumerate(scenes):
        for o in sc.objects:
            if o.status != "ok" or o.mesh is None:
                continue
            buckets.setdefault((o.class_name, o.branch_key), []).append((si, o))

    out: dict[GroupKey, MeshGroup] = {}
    for key in sorted(buckets):  # deterministic buffer layout
        items = buckets[key]
        ref = items[0][1].mesh
        verts = np.empty((len(items), len(ref.verts), 3), dtype=np.float32)
        xform = np.empty((len(items), 4, 4), dtype=np.float32)
        for i, (_si, o) in enumerate(items):
            if o.mesh.verts.shape != ref.verts.shape or o.mesh.faces.shape != ref.faces.shape:
                raise AssertionError(
                    f"group {key} mixes topologies "
                    f"({o.mesh.verts.shape} vs {ref.verts.shape}); branch_key must be "
                    "topology-qualified -- padding across branches is never done"
                )
            verts[i] = o.mesh.verts
            xform[i] = o.transform
        out[key] = MeshGroup(
            class_name=key[0],
            branch_key=key[1],
            verts=torch.from_numpy(verts),
            faces=torch.from_numpy(np.ascontiguousarray(ref.faces)),
            face_part_ids=torch.from_numpy(np.ascontiguousarray(ref.face_part_ids)),
            face_material_ids=torch.from_numpy(np.ascontiguousarray(ref.face_material_ids)),
            part_names=ref.part_names,
            material_names=ref.material_names,
            scene_idx=torch.tensor([si for si, _ in items], dtype=torch.int64),
            slot_idx=torch.tensor([o.slot for _, o in items], dtype=torch.int64),
            instance_id=torch.tensor([o.instance_id for _, o in items], dtype=torch.int64),
            xform=torch.from_numpy(xform),
            face_color_ids=(
                None
                if ref.face_color_ids is None
                else torch.from_numpy(np.ascontiguousarray(ref.face_color_ids))
            ),
            color_names=ref.color_names,
            n_flat_verts=int(ref.n_flat_verts),
        )
    return out
