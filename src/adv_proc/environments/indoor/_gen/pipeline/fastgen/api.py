"""Group explicit shape specs before scene placement."""

from __future__ import annotations

import numpy as np

from ...shapes.subspace import slot_spec
from ..layout import LayoutConfig
from ..params import Task
from ..scene import Scene, generate_scene
from .groups import _build_group_specs


def build_specs_fast(specs):
    """Build many :class:`ShapeSpec` objects at once, grouped by topology.

    Specs already carry topology-qualified group keys.
    """
    specs = list(specs)
    out: list = [None] * len(specs)
    groups: dict[tuple[str, str], list[int]] = {}
    for i, sp in enumerate(specs):
        groups.setdefault(sp.group_key, []).append(i)

    for (cls, key), idxs in groups.items():
        if cls == "human":
            # One anny call for every body in this group.
            from ....human.bodies import _table_from_specs

            t = _table_from_specs(
                [specs[i].human for i in idxs], device="cuda"
            )
            built = [t.entries[specs[i].human.key] for i in idxs]
        else:
            built = _build_group_specs(cls, key, [specs[i] for i in idxs])
        for i, b in zip(idxs, built, strict=True):
            out[i] = b
    return out


def _spec_key(spec):
    if spec.human is not None:
        return (spec.class_name, spec.branch_key, spec.human.key, None)
    if spec.chair_params is not None:
        params = tuple(spec.chair_params.as_dict().values())
    elif spec.params is not None:
        params = tuple(spec.params.values())
    else:
        params = tuple(float(v) for v in spec.dims)
    return (spec.class_name, spec.branch_key, params, spec.material)


def generate_scenes_fast(
    u_batch: np.ndarray,
    task: Task,
    *,
    tau: float | None = None,
    layout: LayoutConfig | None = None,
    scene_index_offset: int = 0,
    with_mesh: bool = True,
    human_table=None,
) -> list[Scene]:
    """Generate ``B`` scenes with slot geometry built in topology groups."""
    u_batch = np.asarray(u_batch, dtype=np.float64)
    if u_batch.ndim != 2 or u_batch.shape[1] != task.param_dim:
        raise ValueError(f"expected (B, {task.param_dim}), got {u_batch.shape}")
    params = task.decode_batch(u_batch)
    if task.has_human and human_table is None:
        # Direct calls build one body table for the chunk.
        from ....human.bodies import build_human_table

        human_table = build_human_table(params)

    specs = [
        slot_spec(s.class_name, s.alpha, s.beta, s.human_block, style=s.style)
        for p in params
        for s in p.slots
    ]
    # Human geometry comes from the supplied batched table.
    furniture = [sp for sp in specs if sp.class_name != "human"]
    built_flat = build_specs_fast(furniture)
    table = {_spec_key(sp): b for sp, b in zip(furniture, built_flat, strict=True)}

    def _lookup(spec):
        if spec.class_name == "human":
            return human_table.lookup(spec)
        try:
            return table[_spec_key(spec)]
        except KeyError:  # pragma: no cover - only if a caller mutates params
            return build_specs_fast([spec])[0]

    return [
        generate_scene(
            u_batch[k],
            task,
            tau=tau,
            layout=layout,
            scene_index=scene_index_offset + k,
            with_mesh=with_mesh,
            build=_lookup,
        )
        for k in range(u_batch.shape[0])
    ]
