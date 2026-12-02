"""Grouped nvdiffrast rendering for indoor scene batches.

Each image's triangles are ordered by slot even though geometry is stored in topology
groups. Range-mode triangle IDs are global across a raster call, so chunks stay below
``2**24`` and labels are gathered from integer tables rather than interpolated.

World transforms use NumPy's float32 ``local @ R.T + t``; a fused ``baddbmm`` can
differ by one ULP and move a silhouette label pixel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..shapes.ids import (
    BACKGROUND_COLOR,
    GROUND_ID,
    INSTANCE_SLOT_OFFSET,
    WALL_INSTANCE_OFFSET,
    global_part_id,
)
from ..shapes.materials import (
    floor_appearance,
    object_appearance,
    vertex_noise,
    vertex_noise_group,
    wall_appearance,
)
from .render import (
    AMBIENT,
    LIGHT_DIR,
    MAX_EXACT_TRIANGLE_ID,
    RenderConfig,
    RenderResult,
    _context,
    projection_matrix,
)
from ..shapes.shell import floor_triangle_count, shell_elements, wall_triangle_count

__all__ = [
    "render_batch_grouped",
    "BatchedSoup",
    "assemble_batch",
    "max_shell_triangles",
    "MAX_TRIS_PER_CALL",
    "MAX_IMAGES_PER_CALL",
]

#: Triangles per rasterise call, half the float32-exact triangle-id limit of 2**24.
MAX_TRIS_PER_CALL = 1 << 23

#: Images per rasterise call; bounds rasteriser output memory only.
MAX_IMAGES_PER_CALL = 64


# --------------------------------------------------------------------------- groups
@dataclass
class _GroupNP:
    """One :class:`~_gen.pipeline.batch.MeshGroup` as host numpy arrays."""

    verts: np.ndarray  # (N, V, 3) float32 local coordinates
    faces: np.ndarray  # (F, 3) int32
    part_ids: np.ndarray  # (F,) int64 global part ids
    #: (F,) int64 indices into an Appearance's colours; equal to the local part ids
    #: except for a dressed human, whose sleeves are coloured as cloth.
    local_part_ids: np.ndarray
    #: `local_part_ids` as ``[(start, stop, local_id), ...]`` runs (faces are sorted
    #: by part, so there are few runs).
    part_runs: tuple
    #: see :attr:`_gen.shapes.mesh.ObjectMesh.n_flat_verts`
    n_flat_verts: int
    rot: np.ndarray  # (N, 3, 3) float32
    trans: np.ndarray  # (N, 3) float32
    n_verts: int
    n_faces: int


def _runs(part_ids: np.ndarray) -> tuple:
    """``[(start, stop, value), ...]`` run-length decomposition of a 1-D int array."""
    a = np.asarray(part_ids)
    if a.size == 0:
        return ()
    cut = np.flatnonzero(np.diff(a)) + 1
    starts = np.concatenate([[0], cut])
    stops = np.concatenate([cut, [a.size]])
    return tuple((int(s), int(e), int(a[s])) for s, e in zip(starts, stops))


def _prepare_groups(batch) -> dict:
    out = {}
    for key, g in batch.groups.items():
        cls = g.class_name
        # one lookup per *local* part name, then a vectorised gather over faces
        local_to_global = np.array(
            [global_part_id(cls, p) for p in g.part_names], dtype=np.int64
        )
        fpi = g.face_part_ids.detach().cpu().numpy()
        fci = fpi if g.face_color_ids is None else g.face_color_ids.detach().cpu().numpy()
        xf = g.xform.detach().cpu().numpy()
        out[key] = _GroupNP(
            verts=g.verts.detach().cpu().numpy(),
            faces=np.ascontiguousarray(g.faces.detach().cpu().numpy(), dtype=np.int32),
            part_ids=local_to_global[fpi],
            local_part_ids=fci.astype(np.int64),
            part_runs=_runs(fci),
            n_flat_verts=int(g.n_flat_verts),
            rot=np.ascontiguousarray(xf[:, :3, :3], dtype=np.float32),
            trans=np.ascontiguousarray(xf[:, :3, 3], dtype=np.float32),
            n_verts=int(g.verts.shape[1]),
            n_faces=int(g.faces.shape[0]),
        )
    return out


def _entries_by_scene(batch) -> dict[int, list[tuple[int, tuple, int]]]:
    """``scene_index -> [(slot, group_key, index_within_group), ...]`` sorted by slot.

    Only placed objects appear, so a partial scene contributes its placed prefix.
    """
    by_scene: dict[int, list[tuple[int, tuple, int]]] = {}
    for key, g in batch.groups.items():
        si = g.scene_idx.detach().cpu().numpy()
        sl = g.slot_idx.detach().cpu().numpy()
        for i in range(len(si)):
            by_scene.setdefault(int(si[i]), []).append((int(sl[i]), key, i))
    for v in by_scene.values():
        v.sort(key=lambda t: t[0])  # slot order, not group order
    return by_scene


def _instance_meta(scene, shell) -> dict:
    """Build image-local instance metadata."""
    meta: dict[int, dict] = {}
    for el in shell:
        if el.part_id == GROUND_ID:
            meta[el.instance_id] = {
                "slot": None, "class": "ground", "branch_key": "room_floor"
            }
        else:
            meta[el.instance_id] = {
                "slot": None, "class": "room", "branch_key": el.name
            }
    for o in scene.objects:
        if o.status != "ok" or o.mesh is None:
            continue
        meta[INSTANCE_SLOT_OFFSET + o.slot] = {
            "slot": o.slot,
            "class": o.class_name,
            "branch_key": o.branch_key,
            "global_instance_id": o.instance_id,
        }
    return meta


# -------------------------------------------------------------------------- assembly
@dataclass
class BatchedSoup:
    """One rasterise call's worth of geometry: many scenes, one flat triangle soup."""

    verts: np.ndarray  # (V_total, 3) float32 world coordinates
    faces: np.ndarray  # (F_total, 3) int32, indices into `verts`
    tri_instance: np.ndarray  # (F_total,) int64
    tri_part: np.ndarray  # (F_total,) int64
    #: (F_total,) int32 index into `material_colors`
    tri_material: np.ndarray
    #: (M, 3) float32 unshaded colours, one row per (object or shell element, part)
    material_colors: np.ndarray
    #: (V_total,) float32 object-space colour-noise value per vertex
    vert_noise: np.ndarray
    #: (S, 2) int32 -- [first_triangle, triangle_count] per image, for range mode
    ranges: np.ndarray
    #: (S, 2) int64 -- [first_vertex, vertex_count] per image
    vert_ranges: np.ndarray
    #: input scene index of each image, in row order
    scene_indices: list[int]
    #: the renderer-only shell elements emitted for each image, in row order
    shells: list[list]


def _scene_shell(scene, cfg: RenderConfig) -> list:
    """Build the renderer-only shell for one scene."""
    return shell_elements(
        scene.params.room_width,
        scene.params.room_depth,
        scene.camera.position,
        floor=bool(cfg.ground),
        walls=bool(cfg.walls),
    )


def max_shell_triangles(cfg: RenderConfig) -> int:
    """Upper bound on shell triangles in one image (all four walls), for chunk packing."""
    n = floor_triangle_count() if cfg.ground else 0
    if cfg.walls:
        n += 4 * wall_triangle_count()
    return n


def assemble_batch(batch, rows, groups_np, entries, cfg: RenderConfig) -> BatchedSoup:
    """Flatten the scenes ``rows`` (input indices) into one range-mode triangle soup.

    Per image the room shell comes first, then placed objects in ascending slot order,
    so each image is independent of its batch.
    """
    scenes = batch.scenes

    # ---- layout pass: sizes and offsets, in per-scene slot order -------------------
    v_off = 0
    f_off = 0
    vert_ranges = np.zeros((len(rows), 2), dtype=np.int64)
    ranges = np.zeros((len(rows), 2), dtype=np.int32)
    # per group: which instances land in this chunk, and where
    placements: dict[tuple, list[tuple[int, int, int, int, object]]] = {}
    shells: list[list] = []
    shell_slots: list[list[tuple[int, int]]] = []  # per row: (vert_start, face_start)

    for r, si in enumerate(rows):
        v0, f0 = v_off, f_off
        shell = _scene_shell(scenes[si], cfg)
        shells.append(shell)
        slots = []
        for el in shell:
            slots.append((v_off, f_off))
            v_off += len(el.verts)
            f_off += len(el.faces)
        shell_slots.append(slots)
        items = entries.get(si, ())
        by_slot = {o.slot: o for o in scenes[si].objects}
        for slot, key, idx in items:
            g = groups_np[key]
            placements.setdefault(key, []).append((idx, v_off, f_off, slot, by_slot[slot]))
            v_off += g.n_verts
            f_off += g.n_faces
        vert_ranges[r] = (v0, v_off - v0)
        ranges[r] = (f0, f_off - f0)
        if f_off - f0 == 0:
            # Zero triangles (only possible with the shell disabled) cannot be
            # rasterised in range mode.
            raise ValueError(
                f"scene {si} contributes no triangles (status={scenes[si].status!r}, "
                f"{len(items)} placed objects) because the room shell is disabled; "
                "enable ground/walls or pass scenes with at least one placed object"
            )

    v_total, f_total = v_off, f_off
    if f_total > MAX_EXACT_TRIANGLE_ID:
        raise ValueError(
            f"{f_total} triangles in one range-mode call exceeds the "
            f"{MAX_EXACT_TRIANGLE_ID} float32-exact triangle-id limit; label gathers "
            "would no longer be exact (reduce MAX_TRIS_PER_CALL)"
        )

    verts = np.empty((v_total, 3), dtype=np.float32)
    faces = np.empty((f_total, 3), dtype=np.int32)
    tri_instance = np.empty(f_total, dtype=np.int64)
    tri_part = np.empty(f_total, dtype=np.int64)
    tri_material = np.empty(f_total, dtype=np.int32)
    vert_noise = np.empty(v_total, dtype=np.float32)
    mat_rows: list[np.ndarray] = []

    # ---- renderer-only room shell (floor + far-side walls) ------------------------
    for r, si in enumerate(rows):
        params = scenes[si].params
        for el, (vst, fst) in zip(shells[r], shell_slots[r]):
            nv, nf = len(el.verts), len(el.faces)
            if el.part_id == GROUND_ID:
                app = floor_appearance(params)
            else:
                app = wall_appearance(params, el.instance_id - WALL_INSTANCE_OFFSET)
            verts[vst : vst + nv] = el.verts
            np.add(el.faces, np.int32(vst), out=faces[fst : fst + nf], casting="unsafe")
            tri_instance[fst : fst + nf] = el.instance_id
            tri_part[fst : fst + nf] = el.part_id
            tri_material[fst : fst + nf] = len(mat_rows)
            mat_rows.append(app.colors[0])
            vert_noise[vst : vst + nv] = vertex_noise(el.verts_local, app.noise)

    # ---- objects: one vectorised block per group ---------------------------------
    for key, items in placements.items():
        g = groups_np[key]
        idx = np.fromiter((it[0] for it in items), dtype=np.int64, count=len(items))

        # local -> world; numpy matmul + add matches mesh.world_vertices exactly.
        wv = np.matmul(g.verts[idx], g.rot[idx].transpose(0, 2, 1)) + g.trans[idx][:, None, :]

        # Appearance depends only on the object record, not on the batch.
        apps = [object_appearance(it[4]) for it in items]
        noise_all = vertex_noise_group(g.verts[idx], np.stack([a.noise for a in apps]))

        nv, nf = g.n_verts, g.n_faces
        for k, (i, vst, fst, slot, rec) in enumerate(items):
            verts[vst : vst + nv] = wv[k]
            np.add(g.faces, np.int32(vst), out=faces[fst : fst + nf], casting="unsafe")
            tri_instance[fst : fst + nf] = INSTANCE_SLOT_OFFSET + slot
            tri_part[fst : fst + nf] = g.part_ids
            m0 = len(mat_rows)
            mat_rows.extend(apps[k].colors)
            for r0, r1, lp in g.part_runs:
                tri_material[fst + r0 : fst + r1] = m0 + lp
            vert_noise[vst : vst + nv] = noise_all[k]
            if g.n_flat_verts:
                # The flat prefix (the human body) carries no colour noise, so its
                # shade does not depend on u.
                vert_noise[vst : vst + g.n_flat_verts] = 0.0

    return BatchedSoup(
        verts=verts,
        faces=faces,
        tri_instance=tri_instance,
        tri_part=tri_part,
        tri_material=tri_material,
        material_colors=(
            np.ascontiguousarray(np.stack(mat_rows), dtype=np.float32)
            if mat_rows
            else np.zeros((0, 3), dtype=np.float32)
        ),
        vert_noise=vert_noise,
        ranges=ranges,
        vert_ranges=vert_ranges,
        scene_indices=list(rows),
        shells=shells,
    )


# --------------------------------------------------------------------------- shading
def _light() -> np.ndarray:
    light = np.asarray(LIGHT_DIR, dtype=np.float64)
    return light / np.linalg.norm(light)


def _shade_torch(verts: torch.Tensor, faces: torch.Tensor, base: torch.Tensor):
    """Flat-shade ``(F, 3)`` per-face colours ``base``: ``AMBIENT + (1 - AMBIENT) * |n . l|``.

    The absolute value lights back faces, which nvdiffrast does not cull.
    """
    f = faces.to(torch.int64)
    p0, p1, p2 = verts[f[:, 0]], verts[f[:, 1]], verts[f[:, 2]]
    n = torch.linalg.cross(p1 - p0, p2 - p0)
    ln = torch.sqrt((n * n).sum(1, keepdim=True))
    n = n / torch.where(ln < 1e-20, torch.ones_like(ln), ln)
    light = torch.as_tensor(_light(), dtype=torch.float64, device=verts.device)
    shade = AMBIENT + (1.0 - AMBIENT) * torch.abs((n.to(torch.float64) * light).sum(1))
    return (base.to(torch.float64) * shade[:, None]).to(torch.float32)


# -------------------------------------------------------------------------- chunking
def _chunk_rows(rows, tri_counts, max_tris: int, max_images: int) -> list[list[int]]:
    """Greedily pack consecutive scenes into chunks of <= ``max_images`` and <= ``max_tris``.

    A single scene larger than ``max_tris`` gets its own chunk.
    """
    chunks: list[list[int]] = []
    cur: list[int] = []
    cur_tris = 0
    for r, n in zip(rows, tri_counts):
        if cur and (len(cur) >= max_images or cur_tris + n > max_tris):
            chunks.append(cur)
            cur, cur_tris = [], 0
        cur.append(r)
        cur_tris += n
    if cur:
        chunks.append(cur)
    return chunks


# ------------------------------------------------------------------------ rasterise
def _rasterise_chunk(batch, soup: BatchedSoup, cfg: RenderConfig) -> list[RenderResult]:
    import nvdiffrast.torch as dr

    h, w = cfg.hw
    device = torch.device(cfg.device)
    ctx = _context(cfg.device)

    verts = torch.from_numpy(soup.verts).to(device)
    tri = torch.from_numpy(soup.faces).to(device).contiguous()
    inst_tab = torch.from_numpy(soup.tri_instance).to(device)
    part_tab = torch.from_numpy(soup.tri_part).to(device)
    mat_tab = torch.from_numpy(soup.material_colors).to(device)
    mat_idx = torch.from_numpy(soup.tri_material).to(device).to(torch.int64)
    noise_v = torch.from_numpy(soup.vert_noise).to(device)
    col_tab = _shade_torch(verts, tri, mat_tab[mat_idx])

    ones = torch.ones(len(verts), 1, device=device)
    homo = torch.cat([verts, ones], dim=1)

    # Clip space is built per image, one contiguous vertex block at a time.
    clip = torch.empty((len(verts), 4), dtype=torch.float32, device=device)
    attr = torch.empty((len(verts), 2), dtype=torch.float32, device=device)
    attr[:, 1] = noise_v
    for r, si in enumerate(soup.scene_indices):
        v0, vn = (int(x) for x in soup.vert_ranges[r])
        cam = batch.scenes[si].camera
        mv = projection_matrix(cam, w, h, cfg.near, cfg.far) @ cam.view
        mv_t = torch.as_tensor(mv, dtype=torch.float32, device=device)
        view_t = torch.as_tensor(cam.view, dtype=torch.float32, device=device)
        block = homo[v0 : v0 + vn]
        clip[v0 : v0 + vn] = block @ mv_t.T
        attr[v0 : v0 + vn, 0:1] = -(block @ view_t.T)[:, 2:3]

    ranges = torch.from_numpy(np.ascontiguousarray(soup.ranges, dtype=np.int32))  # CPU
    rast, _ = dr.rasterize(ctx, clip.contiguous(), tri, resolution=[h, w], ranges=ranges)

    tri_id = rast[..., 3].to(torch.int64)  # global ids, 0 = background
    hit = tri_id > 0
    idx = (tri_id - 1).clamp(min=0)

    zero = torch.zeros_like(idx)
    instance = torch.where(hit, inst_tab[idx], zero)
    part = torch.where(hit, part_tab[idx], zero)

    # Interpolate camera-space depth and colour noise; labels are gathered, never
    # interpolated.
    interp, _ = dr.interpolate(attr.contiguous(), rast, tri)
    depth = torch.where(hit, interp[..., 0], torch.zeros_like(interp[..., 0]))

    bg = torch.as_tensor(BACKGROUND_COLOR, dtype=torch.float32, device=device)
    rgb = torch.where(hit[..., None], col_tab[idx] * (1.0 + interp[..., 1:2]), bg)

    if cfg.antialias:
        # RGB only; antialiasing integer labels would blend ids.
        rgb = dr.antialias(rgb.contiguous(), rast, clip.contiguous(), tri)

    # nvdiffrast row 0 is the bottom of the frame; make row 0 the top.
    rgb, instance, part, depth = (t.flip(1) for t in (rgb, instance, part, depth))
    rgb_u8 = (rgb.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
    inst_np = instance.to(torch.int32).cpu().numpy()
    part_np = part.to(torch.int32).cpu().numpy()
    depth_np = depth.to(torch.float32).cpu().numpy()

    out = []
    for r, si in enumerate(soup.scene_indices):
        sc = batch.scenes[si]
        out.append(
            RenderResult(
                rgb=rgb_u8[r],
                instance=inst_np[r],
                part=part_np[r],
                depth=depth_np[r],
                backend="nvdiffrast",
                scene_index=si,
                status=sc.status,
                instance_meta=_instance_meta(sc, soup.shells[r]),
            )
        )
    return out


# ------------------------------------------------------------------------------ API
def render_batch_grouped(
    batch_result,
    config: RenderConfig | None = None,
    *,
    max_tris_per_call: int = MAX_TRIS_PER_CALL,
    max_images_per_call: int = MAX_IMAGES_PER_CALL,
    **kwargs,
) -> list[RenderResult]:
    """Render every scene of a :class:`~_gen.pipeline.batch.BatchResult` from its groups.

    Same contract as :func:`_gen.render.render.render_batch`: one result per input scene,
    in input order; a scene with no placed objects renders its room shell alone.
    ``kwargs`` override :class:`~_gen.render.render.RenderConfig` fields.
    """
    cfg = config or RenderConfig()
    if kwargs:
        cfg = RenderConfig(**{**cfg.__dict__, **kwargs})

    scenes = batch_result.scenes
    out: list[RenderResult | None] = [None] * len(scenes)
    rows = list(range(len(scenes)))
    if not rows:
        return out

    groups_np = _prepare_groups(batch_result)
    entries = _entries_by_scene(batch_result)
    shell_tris = max_shell_triangles(cfg)
    per_scene_tris = [
        shell_tris + sum(groups_np[k].n_faces for _s, k, _i in entries.get(i, ()))
        for i in rows
    ]
    chunks = _chunk_rows(rows, per_scene_tris, max_tris_per_call, max_images_per_call)

    for chunk in chunks:
        soup = assemble_batch(batch_result, chunk, groups_np, entries, cfg)
        results = _rasterise_chunk(batch_result, soup, cfg)
        for res in results:
            out[res.scene_index] = res
    return out
