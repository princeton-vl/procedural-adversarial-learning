"""Process-local Anny model and batched CUDA body generation before placement."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .garment import Outfit, outfit
from .pose_prior import DRIVEN_BONES
from .spec import CURATED_MODIFIERS, PHENOTYPE_LABELS, HumanSpec
from .taxonomy import (
    ANNY_FIT_TOPOLOGY,
    ANNY_RIG,
    ANNY_TOPOLOGY,
    ANNY_VERSION,
    N_BONES,
    N_KEYPOINTS,
    N_LOCAL_MODIFIERS,
    N_PHENOTYPES,
    N_FULL_VERTICES,
    N_TRIANGLES,
    N_VERTICES,
    POSE_PARAMETERIZATION,
)

__all__ = [
    "AnnyBank",
    "BodyBatch",
    "GarmentTensors",
    "garment_tensors",
    "bank",
    "forward_humans",
    "anny_cache_dir",
    "reset_bank",
    "ANNY_CALL_SIZE",
]

#: Fixed anny call size (anny's output depends on call size); the last call is padded
#: by repeating its final spec.
ANNY_CALL_SIZE = 256

def _quiet_warp() -> None:
    """Stop NVIDIA Warp printing to stdout; must run before anny triggers ``wp.init()``."""
    try:
        import warp

        warp.config.quiet = True
    except Exception:  # pragma: no cover - warp is a hard dep of anny; never fatal here
        pass


_quiet_warp()

_BANKS: dict[tuple, "AnnyBank"] = {}


def anny_cache_dir() -> Path | None:
    """Anny's asset cache: ``$ANNY_CACHE_DIR``, else ``$HOME/.cache/anny``, else ``None``."""
    env = os.environ.get("ANNY_CACHE_DIR")
    if env:
        return Path(env)
    home = os.environ.get("HOME")
    return Path(home) / ".cache" / "anny" if home else None


@dataclass
class BodyBatch:
    """Every body of one generation batch, anchored into the local frame.

    Host numpy arrays in the order the caller supplied the specs.
    """

    #: (N, V, 3) float32 local vertices: xy-centred, ``z_min == 0``
    verts: np.ndarray
    #: (N, 23, 3) float32 keypoints in the same local frame as ``verts``
    keypoints_local: np.ndarray
    #: (N, 3) float64 local extent ``(w, d, h)`` of the posed body
    dims: np.ndarray
    #: (N, 3) float64 offset subtracted from anny's frame to reach the local frame
    anchor: np.ndarray
    #: (N, 3) float64 extent of the anchored float32 vertices; equals
    #: ``mesh.tilted_local_frame(verts[i], 0.0)[0]`` computed on the host.
    local_dims: np.ndarray


class AnnyBank:
    """A constructed Anny model plus its COCO keypoint regressor, held for the process."""

    def __init__(self, device: str = "cuda", dtype: torch.dtype = torch.float32):
        import anny

        if anny.__version__ != ANNY_VERSION:
            raise AssertionError(
                f"anny {anny.__version__} is installed but this package pins "
                f"{ANNY_VERSION}; the part taxonomy, the keypoint regressor and the "
                "pose axes were all derived against the pinned version"
            )
        # ``body_model`` supplies the rendered topology and COCO regressor on the host.
        # ``model`` supplies the full ``base.obj`` vertex order addressed by garments.
        body_model = anny.Anny(
            topology=ANNY_TOPOLOGY,
            rig=ANNY_RIG,
            local_changes="default",
            pose_parameterization=POSE_PARAMETERIZATION,
        )
        regressor = anny.KeypointsRegressor.coco(body_model)
        model = anny.Anny(
            topology=ANNY_FIT_TOPOLOGY,
            rig=ANNY_RIG,
            local_changes="default",
            pose_parameterization=POSE_PARAMETERIZATION,
        )
        self.device = torch.device(device)
        self.dtype = dtype
        self.body_model = body_model
        self.model = model.to(device=self.device, dtype=dtype)
        self.regressor = regressor.to(device=self.device, dtype=dtype)
        self.bone_index = {b: i for i, b in enumerate(model.bone_labels)}
        self.modifier_index = {m: i for i, m in enumerate(model.local_change_labels)}
        #: (13718,) int64 on the device: full-mesh indices of the rendered body. Taken
        #: from anny and checked against the artifact's copy in :func:`garment_tensors`.
        self.body_sel = torch.as_tensor(
            np.asarray(body_model.base_mesh_vertex_indices, dtype=np.int64),
            device=self.device,
        )
        self.assert_reference_constants()

    # ------------------------------------------------------- reference constants
    def assert_reference_constants(self) -> dict:
        """Assert the recorded topology constants against the live model."""
        m = self.body_model
        got = {
            "n_vertices": int(m.template_vertices.shape[0]),
            "n_triangles": int(m.get_triangular_faces().shape[0]),
            "n_bones": int(m.bone_count),
            "n_phenotypes": len(m.phenotype_labels),
            "n_local_modifiers": len(m.local_change_labels),
            "n_keypoints": len(self.regressor.labels),
            "n_full_vertices": int(self.model.template_vertices.shape[0]),
            "n_body_sel": int(self.body_sel.shape[0]),
        }
        want = {
            "n_full_vertices": N_FULL_VERTICES,
            "n_body_sel": N_VERTICES,
            "n_vertices": N_VERTICES,
            "n_triangles": N_TRIANGLES,
            "n_bones": N_BONES,
            "n_phenotypes": N_PHENOTYPES,
            "n_local_modifiers": N_LOCAL_MODIFIERS,
            "n_keypoints": N_KEYPOINTS,
        }
        if got != want:
            raise AssertionError(f"anny topology constants changed: got {got}, want {want}")
        if tuple(m.phenotype_labels) != PHENOTYPE_LABELS:
            raise AssertionError(
                f"phenotype order changed: {tuple(m.phenotype_labels)} != {PHENOTYPE_LABELS}"
            )
        missing = [c for c in CURATED_MODIFIERS if c not in self.modifier_index]
        if missing:
            raise AssertionError(f"curated modifiers absent from this anny build: {missing}")
        return got

    @property
    def keypoint_labels(self) -> list[str]:
        return list(self.regressor.labels)


# ------------------------------------------------------------------------- garments
@dataclass
class GarmentTensors:
    """One outfit's artifacts as device tensors, uploaded once per process."""

    key: str
    ref_idx: torch.Tensor  # (Vg, 3) long, into the full 19,158-vertex mesh
    ref_w: torch.Tensor  # (Vg, 3)
    offset: torch.Tensor  # (Vg, 3)
    pair: torch.Tensor  # (Vg-independent) (3, 2) long
    den: torch.Tensor  # (3,)
    sign: torch.Tensor  # (3,)
    lbs_idx: torch.Tensor  # (Vg, 8) long
    lbs_w: torch.Tensor  # (Vg, 8)
    n_verts: int
    #: garment vertex counts in render order, for splitting the concatenated block back
    splits: tuple[int, ...]

    def posed(self, rest_full: torch.Tensor, bone_transforms: torch.Tensor) -> torch.Tensor:
        """Map ``(B, 19158, 3)`` rest vertices to ``(B, Vg, 3)`` posed garments.

        The rest garment is a fixed sparse affine map of the unposed body: a
        barycentric combination of three body vertices plus an offset scaled by two body
        measurements per axis, followed by LBS with the body's ``bone_transforms``.
        """
        if self.n_verts == 0:
            return rest_full.new_zeros((rest_full.shape[0], 0, 3))
        ax = torch.arange(3, device=rest_full.device)
        s = self.sign * (
            rest_full[:, self.pair[:, 0], ax] - rest_full[:, self.pair[:, 1], ax]
        ) / self.den
        g = (
            torch.einsum("vk,bvkc->bvc", self.ref_w, rest_full[:, self.ref_idx])
            + self.offset * s[:, None, :]
        )
        m = bone_transforms[:, :, :3, :3][:, self.lbs_idx]  # (B, Vg, 8, 3, 3)
        tr = bone_transforms[:, :, :3, 3][:, self.lbs_idx]  # (B, Vg, 8, 3)
        x = (m @ g[:, :, None, :, None]).squeeze(-1) + tr
        return (x * self.lbs_w[None, :, :, None]).sum(2)


_GARMENTS: dict[tuple, GarmentTensors] = {}


def garment_tensors(bank_: "AnnyBank", wear: Outfit | None = None) -> GarmentTensors:
    """Upload the worn outfit to ``bank_``'s device.  Process-level, cached per device."""
    wear = wear if wear is not None else outfit()
    key = (str(bank_.device), bank_.dtype, wear.key)
    got = _GARMENTS.get(key)
    if got is not None:
        return got
    dev, dt = bank_.device, bank_.dtype
    if wear.garments:
        # Catches garments compiled against a different anny build, which would
        # otherwise fit to the wrong body part silently.
        sel = torch.as_tensor(wear.body_sel_idx, device=dev)
        if not torch.equal(sel, bank_.body_sel):
            raise AssertionError(
                "the garment artifacts' body_sel_idx disagrees with this anny build's "
                "base_mesh_vertex_indices; the capsule was compiled against a different "
                "anny and must be recompiled, not coerced"
            )
    cat = lambda k, dt_=None: torch.as_tensor(  # noqa: E731
        np.concatenate([getattr(g, k) for g in wear.garments])
        if wear.garments
        else np.zeros((0, 3), dtype=np.float32),
        device=dev,
        dtype=dt_ or dt,
    )
    g0 = wear.garments[0] if wear.garments else None
    got = GarmentTensors(
        key=wear.key,
        ref_idx=cat("ref_idx", torch.long),
        ref_w=cat("ref_w"),
        offset=cat("offset"),
        # scale_pairs/den/sign are per-axis and shared by every garment (checked below).
        pair=torch.as_tensor(
            g0.scale_pairs if g0 is not None else np.zeros((3, 2), np.int64),
            device=dev, dtype=torch.long,
        ),
        den=torch.as_tensor(
            g0.scale_den if g0 is not None else np.ones(3, np.float32), device=dev, dtype=dt
        ),
        sign=torch.as_tensor(
            g0.scale_sign if g0 is not None else np.ones(3, np.float32), device=dev, dtype=dt
        ),
        lbs_idx=cat("lbs_idx", torch.long) if wear.garments else torch.zeros((0, 8), dtype=torch.long, device=dev),
        lbs_w=cat("lbs_w") if wear.garments else torch.zeros((0, 8), dtype=dt, device=dev),
        n_verts=wear.n_verts,
        splits=tuple(g.n_verts for g in wear.garments),
    )
    for g in wear.garments[1:]:
        if not (
            np.array_equal(g.scale_pairs, g0.scale_pairs)
            and np.allclose(g.scale_den, g0.scale_den)
            and np.allclose(g.scale_sign, g0.scale_sign)
        ):
            raise AssertionError(
                f"{g.name} and {g0.name} use different MHCLO scale blocks; they cannot "
                "share one scale table and this decode would be wrong for one of them"
            )
    _GARMENTS[key] = got
    return got


def bank(device: str = "cuda", dtype: torch.dtype = torch.float32) -> AnnyBank:
    """The process-level singleton.  Construct here and nowhere else."""
    key = (str(device), dtype)
    b = _BANKS.get(key)
    if b is None:
        b = AnnyBank(device=device, dtype=dtype)
        _BANKS[key] = b
    return b


def reset_bank() -> None:  # pragma: no cover - test hygiene only
    _BANKS.clear()
    _GARMENTS.clear()


# ------------------------------------------------------------------------- rotations
def _pose_dict(bank_: AnnyBank, rotvecs: torch.Tensor) -> dict[str, torch.Tensor]:
    """``(N, J, 3)`` rotation vectors -> the per-bone ``(N, 4, 4)`` transforms anny takes."""
    n = rotvecs.shape[0]
    theta = rotvecs.norm(dim=-1, keepdim=True)  # (N, J, 1)
    small = theta < 1e-9
    safe = torch.where(small, torch.ones_like(theta), theta)
    a = torch.where(small, torch.ones_like(theta), torch.sin(theta) / safe)
    bq = torch.where(small, torch.full_like(theta, 0.5), (1.0 - torch.cos(theta)) / safe**2)
    k = torch.zeros(rotvecs.shape[:-1] + (3, 3), dtype=rotvecs.dtype, device=rotvecs.device)
    k[..., 0, 1], k[..., 0, 2] = -rotvecs[..., 2], rotvecs[..., 1]
    k[..., 1, 0], k[..., 1, 2] = rotvecs[..., 2], -rotvecs[..., 0]
    k[..., 2, 0], k[..., 2, 1] = -rotvecs[..., 1], rotvecs[..., 0]
    eye = torch.eye(3, dtype=rotvecs.dtype, device=rotvecs.device).expand_as(k)
    r = eye + a[..., None] * k + bq[..., None] * (k @ k)  # (N, J, 3, 3)

    out: dict[str, torch.Tensor] = {}
    for j, bone in enumerate(DRIVEN_BONES):
        if bone not in bank_.bone_index:
            raise KeyError(f"bone {bone!r} is not in the anny rig")
        m = torch.eye(4, dtype=rotvecs.dtype, device=rotvecs.device).repeat(n, 1, 1)
        m[:, :3, :3] = r[:, j]
        out[bone] = m
    return out


# --------------------------------------------------------------------- batched forward
def forward_humans(
    specs: list[HumanSpec],
    *,
    device: str = "cuda",
) -> BodyBatch:
    """Generate, dress and anchor every body in ``specs`` (flattened across scenes).

    Returned arrays are in ``specs`` order.
    """
    if not specs:
        nv = N_VERTICES + outfit().n_verts
        empty_v = np.zeros((0, nv, 3), dtype=np.float32)
        return BodyBatch(
            verts=empty_v,
            keypoints_local=np.zeros((0, N_KEYPOINTS, 3), dtype=np.float32),
            dims=np.zeros((0, 3)),
            anchor=np.zeros((0, 3)),
            local_dims=np.zeros((0, 3)),
        )

    b = bank(device=device)
    dev, dt = b.device, b.dtype
    n = len(specs)

    pheno = torch.tensor(
        np.array([s.phenotype for s in specs], dtype=np.float64), dtype=dt, device=dev
    )
    mods = torch.zeros((n, N_LOCAL_MODIFIERS), dtype=dt, device=dev)
    if CURATED_MODIFIERS:
        cols = torch.tensor(
            [b.modifier_index[m] for m in CURATED_MODIFIERS], dtype=torch.int64, device=dev
        )
        vals = torch.tensor(
            np.array([s.modifiers for s in specs], dtype=np.float64), dtype=dt, device=dev
        )
        mods[:, cols] = vals
    rotvecs = torch.tensor(
        np.array([s.rotvecs for s in specs], dtype=np.float64), dtype=dt, device=dev
    )

    # Pad to a whole number of fixed-size calls.
    n_pad = (-n) % ANNY_CALL_SIZE
    if n_pad:
        pad = lambda t: torch.cat([t, t[-1:].expand(n_pad, *t.shape[1:])], 0)  # noqa: E731
        pheno, mods, rotvecs = pad(pheno), pad(mods), pad(rotvecs)

    wear = garment_tensors(b)

    with torch.no_grad():
        v_parts, k_parts = [], []
        for i in range(0, n + n_pad, ANNY_CALL_SIZE):
            sl = slice(i, i + ANNY_CALL_SIZE)
            # ``Anny.forward`` inlined: clothing needs the rest vertices and
            # ``bone_transforms``, which ``forward`` does not return.
            pose_p, ph_p, mod_p, fac_p = b.model.get_tensor_inputs(
                _pose_dict(b, rotvecs[sl]), pheno[sl], mods[sl], None
            )
            coeffs = b.model._get_phenotype_blendshape_coefficients(ph_p, mod_p, fac_p)
            rest_out = b.model.get_rest_model(coeffs)
            bt, _ = b.model.get_bone_transforms(pose_p, rest_out["rest_bone_poses"])
            rest_full = rest_out["rest_vertices"].expand(bt.shape[0], -1, -1)
            full = b.model.get_skinned_vertices(bone_transforms=bt, rest_vertices=rest_full)
            body = full[:, b.body_sel]  # (S, 13718, 3) -- the rendered topology, exactly
            k_parts.append(b.regressor({"vertices": body}))  # (S, 23, 3)
            if wear.n_verts:
                v_parts.append(torch.cat([body, wear.posed(rest_full, bt)], 1))
            else:
                v_parts.append(body)
        verts = torch.cat(v_parts, 0)[:n] if len(v_parts) > 1 else v_parts[0][:n]
        kp = torch.cat(k_parts, 0)[:n] if len(k_parts) > 1 else k_parts[0][:n]

        # Anchor and extent are taken over the drawn mesh, clothes included.
        lo = verts.amin(dim=1)
        hi = verts.amax(dim=1)
        # Local frame: xy bbox centre at the origin, lowest vertex on z = 0.
        anchor = torch.stack([(lo[:, 0] + hi[:, 0]) * 0.5, (lo[:, 1] + hi[:, 1]) * 0.5, lo[:, 2]], 1)
        local = verts - anchor[:, None, :]
        kp_local = kp - anchor[:, None, :]
        dims = hi - lo
        # Widen after the exact amin/amax so this matches the host's float64 extent.
        local_dims = local.amax(dim=1).double() - local.amin(dim=1).double()

    return BodyBatch(
        verts=np.ascontiguousarray(local.cpu().numpy(), dtype=np.float32),
        keypoints_local=np.ascontiguousarray(kp_local.cpu().numpy(), dtype=np.float32),
        dims=dims.double().cpu().numpy(),
        anchor=anchor.double().cpu().numpy(),
        local_dims=np.ascontiguousarray(local_dims.cpu().numpy(), dtype=np.float64),
    )
