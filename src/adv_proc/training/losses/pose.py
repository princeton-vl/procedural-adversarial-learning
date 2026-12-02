"""COCO-17 pose: the training loss, and MPJPE as the reported metric."""

import torch
import torch.nn.functional as F

N_KEYPOINTS = 17
N_COORDS = 3 * N_KEYPOINTS
OUT_DIM = N_COORDS + N_KEYPOINTS
ROOT = (11, 12)          # left and right hip; COCO-17 has no pelvis
BCE_WEIGHT = 1.0
MM_PER_M = 1000.0


def split(pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(N, 68) -> coordinates (N, 17, 3) and visibility logits (N, 17)."""
    if pred.ndim != 2 or pred.shape[1] != OUT_DIM:
        raise ValueError(f"the pose head emits (N, {OUT_DIM}); got {tuple(pred.shape)}")
    return pred[:, :N_COORDS].reshape(-1, N_KEYPOINTS, 3), pred[:, N_COORDS:]


def root_relative(kp: torch.Tensor) -> torch.Tensor:
    """(N, 17, 3) with the hip midpoint at the origin, whether or not the hips are visible."""
    return kp - kp[:, ROOT, :].mean(1, keepdim=True)


def _visible_mean(per_kp: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
    """(N,) mean over each scene's visible keypoints; a scene with none scores 0."""
    w = vis.to(per_kp.dtype)
    return (per_kp * w).sum(1) / w.sum(1).clamp_min(1.0)


def pose_loss(pred: torch.Tensor, kp: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
    """(N,) masked coordinate L1 in metres plus visibility BCE.

    `kp` is (N, 17, 3) camera-frame metres, `vis` is (N, 17) in {0, 1}. The L1 term
    covers the visible keypoints; the BCE covers all 17.
    """
    coords, logits = split(pred)
    d = (root_relative(coords.float()) - root_relative(kp.float())).abs()
    coord = _visible_mean(d.mean(-1), vis)
    bce = F.binary_cross_entropy_with_logits(
        logits, vis.to(logits.dtype), reduction="none").mean(1)
    return coord + BCE_WEIGHT * bce


def mpjpe_mm(pred: torch.Tensor, kp: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
    """(N,) root-relative MPJPE over the visible keypoints, in millimetres.

    Uses the generator's visibility, not the predicted logits.
    """
    coords, _ = split(pred)
    d = (root_relative(coords) - root_relative(kp.to(coords.dtype))).norm(dim=-1)
    return _visible_mean(d, vis) * MM_PER_M
