import torch
import torch.nn.functional as F

def per_scene_cosine_loss(input: torch.Tensor, target: torch.Tensor,
                          mask: torch.Tensor | None = None) -> torch.Tensor:
    """(N,) mean cosine loss over each scene's foreground. Shapes (N,3,H,W), (N,H,W)."""
    cos = torch.sum(F.normalize(input, dim=1) * target, dim=1)
    if mask is None:
        return (1.0 - cos).mean(dim=(1, 2))
    m = mask.to(cos.dtype)
    return ((1.0 - cos) * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp_min(1.0)

def per_scene_angle_error(input: torch.Tensor, target: torch.Tensor,
                          mask: torch.Tensor | None = None) -> torch.Tensor:
    """(N,) mean angle error over each scene's foreground. Shapes (N,3,H,W), (N,H,W)."""
    input_norm = F.normalize(input, dim=1)
    cos_angle = torch.sum(input_norm * target, dim=1)
    cos_angle = torch.clamp(cos_angle, -1.0 + 1e-6, 1.0 - 1e-6)
    angle = torch.arccos(cos_angle)
    if mask is None:
        m = torch.ones_like(angle)
    else:
        m = mask.to(angle.dtype)
    return (angle * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp_min(1.0)
