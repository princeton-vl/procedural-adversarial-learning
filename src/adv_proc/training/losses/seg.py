import torch
import torch.nn.functional as F


def bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-scene mean per-pixel BCE. `logits` and `target` are (N, 1, H, W) -> (N,).

    Unmasked: a scene with no visible chair is an all-negative example, not a special
    case.
    """
    if logits.shape != target.shape:
        raise ValueError(f"logits {tuple(logits.shape)} and target "
                         f"{tuple(target.shape)} must match")
    per_pixel = F.binary_cross_entropy_with_logits(
        logits, target.to(logits.dtype), reduction="none")
    return per_pixel.flatten(1).mean(1)
