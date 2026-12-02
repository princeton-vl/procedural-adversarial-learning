from __future__ import annotations

import math
from collections.abc import Callable

import torch

Reduction = Callable[[torch.Tensor], torch.Tensor]

ALPHA = 0.05

def mean(losses: torch.Tensor) -> torch.Tensor:
    return losses.float().mean()

def tilted(beta: float) -> Reduction:
    def reduce(losses: torch.Tensor) -> torch.Tensor:
        losses = losses.float()
        return (torch.logsumexp(beta * losses, 0) - math.log(losses.numel())) / beta
    return reduce

def cvar(alpha: float = ALPHA) -> Reduction:
    def reduce(losses: torch.Tensor) -> torch.Tensor:
        losses = losses.float()
        return torch.topk(losses, max(1, round(alpha * losses.numel()))).values.mean()
    return reduce
