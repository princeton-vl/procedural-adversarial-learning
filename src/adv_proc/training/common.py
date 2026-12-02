from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

import torch

from .reductions import mean

class Sampler(ABC):
    @abstractmethod
    def ask(self, n: int) -> torch.Tensor:
        """Return an (n, env.C) float tensor of points in [0,1]^d."""
        ...

    @abstractmethod
    def tell(self, u: torch.Tensor, fitness: torch.Tensor) -> None:
        """Report the per-scene fitness of the points last asked for."""
        ...

@dataclass(frozen=True)
class TrainConfig:
    optimizer: torch.optim.Optimizer
    loss_fn: Callable[[torch.Tensor, dict[str, torch.Tensor]], torch.Tensor]
    fitness_fn: Callable[[torch.Tensor, dict[str, torch.Tensor]], torch.Tensor]
    steps: int
    batch_size: int
    device: torch.device | str = "cpu"
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    reduction: Callable[[torch.Tensor], torch.Tensor] = mean


