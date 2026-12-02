from abc import ABC, abstractmethod

import torch


class Environment(ABC):
    C: int
    """Abstract base class for task environments."""

    def sample(self, n: int, generator: torch.Generator | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        s = torch.rand(n, self.C, generator=generator)
        return self.generate(s)

    @abstractmethod
    def generate(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Map an (N, C) sample tensor to (input, tgt), tgt a dict of tensors."""
        pass
