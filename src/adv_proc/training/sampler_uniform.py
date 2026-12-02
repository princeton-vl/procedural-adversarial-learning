"""I.i.d. uniform scenes, with no adaptation."""

from __future__ import annotations

import torch

from .common import Sampler

class UniformSampler(Sampler):
    """Draws from [0,1]^d. `tell` is a no-op."""

    def __init__(self, d: int, seed: int = 0) -> None:
        self.d = d
        # A CPU generator, so the seed replays the same draws on any machine.
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

    def ask(self, n: int) -> torch.Tensor:
        return torch.rand(n, self.d, generator=self.generator)

    def tell(self, u: torch.Tensor, fitness: torch.Tensor) -> None:
        pass
