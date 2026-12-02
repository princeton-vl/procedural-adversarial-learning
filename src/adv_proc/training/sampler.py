from __future__ import annotations

import cma
import numpy as np
import torch

from .common import Sampler

SIGMA0 = 0.25             # a quarter of the box width
LAM_MIN = 14
POOL = 2                  # batches pooled into each generation
REPLACE_EVERY = 20        # generations between replacement passes
REPLACE_FRAC = 0.25       # fraction of members replaced each pass


class PopulationSampler(Sampler):
    """`k` diagonal CMA-ES members with `lam` samples each, plus `n_ballast` uniform samples.

    Each generation pools `POOL` batches.
    """

    def __init__(self, d: int, k: int = 16, lam: int = 14, n_ballast: int = 32,
                 seed: int = 0) -> None:
        if lam < LAM_MIN or n_ballast < 1:
            raise ValueError(f"need lam >= {LAM_MIN} and n_ballast >= 1")
        self.d, self.k, self.lam = d, k, lam
        self.n = k * lam + n_ballast
        self.rng = np.random.default_rng(seed)
        self.members = [self._new_member() for _ in range(k)]
        self.worst = np.zeros(k)   # each member's worst fitness in its last generation
        self.generation = 0
        self._buf: list[tuple[list[np.ndarray], np.ndarray]] = []

    def _new_member(self) -> cma.CMAEvolutionStrategy:
        """A member centred at a uniformly random point."""
        return cma.CMAEvolutionStrategy(self.rng.random(self.d), SIGMA0, {
            "popsize": POOL * self.lam, "bounds": [0.0, 1.0], "CMA_diagonal": True,
            "seed": int(self.rng.integers(1, 2**31)),
            "verbose": -9, "verb_log": 0, "signals_filename": ""})

    def ask(self, n: int) -> torch.Tensor:
        """`lam` rows from each member in turn, then the uniform ballast."""
        if n != self.n:
            raise ValueError(f"batch size {n} is not k * lam + n_ballast = {self.n}")
        self._asked = [es.ask(self.lam) for es in self.members]
        ballast = self.rng.random((n - self.k * self.lam, self.d))
        return torch.as_tensor(np.concatenate(self._asked + [ballast]), dtype=torch.float32)

    def tell(self, u: torch.Tensor, fitness: torch.Tensor) -> None:
        """Fitness for the rows of the last `ask`, in the order it returned them."""
        f = fitness.detach().float().cpu().numpy()
        if len(f) != self.n:
            raise ValueError(f"tell() got {len(f)} values for a batch of {self.n}")
        self._buf.append((self._asked, f))
        if len(self._buf) == POOL:
            self._update()

    def _update(self) -> None:
        for i, es in enumerate(self.members):
            X = np.concatenate([asked[i] for asked, _ in self._buf])
            F = np.concatenate([f[i * self.lam:(i + 1) * self.lam] for _, f in self._buf])
            es.tell(list(X), list(-F))
            self.worst[i] = F.max()
        baseline = np.concatenate([f[self.k * self.lam:] for _, f in self._buf]).mean()
        self._buf = []
        self.generation += 1
        if self.generation % REPLACE_EVERY == 0:
            # Replace the least fit: fitness is the worst case above the ballast mean
            # plus the distance to the nearest other member, each scaled to [0, 1].
            M = np.array([es.result.xfavorite for es in self.members])
            gap = np.linalg.norm(M[:, None, :] - M[None, :, :], axis=2)
            np.fill_diagonal(gap, np.inf)
            span = max(self.worst.max() - baseline, 1e-6)
            error = np.clip((self.worst - baseline) / span, 0.0, 1.0)
            # sqrt(d/6) is the RMS distance between two uniform points in the cube
            separation = np.clip(gap.min(axis=1) / np.sqrt(self.d / 6.0), 0.0, 1.0)
            for i in np.argsort(error + separation)[:round(REPLACE_FRAC * self.k)]:
                self.members[i] = self._new_member()
