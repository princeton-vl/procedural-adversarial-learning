"""TuRBO-1 (Eriksson et al. 2019), following the BoTorch TuRBO-1 tutorial
(https://github.com/pytorch/botorch/blob/main/tutorials/turbo_1/turbo_1.ipynb): the same exact GP
(ARD Matern-5/2), trust-region rules and Thompson sampling. Departures from the tutorial: a fresh
Sobol design whenever the region collapses (restarts, as in the paper), at most 1,024 GP training
points per round so the GP stays tractable at 1e6 queries, batches of 256, and seeded generators."""

from __future__ import annotations

from collections.abc import Callable
import math

from botorch.exceptions.errors import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.generation import MaxPosteriorSampling
from botorch.models import SingleTaskGP
import gpytorch
from gpytorch.constraints import Interval
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
import numpy as np
import torch

from . import Result

SEED = 271828
BATCH = 256       # q, points per round
TRAIN_CAP = 1024  # most GP training points per round
LENGTH_INIT, LENGTH_MIN, LENGTH_MAX = 0.8, 0.5 ** 7, 1.6
SUCCESS_TOLERANCE = 10


def training_set(x, y, center, weights, length):
    """At most TRAIN_CAP points of this restart: the best half and the most recent inside the
    trust region, topped up with the restart's best points outside it."""
    if len(x) <= TRAIN_CAP:
        return x, y
    inside = ((x - center).abs() <= weights * length / 2).all(dim=1).nonzero().flatten()
    best = inside[torch.topk(y[inside, 0], min(TRAIN_CAP // 2, len(inside))).indices]
    recent = inside[-(TRAIN_CAP - len(best)):]
    idx = torch.unique(torch.cat((best, recent)))
    if len(idx) < TRAIN_CAP:
        rest = torch.ones(len(x), dtype=torch.bool, device=x.device)
        rest[idx] = False
        rest = rest.nonzero().flatten()
        idx = torch.cat((idx, rest[torch.topk(y[rest, 0], TRAIN_CAP - len(idx)).indices]))
    return x[idx], y[idx]


def propose(x, y, weights, length, q, perturb):
    """Fit the GP and Thompson-sample q points in the trust region. Returns (points, weights)."""
    d = x.shape[1]
    n_cand = min(5000, max(2000, 200 * d))
    center = x[int(y.argmax())]
    tx, ty = training_set(x, y, center, weights, length)
    ty = (ty - ty.mean()) / ty.std().clamp_min(1e-12)
    model = SingleTaskGP(
        tx, ty, likelihood=GaussianLikelihood(noise_constraint=Interval(1e-8, 1e-3)),
        covar_module=ScaleKernel(MaternKernel(
            nu=2.5, ard_num_dims=d, lengthscale_constraint=Interval(0.005, 4.0))))
    with gpytorch.settings.max_cholesky_size(float("inf")):
        try:
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        except ModelFittingError:
            pass  # keep the hyperparameters the fit reached
        ls = model.covar_module.base_kernel.lengthscale.detach().view(-1)
        weights = ls / ls.mean()
        weights = weights / torch.prod(weights.pow(1.0 / d))
        lb = (center - weights * length / 2).clamp(0.0, 1.0)
        ub = (center + weights * length / 2).clamp(0.0, 1.0)
        pert = lb + (ub - lb) * perturb.draw(n_cand).to(x)
        # Each candidate perturbs about min(20, d) coordinates of the incumbent, at least one.
        mask = torch.rand(n_cand, d, device=x.device, dtype=x.dtype) <= min(20.0 / d, 1.0)
        none = torch.where(mask.sum(dim=1) == 0)[0]
        mask[none, torch.randint(0, d, (len(none),), device=x.device)] = True
        cand = center.expand(n_cand, d).clone()
        cand[mask] = pert[mask]
        with torch.no_grad():
            x_next = MaxPosteriorSampling(model=model, replacement=False)(cand, num_samples=q)
    return x_next, weights


def turbo(d: int, f: Callable[[np.ndarray], np.ndarray], budget: int) -> Result:
    """Maximise `f` over [0,1]^d with TuRBO-1, using exactly `budget` evaluations."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    design = torch.quasirandom.SobolEngine(d, scramble=True, seed=SEED)
    perturb = torch.quasirandom.SobolEngine(d, scramble=True, seed=SEED + 1)
    failure_tolerance = math.ceil(max(4.0, d) / BATCH)
    used, best_x, best_y = 0, None, -math.inf
    trace: list[tuple[int, float]] = []
    restart = True
    while used < budget:
        if restart:  # fresh Sobol design; the old points are dropped
            x_next = design.draw(min(budget - used, max(2 * d, BATCH))).to(dev, torch.double)
            x, y = x_next.new_zeros((0, d)), x_next.new_zeros((0, 1))
            weights = torch.ones(d, device=dev, dtype=torch.double)
        else:
            x_next, weights = propose(x, y, weights, length, min(budget - used, BATCH), perturb)
        y_next = torch.as_tensor(np.asarray(f(x_next.float().cpu().numpy()), dtype=np.float64),
                                 device=dev).unsqueeze(-1)
        x, y = torch.cat((x, x_next)), torch.cat((y, y_next))
        used += len(x_next)
        i = int(y_next.argmax())
        if float(y_next[i]) > best_y:
            best_x, best_y = x_next[i].float().cpu().numpy(), float(y_next[i])
        trace.append((used, best_y))

        batch_best = float(y_next.max())
        if restart:
            restart, length, region_best = False, LENGTH_INIT, batch_best
            successes, failures = 0, 0
            continue
        if batch_best > region_best + 1e-3 * abs(region_best):
            successes, failures = successes + 1, 0
        else:
            successes, failures = 0, failures + 1
        if successes == SUCCESS_TOLERANCE:
            length, successes = min(2.0 * length, LENGTH_MAX), 0
        elif failures == failure_tolerance:
            length, failures = length / 2.0, 0
        region_best = max(region_best, batch_best)
        if length < LENGTH_MIN:
            restart = True
    return Result(x=best_x, score=best_y, evals=used,
                  trace=np.asarray(trace, dtype=np.float64))
