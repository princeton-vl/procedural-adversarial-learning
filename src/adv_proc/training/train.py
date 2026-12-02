"""The training loop."""

from __future__ import annotations
from datetime import datetime

import torch

from ..environments.base import Environment
from .common import Sampler, TrainConfig

PRINT_EVERY = 100


def train(model: torch.nn.Module, env: Environment, sampler: Sampler,
          cfg: TrainConfig) -> torch.nn.Module:
    """Train `model` for `cfg.steps` steps on scenes `sampler` chooses."""
    model.to(cfg.device).train()
    cuda = torch.device(cfg.device).type == "cuda"
    # `model` keeps the clean state_dict; the wrapper shares its parameters.
    forward = torch.compile(model) if cuda else model

    # Scene parameters stay on the CPU; that is where the samplers draw.
    for step in range(1, cfg.steps + 1):
        u = sampler.ask(cfg.batch_size)
        img, target = env.generate(u)
        img = img.to(cfg.device)
        target = {k: v.to(cfg.device) for k, v in target.items()}

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            pred = forward(img)
            loss = cfg.reduction(cfg.loss_fn(pred, target))

        # The sampler ranks on the fitness, so it is computed at full precision.
        sampler.tell(u, cfg.fitness_fn(pred.detach().float(), target))

        loss.backward()
        cfg.optimizer.step()
        cfg.optimizer.zero_grad()
        if cfg.lr_scheduler is not None:
            cfg.lr_scheduler.step()

        if step % PRINT_EVERY == 0:
            print(f"{datetime.now().isoformat(timespec='seconds')}  step {step}  loss {loss.item():.6f}")

    return model
