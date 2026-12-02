"""Hybrid Muon (Jordan et al. 2024) on the hidden 2D/4D weights, AdamW on everything else.

`build_muon` returns the pair as one optimizer and one scheduler.
"""

from __future__ import annotations

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

NS_COEFFS = (3.4445, -4.7750, 2.0315)
NS_STEPS = 5
MOMENTUM = 0.95
BETAS = (0.9, 0.999)
WARMUP_STEPS = 200
ETA_MIN_FRAC = 0.01
HEAD_NAMES = ("out", "head")


@torch.no_grad()
def orthogonalize(G: torch.Tensor, steps: int = NS_STEPS) -> torch.Tensor:
    """Approximate the orthogonal polar factor of G by quintic Newton-Schulz."""
    a, b, c = NS_COEFFS
    X = G.to(torch.bfloat16)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return (X.T if transposed else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Nesterov momentum with an orthogonalised update. 2D/4D parameters only."""

    def __init__(self, params, lr: float = 0.03, momentum: float = MOMENTUM,
                 ns_steps: int = NS_STEPS):
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("buf", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                upd = p.grad.add(buf, alpha=g["momentum"])
                flat = upd.reshape(upd.size(0), -1)
                o = orthogonalize(flat, g["ns_steps"]).reshape(upd.shape)
                p.add_(o * max(1.0, flat.size(0) / flat.size(1)) ** 0.5, alpha=-g["lr"])
        return loss


def split_params(model: torch.nn.Module) -> tuple[list, list]:
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = any(name.startswith(h + ".") or f".{h}." in name for h in HEAD_NAMES)
        (muon if p.ndim in (2, 4) and not is_head else adamw).append(p)
    return muon, adamw


class _Group:
    def __init__(self, parts):
        self.parts = parts

    def step(self):
        for p in self.parts:
            p.step()

    def zero_grad(self, set_to_none: bool = True):
        for p in self.parts:
            p.zero_grad(set_to_none=set_to_none)


def _warmup_cosine(opt, base_lr: float, steps: int):
    warm = max(1, min(WARMUP_STEPS, steps // 20))
    return SequentialLR(opt, milestones=[warm], schedulers=[
        LinearLR(opt, start_factor=0.01, total_iters=warm),
        CosineAnnealingLR(opt, T_max=max(1, steps - warm), eta_min=base_lr * ETA_MIN_FRAC),
    ])


def build_muon(model: torch.nn.Module, steps: int, muon_lr: float = 0.03,
               adam_lr: float = 3e-4):
    """(optimizer, lr_scheduler) for `steps` training steps, each warmup + cosine."""
    muon_params, adam_params = split_params(model)
    adam = torch.optim.AdamW(adam_params, lr=adam_lr, betas=BETAS, weight_decay=0.0)
    muon = Muon(muon_params, lr=muon_lr)
    return (_Group([adam, muon]),
            _Group([_warmup_cosine(adam, adam_lr, steps),
                    _warmup_cosine(muon, muon_lr, steps)]))
