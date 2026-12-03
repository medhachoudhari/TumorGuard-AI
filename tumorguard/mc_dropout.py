"""Monte Carlo Dropout: real stochastic forward passes through the trained network.

Dropout modules are switched to train mode; BatchNorm stays in eval mode so its
running statistics are used and not updated. All outputs are computed from the
actual passes. These uncertainty values are RAW model statistics: they are not
calibrated and not validated against segmentation error.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

_EPS = 1e-7


def enable_dropout(model: nn.Module) -> None:
    """Whole model to eval, then only Dropout layers back to train mode."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            m.train()


@dataclass
class MCDropoutResult:
    num_passes: int
    mean_prob: torch.Tensor  # (B,1,H,W) predictive mean of sigmoid probabilities
    variance: torch.Tensor  # (B,1,H,W) unbiased variance across passes (0 if one pass)
    entropy: torch.Tensor  # (B,1,H,W) binary entropy (nats) of the predictive mean
    max_pass_range: float  # max over pixels of (max pass - min pass)

    @property
    def mean_variance(self) -> float:
        return float(self.variance.mean())

    @property
    def mean_entropy(self) -> float:
        return float(self.entropy.mean())


def predictive_entropy(mean_prob: torch.Tensor) -> torch.Tensor:
    p = torch.nan_to_num(mean_prob, nan=0.5, posinf=1.0, neginf=0.0).clamp(_EPS, 1 - _EPS)
    return -(p * torch.log(p) + (1 - p) * torch.log(1 - p))


@torch.no_grad()
def deterministic_predict(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Standard eval-mode inference (dropout off). Returns sigmoid probabilities."""
    model.eval()
    return torch.sigmoid(model(x))


@torch.no_grad()
def run_mc_dropout(
    model: nn.Module,
    x: torch.Tensor,
    num_passes: int = 10,
    seed: int | None = None,
) -> MCDropoutResult:
    """Run `num_passes` stochastic forward passes. The model is returned to eval mode.

    `seed` only makes the dropout masks reproducible (it uses a forked RNG, so the
    global RNG state is untouched). It does not make the passes identical.
    """
    if num_passes < 2:
        raise ValueError("MC Dropout needs num_passes >= 2 to estimate variance.")
    try:
        enable_dropout(model)
        if seed is None:  # draw from the global RNG: successive calls give different masks
            probs = torch.stack([torch.sigmoid(model(x)) for _ in range(num_passes)], dim=0)
        else:  # reproducible masks, global RNG state restored afterwards
            with torch.random.fork_rng(devices=[x.device] if x.is_cuda else []):
                torch.manual_seed(seed)
                probs = torch.stack([torch.sigmoid(model(x)) for _ in range(num_passes)], dim=0)
    finally:
        model.eval()
    mean_prob = probs.mean(dim=0)
    return MCDropoutResult(
        num_passes=num_passes,
        mean_prob=mean_prob,
        variance=probs.var(dim=0, unbiased=True),
        entropy=predictive_entropy(mean_prob),
        max_pass_range=float((probs.max(dim=0).values - probs.min(dim=0).values).max()),
    )
