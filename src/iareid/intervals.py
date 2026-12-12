"""Asymmetric, garment-induced interval evidence.

Loose clothing does not give a point estimate of a girth; it gives one-sided
evidence: the body surface lies inside the garment surface.  We therefore
predict a lower and upper admissible limit [L_j, U_j] on top of (mu_j, sigma_j)
and train them with a hinge-style loss plus a width penalty, so the head cannot
satisfy the hinge trivially by making every interval vacuous.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class IntervalHead(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_functionals: int = 12,
        hidden: int = 128,
        width_penalty: float = 1e-2,
    ):
        super().__init__()
        self.num_functionals = num_functionals
        self.width_penalty = width_penalty
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * num_functionals),
        )

    def forward(self, features: torch.Tensor, mu: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Bounds are parameterised *relative to mu* and kept ordered.

        delta_low = softplus(a), delta_high = softplus(b)  ->  L = mu - delta_low,
        U = mu + delta_high.  This guarantees L <= mu <= U by construction and
        lets the head express the asymmetry that clothing creates.
        """
        raw = self.mlp(features)
        a, b = raw.chunk(2, dim=-1)
        delta_low = F.softplus(a)
        delta_high = F.softplus(b)
        return {"lower": mu - delta_low, "upper": mu + delta_high}

    def interval_loss(
        self,
        bounds: Dict[str, torch.Tensor],
        target: torch.Tensor,
        beta: float = 1e-2,
    ) -> torch.Tensor:
        """eq. 9 of the paper: quadratic violation + linear width penalty."""
        lower, upper = bounds["lower"], bounds["upper"]
        violation = F.softplus(lower - target) ** 2 + F.softplus(target - upper) ** 2
        width = (upper - lower).clamp_min(0.0)
        return violation.mean() + beta * width.mean()

    @torch.no_grad()
    def coverage(self, bounds: Dict[str, torch.Tensor], target: torch.Tensor) -> float:
        inside = (target >= bounds["lower"]) & (target <= bounds["upper"])
        return inside.float().mean().item()

    @torch.no_grad()
    def mean_width(self, bounds: Dict[str, torch.Tensor]) -> float:
        return (bounds["upper"] - bounds["lower"]).mean().item()
