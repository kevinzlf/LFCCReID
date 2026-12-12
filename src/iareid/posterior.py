"""Calibrated posterior over anthropometric functionals.

q(g | x) = N(mu(x), Sigma(x)),  Sigma = L L^T + diag(exp(d)),  rank(L) = r <= 4.

The low-rank-plus-diagonal form is a deliberate compromise: the full covariance
has G(G+1)/2 free entries which cannot be calibrated from a few thousand
identities, while a diagonal-only covariance cannot express the correlation
between, e.g., chest and waist girth.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn


class LowRankGaussianHead(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_functionals: int = 12,
        rank: int = 4,
        hidden: int = 256,
        min_logvar: float = -8.0,
        max_logvar: float = 6.0,
    ):
        super().__init__()
        self.num_functionals = num_functionals
        self.rank = min(rank, num_functionals)
        self.min_logvar = min_logvar
        self.max_logvar = max_logvar

        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.mu = nn.Linear(hidden, num_functionals)
        self.low_rank = nn.Linear(hidden, num_functionals * self.rank)
        self.log_diag = nn.Linear(hidden, num_functionals)

        # Start from a small, well-conditioned covariance: identity noise means
        # the first Mahalanobis distances are not dominated by a random basis.
        nn.init.zeros_(self.low_rank.weight)
        nn.init.zeros_(self.low_rank.bias)

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.trunk(features)
        mu = self.mu(h)
        L = self.low_rank(h).view(-1, self.num_functionals, self.rank)
        log_diag = self.log_diag(h).clamp(self.min_logvar, self.max_logvar)
        return {"mu": mu, "L": L, "log_diag": log_diag}

    # ------------------------------------------------------------------ #
    # covariance helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def covariance(L: torch.Tensor, log_diag: torch.Tensor) -> torch.Tensor:
        """Sigma = L L^T + diag(exp(d));  returns [B, G, G]."""
        diag = torch.diag_embed(torch.exp(log_diag))
        return L @ L.transpose(-1, -2) + diag

    @staticmethod
    def shrink(Sigma: torch.Tensor, rho: float = 0.05) -> torch.Tensor:
        """Convex shrinkage towards an isotropic matrix (eq. 7 of the paper)."""
        G = Sigma.shape[-1]
        eye = torch.eye(G, device=Sigma.device, dtype=Sigma.dtype)
        trace = Sigma.diagonal(dim1=-2, dim2=-1).sum(-1).view(-1, 1, 1) / G
        return (1.0 - rho) * Sigma + rho * trace * eye

    @staticmethod
    def regularise(Sigma: torch.Tensor, jitter: float = 1e-6) -> torch.Tensor:
        """Add jitter and re-symmetrise; guards Cholesky against round-off."""
        eye = torch.eye(Sigma.shape[-1], device=Sigma.device, dtype=Sigma.dtype)
        Sigma = 0.5 * (Sigma + Sigma.transpose(-1, -2))
        return Sigma + jitter * eye

    # ------------------------------------------------------------------ #
    # losses
    # ------------------------------------------------------------------ #
    def nll_loss(self, out: Dict[str, torch.Tensor], target: torch.Tensor) -> torch.Tensor:
        """Gaussian negative log-likelihood (eq. 6)."""
        Sigma = self.regularise(self.covariance(out["L"], out["log_diag"]))
        diff = (target - out["mu"]).unsqueeze(-1)
        chol = torch.linalg.cholesky(Sigma)
        solved = torch.linalg.solve_triangular(chol, diff, upper=False)
        quad = (solved ** 2).sum(dim=(-2, -1))
        logdet = 2.0 * torch.log(chol.diagonal(dim1=-2, dim2=-1)).sum(-1)
        return 0.5 * (quad + logdet).mean()

    @staticmethod
    def quantile(z: float) -> float:
        """Standard normal quantile via erfinv, no scipy dependency."""
        return math.sqrt(2.0) * torch.erfinv(torch.tensor(2.0 * z - 1.0)).item()

    def pinball_loss(
        self,
        out: Dict[str, torch.Tensor],
        target: torch.Tensor,
        quantiles: Tuple[float, ...] = (0.05, 0.25, 0.75, 0.95),
    ) -> torch.Tensor:
        """Pinball loss on the *marginal* predictive distribution.

        This is what turns an NLL-trained variance into something with roughly
        nominal tail coverage; NLL alone under-covers under distribution shift.
        """
        total = target.new_zeros(())
        for q in quantiles:
            z = self.quantile(q)
            sigma = torch.exp(0.5 * out["log_diag"])
            pred = out["mu"] + z * sigma
            err = target - pred
            total = total + torch.maximum(q * err, (q - 1.0) * err).mean()
        return total / len(quantiles)

    @staticmethod
    def monotonicity_loss(
        trace_clean: torch.Tensor,
        trace_degraded: torch.Tensor,
        margin: float = 0.0,
    ) -> torch.Tensor:
        """Degrading the image must not shrink the posterior (H1 of the design).

        hinge( tr Sigma(clean) + margin - tr Sigma(degraded) ), averaged.
        """
        return torch.relu(trace_clean + margin - trace_degraded).mean()
