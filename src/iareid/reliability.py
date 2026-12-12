"""Reliability head r(x) in [0, 1] and its training objectives."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReliabilityHead(nn.Module):
    """Predicts whether the geometric evidence of an image is admissible.

    Inputs (all normalised before the MLP):
      * tr(Sigma)^(1/2)      -- how tight the posterior is
      * ||U - L||            -- how tight the garment-induced interval is
      * visible-area ratio,   estimated viewing azimuth,
      * garment-tightness classifier score.
    """

    def __init__(self, in_dim: int = 5, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.mlp(feats)).squeeze(-1)

    # ------------------------------------------------------------------ #
    @staticmethod
    def target_from_error(error: torch.Tensor, tolerance: torch.Tensor) -> torch.Tensor:
        """Binary admissibility label: 1 if the functional error is within tolerance."""
        return (error <= tolerance).float()

    @staticmethod
    def bce_loss(r: torch.Tensor, label: torch.Tensor, pos_weight: float = 1.0) -> torch.Tensor:
        weight = torch.as_tensor(pos_weight, device=r.device, dtype=r.dtype)
        return F.binary_cross_entropy(r.clamp(1e-6, 1 - 1e-6), label, weight=weight)

    @staticmethod
    def ranking_loss(r: torch.Tensor, error: torch.Tensor, margin: float = 0.1) -> torch.Tensor:
        """Larger functional error must receive smaller r.

        Pairwise hinge over all (i, j) with error_i > error_j, restricted to a
        random subset to keep the cost linear in batch size.
        """
        if r.numel() < 2:
            return r.new_zeros(())
        diff = error.unsqueeze(1) - error.unsqueeze(0)          # [B, B]
        r_diff = r.unsqueeze(1) - r.unsqueeze(0)                # r_i - r_j
        valid = diff > diff.abs().mean()                        # only clearly worse pairs
        if not valid.any():
            return r.new_zeros(())
        return torch.relu(margin + r_diff[valid]).mean()
