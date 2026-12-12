"""Reliability-aware geometric matching.

d(i, j) = d_vis(i, j) + lambda_g * r_i * r_j * d_geo(i, j)
with the geometry term optionally dropped entirely when r_i r_j < tau.
"""

from __future__ import annotations

from typing import Optional

import torch


def mahalanobis(
    mu1: torch.Tensor,
    Sigma1: torch.Tensor,
    mu2: torch.Tensor,
    Sigma2: torch.Tensor,
    lam: float = 1e-3,
) -> torch.Tensor:
    """Pairwise Mahalanobis distance between two batches of Gaussians.

    mu1: [N, G], Sigma1: [N, G, G]; mu2/Sigma2: [M, G], [M, G, G]
    returns [N, M] where D[i, j] = (mu1_i - mu2_j)^T (S1_i + S2_j + lam I)^-1 (...)
    """
    if mu1.dim() != 2 or mu2.dim() != 2:
        raise ValueError("mus must be [N, G]")
    G = mu1.shape[-1]
    eye = torch.eye(G, device=mu1.device, dtype=mu1.dtype)

    N, M = mu1.shape[0], mu2.shape[0]
    S = Sigma1.unsqueeze(1) + Sigma2.unsqueeze(0) + lam * eye      # [N, M, G, G]
    diff = mu1.unsqueeze(1) - mu2.unsqueeze(0)                     # [N, M, G]
    # Solve S x = diff^T via Cholesky; fall back to a jittered solve when needed.
    S = 0.5 * (S + S.transpose(-1, -2))
    try:
        L = torch.linalg.cholesky(S)
        y = torch.linalg.solve_triangular(L, diff.unsqueeze(-1), upper=False)
        quad = (y ** 2).sum(dim=(-2, -1))
    except RuntimeError:  # pragma: no cover - numerical fallback
        sol = torch.linalg.solve(S + 1e-4 * eye, diff.unsqueeze(-1))
        quad = (diff.unsqueeze(-1) * sol).sum(dim=(-2, -1))
    return quad.clamp_min(0.0).reshape(N, M)


def fuse_distances(
    d_vis: torch.Tensor,
    d_geo: torch.Tensor,
    r_query: torch.Tensor,
    r_gallery: torch.Tensor,
    lam_g: float = 0.5,
    tau: Optional[float] = None,
    geo_scale: float = 1.0,
) -> torch.Tensor:
    """Fuse appearance and geometry, with optional hard abstention.

    tau=None   -> soft product gate (eq. 12)
    tau=float  -> hard rule: drop geometry where r_i r_j < tau (eq. 13)
    geo_scale normalises d_geo to the same order of magnitude as d_vis; it must
    be estimated on the calibration split, never on test.
    """
    gate = r_query.unsqueeze(1) * r_gallery.unsqueeze(0)
    geo = (geo_scale * d_geo) * gate
    if tau is not None:
        geo = torch.where(gate >= tau, geo, torch.zeros_like(geo))
    return d_vis + lam_g * geo


def selective_mask(r_query: torch.Tensor, r_gallery: torch.Tensor, tau: float) -> torch.Tensor:
    """Boolean [N, M] mask of pairs for which geometry is admissible."""
    return (r_query.unsqueeze(1) * r_gallery.unsqueeze(0)) >= tau


def coverage_at_threshold(r: torch.Tensor, tau: float) -> float:
    """Fraction of queries whose geometry would be used at this threshold."""
    return float((r >= tau).float().mean())
