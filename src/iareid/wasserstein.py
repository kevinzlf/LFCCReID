"""Wasserstein-2 geometry between per-image shape posteriors.

The matching term used in the paper should compare two *distributions*, not two
point estimates with an ad-hoc covariance penalty.  For Gaussians the 2-Wasserstein
distance has a closed form:

    W2^2(N1, N2) = ||mu1 - mu2||^2
                 + tr(S1 + S2 - 2 (S1^{1/2} S2 S1^{1/2})^{1/2})

The trace term is computed through an eigendecomposition of the symmetric
P*S2*P where P = S1^{1/2}, which avoids forming matrix square roots twice and is
numerically stable for the low-rank + diagonal covariances we predict.

Two useful facts, both used in the tests:
  * if S1 == S2, then W2^2 = ||mu1 - mu2||^2 (the geometry term becomes a plain
    squared Euclidean distance, so a confident pair is compared on means alone);
  * the Mahalanobis term used previously is *not* a metric in this sense: it is
    not symmetric in the covariates and rewards large covariance without bound.
"""

from __future__ import annotations

import torch


def _sqrt_psd(Sigma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Symmetric PSD square root via eigh."""
    Sigma = 0.5 * (Sigma + Sigma.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(Sigma)
    evals = evals.clamp_min(eps)
    return (evecs * evals.sqrt().unsqueeze(-2)) @ evecs.transpose(-1, -2)


def w2_squared(
    mu1: torch.Tensor,
    Sigma1: torch.Tensor,
    mu2: torch.Tensor,
    Sigma2: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Batched W2^2 between Gaussians with matching batch dimension.

    mu: [B, G]; Sigma: [B, G, G]; returns [B].
    """
    if mu1.shape != mu2.shape:
        raise ValueError("mu1 and mu2 must have the same shape")
    mean_term = ((mu1 - mu2) ** 2).sum(-1)

    P = _sqrt_psd(Sigma1, eps)                      # S1^{1/2}
    M = P @ Sigma2 @ P
    M = 0.5 * (M + M.transpose(-1, -2))
    evals = torch.linalg.eigvalsh(M).clamp_min(0.0)
    trace_term = evals.sqrt().sum(-1)

    tr1 = Sigma1.diagonal(dim1=-2, dim2=-1).sum(-1)
    tr2 = Sigma2.diagonal(dim1=-2, dim2=-1).sum(-1)
    return (mean_term + tr1 + tr2 - 2.0 * trace_term).clamp_min(0.0)


def w2_pairwise(
    mu1: torch.Tensor,
    Sigma1: torch.Tensor,
    mu2: torch.Tensor,
    Sigma2: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Pairwise W2^2 between two sets of Gaussians: [N, M]."""
    N, G = mu1.shape[0], mu1.shape[1]
    M = mu2.shape[0]
    mu1_e = mu1.unsqueeze(1).expand(N, M, G).reshape(N * M, G)
    mu2_e = mu2.unsqueeze(0).expand(N, M, G).reshape(N * M, G)
    S1_e = Sigma1.unsqueeze(1).expand(N, M, G, G).reshape(N * M, G, G)
    S2_e = Sigma2.unsqueeze(0).expand(N, M, G, G).reshape(N * M, G, G)
    return w2_squared(mu1_e, S1_e, mu2_e, S2_e, eps).reshape(N, M)


def pairwise_w2_naive(
    mu1: torch.Tensor,
    Sigma1: torch.Tensor,
    mu2: torch.Tensor,
    Sigma2: torch.Tensor,
) -> torch.Tensor:
    """Reference implementation for tests: loops over pairs, sqrt both sides."""
    N, M = mu1.shape[0], mu2.shape[0]
    out = torch.zeros(N, M, dtype=mu1.dtype, device=mu1.device)
    for i in range(N):
        A = _sqrt_psd(Sigma1[i:i + 1])[0]
        for j in range(M):
            B = _sqrt_psd(Sigma2[j:j + 1])[0]
            inner = _sqrt_psd(A @ Sigma2[j] @ A)[0]
            out[i, j] = ((mu1[i] - mu2[j]) ** 2).sum() + torch.trace(Sigma1[i]) \
                + torch.trace(Sigma2[j]) - 2.0 * torch.trace(inner)
    return out.clamp_min(0.0)


def orthogonal_penalty(L: torch.Tensor) -> torch.Tensor:
    """Push the low-rank factor towards orthonormal columns.

    Gives the "identifiable directions vs clothing-contaminated directions"
    separation a concrete parameterisation: orthonormal columns keep the learned
    subspace from collapsing onto the dominant (pose/garment) variance.
    """
    G, r = L.shape[-2], L.shape[-1]
    gram = L.transpose(-1, -2) @ L                      # [B, r, r]
    eye = torch.eye(r, dtype=L.dtype, device=L.device)
    return ((gram - eye) ** 2).sum(dim=(-2, -1)).mean()
