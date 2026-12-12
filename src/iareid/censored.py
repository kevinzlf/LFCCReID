"""Censored (Tobit) likelihood for garment-limited body measurements.

When clothing is loose, the image does not observe a body girth: it observes an
upper limit.  The measurement is *censored from above*, so a Gaussian likelihood
on the interval midpoint is statistically wrong and the interval head's hinge
loss is only a surrogate.

The correct likelihood for one functional is

    delta = 1 (tight clothing, value observed):
        log p = log N(g; mu, sigma)
    delta = 0 (loose clothing, only g <= U observed):
        log p = log Phi((U - mu) / sigma)

which is the standard upper-censored Tobit model.  Training on this likelihood
gives the posterior the right shape for free: as the garment widens, only the
survival term remains, and the density is pushed towards smaller values rather
than being centred on the garment surface.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

LOG_2PI = float(torch.log(torch.tensor(2.0 * torch.pi)))


def tobit_loglik(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    target: torch.Tensor,
    upper: torch.Tensor,
    observed: torch.Tensor,
) -> torch.Tensor:
    """Per-element log-likelihood.

    mu, sigma, target, upper: [B, G];  observed: [B, G] in {0, 1}.
    """
    sigma = sigma.clamp_min(1e-6)
    z_obs = (target - mu) / sigma
    log_pdf = -0.5 * z_obs ** 2 - torch.log(sigma) - 0.5 * LOG_2PI
    z_cen = (upper - mu) / sigma
    log_sf = torch.special.log_ndtr(z_cen)      # log Phi(z)
    return observed * log_pdf + (1.0 - observed) * log_sf


def tobit_loss(
    out: Dict[str, torch.Tensor],
    bounds: Dict[str, torch.Tensor],
    target: torch.Tensor,
    observed: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Negative censored log-likelihood, optionally weighted per functional.

    ``observed`` should be 1 where the garment is tight enough that the body
    boundary is the measurement, 0 where only the garment surface is visible.
    """
    sigma = torch.exp(0.5 * out["log_diag"])
    ll = tobit_loglik(out["mu"], sigma, target, bounds["upper"], observed)
    if weight is not None:
        ll = ll * weight
    return -ll.mean()


def observation_mask(
    garment_level: torch.Tensor, threshold: float = 0.5
) -> torch.Tensor:
    """Convenience: tight garments (level < threshold) count as observed."""
    return (garment_level <= threshold).float()


@torch.no_grad()
def censored_coverage(
    mu: torch.Tensor, sigma: torch.Tensor, upper: torch.Tensor, observed: torch.Tensor,
    alpha: float = 0.1,
) -> float:
    """Fraction of censored entries that respect the upper bound at 1-alpha.

    For censored entries we cannot check coverage of the true value; we can check
    that the model's (1-alpha) quantile does not exceed the physical bound, which
    is the property the matching step actually relies on.
    """
    from torch.distributions import Normal

    z = float(Normal(0, 1).icdf(torch.tensor(1 - alpha)))
    pred_hi = mu + z * sigma
    ok = (pred_hi <= upper + 1e-6).float()
    cen = (1.0 - observed)
    denom = cen.sum().clamp_min(1.0)
    return float((ok * cen).sum() / denom)
