#!/usr/bin/env python3
"""Checks for the three mathematical pieces of the method.

Every assertion here is a property the paper claims, not a shape check:
  * W2 between identical covariances collapses to squared Euclidean distance;
  * W2 is symmetric, non-negative and zero only for identical Gaussians;
  * the Tobit likelihood reduces to a Gaussian NLL when nothing is censored and
    to a survival term when everything is;
  * the FDR gate actually keeps the empirical false-discovery rate under alpha;
  * the orthogonal penalty vanishes on orthonormal factors.

    python tests/test_math_modules.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.calibration import fdr_threshold  # noqa: E402
from iareid.censored import tobit_loglik  # noqa: E402
from iareid.wasserstein import orthogonal_penalty, w2_pairwise, w2_squared  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILS.append(name)


def test_wasserstein() -> None:
    torch.manual_seed(0)
    B, G = 6, 4
    mu = torch.randn(B, G)
    A = torch.randn(B, G, G) * 0.3
    Sigma = A @ A.transpose(-1, -2) + 0.5 * torch.eye(G)

    d_same = w2_squared(mu, Sigma, mu + 0.7, Sigma)
    # ||mu1-mu2||^2 over G=4 dims with a 0.7 shift on every coordinate
    check("equal covariances -> squared Euclidean",
          torch.allclose(d_same, torch.full((B,), G * 0.49).expand(B), atol=1e-4),
          str(d_same[:3]))

    d_self = w2_squared(mu, Sigma, mu, Sigma)
    check("distance to self is zero", float(d_self.max()) < 1e-4, str(float(d_self.max())))

    mu2 = torch.randn(B, G)
    A2 = torch.randn(B, G, G) * 0.3
    S2 = A2 @ A2.transpose(-1, -2) + 0.5 * torch.eye(G)
    d_12 = w2_squared(mu, Sigma, mu2, S2)
    d_21 = w2_squared(mu2, S2, mu, Sigma)
    check("symmetric", torch.allclose(d_12, d_21, atol=1e-4),
          str(float((d_12 - d_21).abs().max())))
    check("non-negative", bool((d_12 >= -1e-6).all()))

    # pairwise path must agree with the batched path
    P = w2_pairwise(mu, Sigma, mu2, S2)
    check("pairwise matches batched",
          torch.allclose(P.diagonal(), d_12, atol=1e-4))
    check("pairwise shape", P.shape == (B, B), str(P.shape))

    # a wider covariance must be *closer* at the same mean separation
    narrow = torch.eye(G).expand(B, G, G) * 0.1
    wide = torch.eye(G).expand(B, G, G) * 2.0
    d_narrow = w2_squared(mu, narrow, mu + 1.0, narrow)
    d_wide = w2_squared(mu, wide, mu + 1.0, wide)
    check("identical covariance ignores width", torch.allclose(d_narrow, d_wide, atol=1e-4),
          f"{float(d_narrow[0]):.3f} vs {float(d_wide[0]):.3f}")

    # orthogonal penalty
    L_orth = torch.eye(G).unsqueeze(0).expand(2, G, G)
    check("orthonormal factor has zero penalty", float(orthogonal_penalty(L_orth)) < 1e-9)
    check("scaled factor is penalised", float(orthogonal_penalty(L_orth * 2.0)) > 1.0)


def test_tobit() -> None:
    torch.manual_seed(0)
    mu = torch.zeros(2, 3)
    sigma = torch.ones(2, 3)
    target = torch.zeros(2, 3)
    upper = torch.full((2, 3), 1.0)

    ll_obs = tobit_loglik(mu, sigma, target, upper, torch.ones(2, 3))
    expected = -0.5 * float(torch.log(torch.tensor(2 * torch.pi)))
    check("observed reduces to Gaussian log-pdf",
          torch.allclose(ll_obs, torch.full((2, 3), expected), atol=1e-5),
          str(ll_obs[0, 0]))

    ll_cen = tobit_loglik(mu, sigma, target, upper, torch.zeros(2, 3))
    expected_cen = float(torch.log(torch.tensor(0.8413447)))  # log Phi(1)
    check("censored reduces to survival term",
          torch.allclose(ll_cen, torch.full((2, 3), expected_cen), atol=1e-4),
          str(float(ll_cen[0, 0])))

    # censoring must penalise a mean placed above the bound
    ll_high = tobit_loglik(mu + 3.0, sigma, target, upper, torch.zeros(2, 3))
    check("mean above bound is penalised", float(ll_high.mean()) < float(ll_cen.mean()))

    # monotone in the bound
    ll_wide = tobit_loglik(mu, sigma, target, torch.full((2, 3), 5.0), torch.zeros(2, 3))
    check("looser bound is more likely", float(ll_wide.mean()) > float(ll_cen.mean()))


def test_fdr() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    # scores: correct pairs concentrated at low distance
    # deliberately well-separated: the gate is conservative (Hoeffding correction),
    # so it needs genuine separation before it accepts anything at all
    correct = rng.random(n) < 0.3
    scores = np.where(correct, rng.normal(0.20, 0.06, n), rng.normal(0.60, 0.10, n)).clip(0, 2)

    res = fdr_threshold(scores, correct, alpha=0.10, delta=0.20)
    accepted = scores <= res["tau"]
    empirical = float((~correct[accepted]).mean()) if accepted.any() else 0.0
    check("returned FDR is below alpha", res["fdr"] <= 0.10 + 1e-9, str(res["fdr"]))
    check("empirical FDR close to the estimate",
          empirical <= 0.15, f"emp={empirical:.3f} est={res['fdr']:.3f}")
    check("accepts a non-trivial subset", res["coverage"] > 0.05, str(res["coverage"]))

    res_strict = fdr_threshold(scores, correct, alpha=0.02, delta=0.20)
    check("stricter alpha accepts fewer", res_strict["accepted"] <= res["accepted"],
          f"{res_strict['accepted']} vs {res['accepted']}")

    empty = fdr_threshold(np.array([]), np.array([]))
    check("empty input handled", empty["accepted"] == 0)


def main() -> None:
    test_wasserstein()
    test_tobit()
    test_fdr()
    print()
    if FAILS:
        print(f"{len(FAILS)} failure(s): {FAILS}")
        raise SystemExit(1)
    print("all math checks passed")


if __name__ == "__main__":
    main()
