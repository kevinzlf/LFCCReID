#!/usr/bin/env python3
"""End-to-end checks for the geometric branch (torch required).

Runs on random tensors, so it validates the *implementation* rather than any
scientific claim: shapes, positive-definiteness, finite losses, gradient flow,
and the two properties the fusion rule depends on -- the Mahalanobis distance
must shrink when the covariance grows, and the reliability gate must switch the
geometry term off when r_i r_j < tau.

    python tests/test_iasg_branch.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.fusion import fuse_distances, mahalanobis, selective_mask  # noqa: E402
from iareid.intervals import IntervalHead  # noqa: E402
from iareid.posterior import LowRankGaussianHead  # noqa: E402
from iareid.reliability import ReliabilityHead  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILS.append(name)


def main() -> None:
    torch.manual_seed(0)
    G, B, D = 12, 8, 32

    head = LowRankGaussianHead(in_dim=D, num_functionals=G, rank=3)
    out = head(torch.randn(B, D))
    target = torch.randn(B, G)

    check("mu shape", out["mu"].shape == (B, G), str(out["mu"].shape))
    check("L shape", out["L"].shape == (B, G, 3), str(out["L"].shape))

    Sigma = head.regularise(head.covariance(out["L"], out["log_diag"]))
    check("covariance SPD", bool(torch.linalg.cholesky(Sigma).isfinite().all()))

    nll = head.nll_loss(out, target)
    pin = head.pinball_loss(out, target)
    check("nll finite", torch.isfinite(nll).item(), str(nll))
    check("pinball finite", torch.isfinite(pin).item(), str(pin))

    (nll + pin).backward()
    grads = [p.grad for p in head.parameters() if p.grad is not None]
    check("gradients flow", len(grads) > 0 and all(torch.isfinite(g).all() for g in grads))
    head.zero_grad(set_to_none=True)

    # interval head
    iv = IntervalHead(in_dim=D, num_functionals=G)
    bounds = iv(torch.randn(B, D), out["mu"].detach())
    check("bounds ordered", bool((bounds["lower"] <= out["mu"].detach()).all()
                                and (out["mu"].detach() <= bounds["upper"]).all()))
    il = iv.interval_loss(bounds, target)
    check("interval loss finite", torch.isfinite(il).item(), str(il))

    # Mahalanobis must decrease when the covariance grows
    mu_q = torch.zeros(1, G)
    mu_g = torch.ones(1, G)
    small = torch.eye(G).unsqueeze(0)
    big = torch.eye(G).unsqueeze(0) * 4.0
    d_small = mahalanobis(mu_q, small, mu_g, small).item()
    d_big = mahalanobis(mu_q, big, mu_g, big).item()
    check("distance shrinks with variance", d_big < d_small, f"{d_big:.3f} vs {d_small:.3f}")
    check("distance positive", d_small > 0)

    # reliability gate
    r = torch.tensor([0.9, 0.8, 0.1])
    gate = selective_mask(r, r, tau=0.5)
    check("gate shape", gate.shape == (3, 3), str(gate.shape))
    check("low-reliability pair rejected", not bool(gate[2, 2]) and bool(gate[0, 1]))

    d_vis = torch.rand(3, 3)
    d_geo = torch.rand(3, 3) * 10
    soft = fuse_distances(d_vis, d_geo, r, r, lam_g=1.0, tau=None)
    hard = fuse_distances(d_vis, d_geo, r, r, lam_g=1.0, tau=0.5)
    # hard abstention only ever removes the geometry term, so it can only
    # shorten the fused distance
    check("hard gate <= soft gate", bool((hard <= soft + 1e-6).all()))
    check("abstained pair equals appearance", torch.allclose(hard[2, 2], d_vis[2, 2]), str(hard[2, 2]))

    # reliability head behaves like a probability
    rel = ReliabilityHead(in_dim=5)
    p = rel(torch.randn(B, 5))
    check("reliability in [0,1]", bool(((p >= 0) & (p <= 1)).all()))
    err = torch.rand(B)
    lab = ReliabilityHead.target_from_error(err, torch.full_like(err, 0.5))
    check("bce finite", torch.isfinite(ReliabilityHead.bce_loss(p, lab)).item())
    check("ranking loss finite", torch.isfinite(ReliabilityHead.ranking_loss(p, err)).item())

    mono = LowRankGaussianHead.monotonicity_loss(torch.ones(4), torch.zeros(4))
    check("monotonicity penalises shrinkage", mono.item() > 0, str(mono.item()))

    print()
    if FAILS:
        print(f"{len(FAILS)} failure(s): {FAILS}")
        raise SystemExit(1)
    print("all branch checks passed")


if __name__ == "__main__":
    main()
