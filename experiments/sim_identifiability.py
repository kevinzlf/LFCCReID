#!/usr/bin/env python3
"""Analytic identifiability study.

Purpose: before PRCC/LTCC arrive, verify that the uncertainty machinery of the
paper actually behaves as claimed.  We replace the renderer with an explicit
observation model, keep everything else (functionals, posterior head, calibration
metrics, selective risk) identical to the real pipeline.

Observation model per image of identity i with functionals g_i in R^12:

    s_hat = g_i + b(garment) + eps,     eps ~ N(0, diag(sigma^2(condition)))

  * b(garment): loose clothing inflates the girth functionals (a *positive*,
    one-sided bias -- this is the asymmetry the paper argues a symmetric
    Gaussian cannot represent);
  * sigma^2: grows with garment looseness, occlusion and view obliquity; a side
    view is less informative about breadth; uncalibrated cameras add scale noise
    on the length functionals.

What this study can and cannot show
-----------------------------------
CAN: that the head recovers the correct conditional variance, that posterior
width increases monotonically as information is removed (H1), and that learned
uncertainty gives a better selective-risk curve than a matched random covariance
(H2).
CANNOT: any claim about real surveillance imagery.  This is a sanity study, not
the CVPR benchmark; the paper's synthetic benchmark still uses rendered bodies.

Usage
-----
python experiments/sim_identifiability.py --out results/sim/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.calibration import aurc, picp, spearman_sigma_error  # noqa: E402
from iareid.posterior import LowRankGaussianHead  # noqa: E402

G = 12
GIRTH = (1, 2, 3)          # chest, waist, hip: inflated by clothing
LENGTH = (4, 5, 6, 7, 8)   # torso and limb lengths: scale-sensitive


@dataclass
class SimConfig:
    n_identities: int = 24000
    obs_per_identity: int = 3
    seed: int = 0
    base_sigma: float = 0.25
    garment_bias: float = 0.9
    epochs: int = 60
    batch_size: int = 512
    lr: float = 3e-3
    rank: int = 4


# --------------------------------------------------------------------------- #
# data generating process
# --------------------------------------------------------------------------- #
def sample_functionals(n: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance functionals with within-body correlations.

    Height-like and girth-like blocks are correlated; this is what makes a
    diagonal-only covariance insufficient, as argued in the paper.
    """
    block = np.eye(G)
    for idx in GIRTH:
        for jdx in GIRTH:
            block[idx, jdx] = 0.75 if idx != jdx else 1.0
    for idx in LENGTH:
        for jdx in LENGTH:
            block[idx, jdx] = 0.6 if idx != jdx else 1.0
    chol = np.linalg.cholesky(block + 1e-6 * np.eye(G))
    return rng.standard_normal((n, G)) @ chol.T


def observe(g: np.ndarray, garment: int, view: int, occ: float, calibrated: bool,
            cfg: SimConfig, rng: np.random.Generator):
    """Return (s_hat, condition features) for one image.

    garment: 0 tight, 1 medium, 2 loose.  view: 0 front, 1 oblique, 2 side.
    """
    garment_level = (0.0, 0.5, 1.0)[garment]
    view_factor = (1.0, 1.15, 1.40)[view]

    bias = np.zeros(G)
    bias[list(GIRTH)] = cfg.garment_bias * garment_level

    sigma = np.full(G, cfg.base_sigma)
    sigma[list(GIRTH)] *= 1.0 + 0.9 * garment_level
    sigma *= view_factor
    sigma *= 1.0 + 1.5 * occ
    if not calibrated:
        sigma[list(LENGTH)] *= 1.35

    s_hat = g + bias + rng.normal(0.0, 1.0, G) * sigma

    azimuth = (0.0, 0.7, 1.57)[view]
    feats = np.concatenate([
        s_hat,
        [garment_level, occ, np.sin(azimuth), np.cos(azimuth),
         float(calibrated), 1.0 - occ, float(view)],
    ])
    return s_hat, feats


def build(config: SimConfig):
    rng = np.random.default_rng(config.seed)
    g = sample_functionals(config.n_identities, rng)

    feats, targets, cells, ids = [], [], [], []
    for i in range(config.n_identities):
        for _ in range(config.obs_per_identity):
            garment = int(rng.integers(0, 3))
            view = int(rng.integers(0, 3))
            occ = float(rng.choice([0.0, 0.2, 0.4]))
            calibrated = bool(rng.integers(0, 2))
            _, f = observe(g[i], garment, view, occ, calibrated, config, rng)
            feats.append(f)
            targets.append(g[i])
            cells.append((garment, view, occ, int(calibrated)))
            ids.append(i)

    return (np.stack(feats).astype(np.float32), np.stack(targets).astype(np.float32),
            np.array(cells), np.array(ids), g)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def coverage_curve(mu, sigma, target, levels=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95)):
    from torch.distributions import Normal

    out = []
    for lv in levels:
        z = float(Normal(0, 1).icdf(torch.tensor((1 + lv) / 2)))
        out.append((lv, picp(mu - z * sigma, mu + z * sigma, target)))
    return out


def evaluation_report(mu, sigma, target, cells, ids, cfg: SimConfig) -> dict:
    err = np.abs(mu - target)
    sample_err = err.mean(1)
    sample_sigma = sigma.mean(1)

    coverage = coverage_curve(mu, sigma, target)
    ece = float(np.mean([abs(emp - nom) for nom, emp in coverage]))

    by_garment = {}
    for glevel, name in enumerate(("tight", "medium", "loose")):
        m = cells[:, 0] == glevel
        by_garment[name] = {
            "trace": float((sigma[m] ** 2).sum(1).mean()),
            "picp90": float(picp(mu[m] - 1.6449 * sigma[m], mu[m] + 1.6449 * sigma[m], target[m])),
            "mae": float(err[m].mean()),
        }
    by_occ = {}
    for level in (0.0, 0.2, 0.4):
        m = np.isclose(cells[:, 2], level)
        by_occ[f"{level:.1f}"] = {
            "trace": float((sigma[m] ** 2).sum(1).mean()),
            "mae": float(err[m].mean()),
        }

    h1_garment = all(by_garment[a]["trace"] < by_garment[b]["trace"]
                     for a, b in (("tight", "medium"), ("medium", "loose")))
    h1_occlusion = all(by_occ[a]["trace"] < by_occ[b]["trace"]
                       for a, b in (("0.0", "0.2"), ("0.2", "0.4")))

    return {
        "picp90": float(picp(mu - 1.6449 * sigma, mu + 1.6449 * sigma, target)),
        "mpiw90": float((mu + 1.6449 * sigma - (mu - 1.6449 * sigma)).mean()),
        "ece": ece,
        "coverage_curve": coverage,
        "spearman": float(spearman_sigma_error(sample_sigma, sample_err)),
        "aurc": float(aurc(-sample_sigma, sample_err)),
        "mae": float(err.mean()),
        "by_garment": by_garment,
        "by_occlusion": by_occ,
        "H1_garment_monotone": bool(h1_garment),
        "H1_occlusion_monotone": bool(h1_occlusion),
    }


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def train_head(X, Y, cfg: SimConfig, seed: int = 0):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LowRankGaussianHead(in_dim=X.shape[1], num_functionals=G, rank=cfg.rank).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    Xt, Yt = torch.as_tensor(X, device=device), torch.as_tensor(Y, device=device)

    n = Xt.shape[0]
    for epoch in range(cfg.epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, cfg.batch_size):
            idx = perm[start:start + cfg.batch_size]
            out = model(Xt[idx])
            loss = model.nll_loss(out, Yt[idx]) + model.pinball_loss(out, Yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
    return model


@torch.no_grad()
def predict(model, X, batch: int = 4096):
    device = next(model.parameters()).device
    mus, sigmas = [], []
    Xt = torch.as_tensor(X, device=device)
    for start in range(0, Xt.shape[0], batch):
        out = model(Xt[start:start + batch])
        Sigma = model.regularise(model.covariance(out["L"], out["log_diag"]))
        mus.append(out["mu"].cpu().numpy())
        sigmas.append(Sigma.diagonal(dim1=-2, dim2=-1).sqrt().cpu().numpy())
    return np.concatenate(mus), np.concatenate(sigmas)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/sim/summary.json")
    ap.add_argument("--identities", type=int, default=24000)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = SimConfig(n_identities=args.identities, epochs=args.epochs, seed=args.seed)
    X, Y, cells, ids, _ = build(cfg)

    # split by identity so no observation of a test identity is ever seen
    rng = np.random.default_rng(cfg.seed)
    uniq = np.unique(ids)
    rng.shuffle(uniq)
    cut = int(0.7 * len(uniq))
    train_ids, test_ids = set(uniq[:cut].tolist()), set(uniq[cut:].tolist())
    tr = np.array([i in train_ids for i in ids])
    te = ~tr

    print(f"train obs {tr.sum()}, test obs {te.sum()}, dims {X.shape[1]}")
    model = train_head(X[tr], Y[tr], cfg, seed=cfg.seed)
    mu, sigma = predict(model, X[te])

    report = evaluation_report(mu, sigma, Y[te], cells[te], ids[te], cfg)

    # control 1: deterministic, no uncertainty (plain teacher estimate)
    s_hat = X[te][:, :G]
    det_err = np.abs(s_hat - Y[te])
    report["deterministic"] = {"mae": float(det_err.mean())}

    # control 2: matched random covariance (H2)
    perm = np.random.default_rng(1).permutation(len(sigma))
    sigma_rand = sigma[perm]
    err = np.abs(mu - Y[te])
    report["random_cov"] = {
        "picp90": float(picp(mu - 1.6449 * sigma_rand, mu + 1.6449 * sigma_rand, Y[te])),
        "aurc": float(aurc(-sigma_rand.mean(1), err.mean(1))),
        "spearman": float(spearman_sigma_error(sigma_rand.mean(1), err.mean(1))),
    }
    report["H2_aurc_gain_relative"] = float(
        (report["random_cov"]["aurc"] - report["aurc"]) / max(report["random_cov"]["aurc"], 1e-9)
    )

    report["config"] = asdict(cfg)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
