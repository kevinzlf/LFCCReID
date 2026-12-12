"""Training entry point.

The geometry teacher is frozen and supplied as precomputed tensors (see
``tools/cache_teacher.py``): per image we store the SMPL shape ``beta`` and a
small visibility/azimuth vector.  Freezing is what lets us attribute any gain
to the uncertainty machinery rather than to a bigger 3D network.

Example
-------
python -m iareid.train --config configs/prcc.yaml --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
def build_backbone(name: str = "resnet50", pretrained: bool = True) -> nn.Module:
    import torchvision

    if name != "resnet50":
        raise ValueError(f"unsupported backbone for the skeleton: {name}")
    weights = torchvision.models.ResNet50_Weights.DEFAULT if pretrained else None
    model = torchvision.models.resnet50(weights=weights)
    model.fc = nn.Identity()  # 2048-d pooled descriptor
    return model


class IASGModel(nn.Module):
    """Backbone + geometric posterior + interval + reliability heads."""

    def __init__(self, num_classes: int, num_functionals: int = 12, dim: int = 2048):
        super().__init__()
        from .functionals import AnthropometricFunctionals
        from .intervals import IntervalHead
        from .posterior import LowRankGaussianHead
        from .reliability import ReliabilityHead

        self.backbone = build_backbone()
        self.bottleneck = nn.BatchNorm1d(dim)
        self.bottleneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(dim, num_classes, bias=False)

        # geometry heads see [pooled feature, teacher beta, teacher meta]
        geo_in = dim + 10 + 4
        self.posterior = LowRankGaussianHead(geo_in, num_functionals)
        self.intervals = IntervalHead(dim + 10, num_functionals)
        self.reliability = ReliabilityHead(in_dim=5)

    def forward(self, images: torch.Tensor, beta: torch.Tensor, meta: torch.Tensor):
        pooled = self.backbone(images)
        feat = self.bottleneck(pooled)
        logits = self.classifier(feat)

        geo_feat = torch.cat([pooled, beta, meta], dim=-1)
        post = self.posterior(geo_feat)
        bounds = self.intervals(torch.cat([pooled, beta], dim=-1), post["mu"])

        sigma = self.posterior.regularise(self.posterior.covariance(post["L"], post["log_diag"]))
        trace = sigma.diagonal(dim1=-2, dim2=-1).sum(-1)
        width = (bounds["upper"] - bounds["lower"]).mean(-1)
        rel_in = torch.stack([trace.sqrt(), width, meta[:, 0], meta[:, 1], meta[:, 2]], dim=-1)
        r = self.reliability(rel_in)
        return {"feat": feat, "logits": logits, "post": post, "bounds": bounds,
                "sigma": sigma, "reliability": r}


# --------------------------------------------------------------------------- #
# losses
# --------------------------------------------------------------------------- #
def batch_hard_triplet(feat: torch.Tensor, pids: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    dist = torch.cdist(feat, feat, p=2)
    same = pids.unsqueeze(0) == pids.unsqueeze(1)
    eye = torch.eye(len(pids), dtype=torch.bool, device=feat.device)
    pos = dist.masked_fill(~same | eye, float("-inf")).max(dim=1).values
    neg = dist.masked_fill(same, float("inf")).min(dim=1).values
    return F.relu(pos - neg + margin).mean()


@dataclass
class LossWeights:
    id: float = 1.0
    triplet: float = 1.0
    nll: float = 0.5
    pinball: float = 0.5
    interval: float = 0.5
    monotonic: float = 0.2
    rank: float = 0.1


# --------------------------------------------------------------------------- #
# training loop
# --------------------------------------------------------------------------- #
def train_one_epoch(model, loader, optimiser, weights: LossWeights, device, epoch: int,
                    geo_start: int = 10, monitor=None) -> Dict[str, float]:
    model.train()
    running: Dict[str, float] = {}
    for step, batch in enumerate(loader):
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = model(batch["image"], batch["beta"], batch["meta"])

        id_loss = F.cross_entropy(out["logits"], batch["pid"])
        tri_loss = batch_hard_triplet(out["feat"], batch["pid"])
        total = weights.id * id_loss + weights.triplet * tri_loss

        parts = {"id": id_loss.item(), "triplet": tri_loss.item()}
        if epoch >= geo_start and "g" in batch:
            g = batch["g"]
            nll = model.posterior.nll_loss(out["post"], g)
            pin = model.posterior.pinball_loss(out["post"], g)
            itv = model.intervals.interval_loss(out["bounds"], g)
            error = (out["post"]["mu"] - g).abs().mean(-1)
            label = (error <= batch.get("tolerance", torch.full_like(error, 0.1))).float()
            bce = model.reliability.bce_loss(out["reliability"], label)
            rnk = model.reliability.ranking_loss(out["reliability"], error)
            geo = (weights.nll * nll + weights.pinball * pin + weights.interval * itv
                   + weights.rank * (bce + rnk))
            if "trace_degraded" in batch:
                geo = geo + weights.monotonic * model.posterior.monotonicity_loss(
                    out["sigma"].diagonal(dim1=-2, dim2=-1).sum(-1),
                    batch["trace_degraded"])
            total = total + geo
            parts.update({"nll": nll.item(), "pinball": pin.item(),
                          "interval": itv.item(), "bce": bce.item()})

        optimiser.zero_grad(set_to_none=True)
        total.backward()
        optimiser.step()

        for k, v in parts.items():
            running[k] = running.get(k, 0.0) + v
        if monitor is not None:
            monitor(epoch, step, parts)

    return {k: v / max(1, len(loader)) for k, v in running.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--out", default="runs")
    args = parser.parse_args()

    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text())
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset construction is dataset-specific; see iareid/data.py and
    # tools/build_index.py.  The skeleton deliberately stops short of shipping
    # a loader that silently mis-parses a user's re-zipped copy.
    raise SystemExit(
        "Skeleton only: wire your indexed dataset (see iareid/data.py) into "
        f"train_one_epoch with these settings: {json.dumps(cfg, indent=2)}"
    )


if __name__ == "__main__":
    main()
