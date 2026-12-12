#!/usr/bin/env python3
"""Appearance-only PRCC baseline.

Why this exists: before the geometric branch can say anything about PRCC, we need
(a) the data pipeline to be verified on the real archive, and (b) the two
baselines the paper argues against -- a plain RGB backbone (CAL-style) and a
silhouette-only descriptor.  Both run without any 3D teacher, so they are the
experiments that can be started before the SMPL/HMR weights are available.

This script trains ResNet-50 + BNNeck with an ID loss and a batch-hard triplet
loss, then evaluates the SC and CC protocols of PRCC and dumps embeddings so
that later fusion experiments can reuse them without retraining.

Example
-------
python experiments/train_prcc_appearance.py --root ~/datasets/reid/raws/PRCC \
    --epochs 60 --gpu 1 --out results/appearance
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.data import (  # noqa: E402
    index_ltcc_split,
    index_prcc,
    ltcc_official_protocol,
    prcc_protocol,
)
from iareid.metrics import eval_distance_matrix  # noqa: E402


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_train_split(root, dataset: str):
    """Training split for any supported benchmark."""
    if dataset == "ltcc":
        return index_ltcc_split(str(root), "train")
    if dataset == "deepchange":
        # flat bbox crops + `train-set-bbox.txt` of the form `<name>,<pid>`
        import re
        from iareid.data import Sample
        root_p = Path(root).expanduser()
        d = root_p / "train-set"
        pat = re.compile(r"^p(\d+)_c(\d+)_")
        samples = []
        for line in (root_p / "train-set-bbox.txt").read_text().splitlines():
            name = line.strip().split(",")[0]
            # the second column is a TRACK id (thousands of values, ranges into the
            # 7000s), not an identity; the identity is the pXXXX prefix of the file
            m = pat.match(name)
            if not m:
                continue
            samples.append(Sample(path=str(d / name), pid=int(m.group(1)),
                                  cam=int(m.group(2)), cloth=0))
        stats = {"split": "train", "images": len(samples),
                 "identities": len({x.pid for x in samples}), "unparsed": 0}
        print(f"[deepchange/train] {stats}")
        return samples, stats
    return index_prcc(str(root), "train")


def get_protocol(root, dataset: str, setting: str):
    """(query, gallery) for one evaluation setting."""
    if dataset == "ltcc":
        return ltcc_official_protocol(str(root), verbose=False)[setting]
    return prcc_protocol(str(root), setting=setting, verbose=False)


class PRCCImages(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        with Image.open(s.path) as im:
            img = im.convert("RGB")
            img = self.transform(img)
        return img, s.pid, s.cam


def build_transforms(height: int = 256, width: int = 128):
    import torchvision.transforms as T

    train_tf = T.Compose([
        T.Resize((height + 32, width + 32)),
        T.RandomCrop((height, width)),
        T.RandomHorizontalFlip(),
        T.Pad(10),
        T.RandomCrop((height, width)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        T.RandomErasing(p=0.5, value="random"),
    ])
    test_tf = T.Compose([
        T.Resize((height, width)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, test_tf


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class ReIDNet(nn.Module):
    def __init__(self, num_classes: int, dim: int = 2048, pretrained: str | None = None):
        super().__init__()
        import torchvision

        model = torchvision.models.resnet50(weights=None)
        if pretrained:
            state = torch.load(pretrained, map_location="cpu")
            missing, unexpected = model.load_state_dict(state, strict=False)
            print(f"loaded pretrained: {len(missing)} missing, {len(unexpected)} unexpected")
        model.fc = nn.Identity()
        self.backbone = model
        self.bnneck = nn.BatchNorm1d(dim)
        self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(dim, num_classes, bias=False)

    def forward(self, x):
        feat = self.bnneck(self.backbone(x))
        return feat, self.classifier(feat)


def batch_hard_triplet(feat, pids, margin=0.3):
    dist = torch.cdist(feat, feat, p=2)
    same = pids.unsqueeze(0) == pids.unsqueeze(1)
    eye = torch.eye(len(pids), dtype=torch.bool, device=feat.device)
    pos = dist.masked_fill(~same | eye, float("-inf")).max(1).values
    neg = dist.masked_fill(same, float("inf")).min(1).values
    return F.relu(pos - neg + margin).mean()


# --------------------------------------------------------------------------- #
# training / evaluation
# --------------------------------------------------------------------------- #
def train(args):
    import random

    seed = getattr(args, "seed", 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    root = Path(args.root).expanduser()

    train_samples, rep_train = load_train_split(root, args.dataset)
    if args.limit:
        train_samples = train_samples[: args.limit]
        print(f"[smoke] limiting training set to {len(train_samples)} images")

    pids = sorted({s.pid for s in train_samples})
    pid2idx = {p: i for i, p in enumerate(pids)}

    train_tf, test_tf = build_transforms()
    ds = PRCCImages(train_samples, train_tf)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        drop_last=True, pin_memory=True)

    model = ReIDNet(len(pids), pretrained=args.weights).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e + 1) / max(1, args.warmup) if e < args.warmup
        else 0.5 * (1 + math.cos(math.pi * (e - args.warmup) / max(1, args.epochs - args.warmup))))
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    out = Path(args.out) / f"seed{getattr(args, 'seed', 0)}"
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for imgs, pid, _ in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = torch.tensor([pid2idx[int(p)] for p in pid], device=device)

            with torch.cuda.amp.autocast(enabled=args.amp):
                feat, logits = model(imgs)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.1) \
                    + batch_hard_triplet(feat, labels)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += float(loss)

        sched.step()
        print(f"epoch {epoch:3d}  loss {running / max(1, len(loader)):.4f}  "
              f"{time.time() - t0:.1f}s  lr {sched.get_last_lr()[0]:.2e}", flush=True)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            if args.dataset == "deepchange":
                # no PRCC/LTCC protocol here; DeepChange is evaluated afterwards
                # from the dump, so save and skip the in-training evaluator
                torch.save(model.state_dict(), out / "last.pth")
                print(f"[ckpt] last.pth written at epoch {epoch} (deepchange)", flush=True)
                continue
            metrics = evaluate(model, root, test_tf, device, out, epoch, args.dataset)
            if metrics["cc_mAP"] > best:
                best = metrics["cc_mAP"]
                torch.save(model.state_dict(), out / "best.pth")
            print(json.dumps(metrics, indent=1), flush=True)

    (out / "train_report.json").write_text(json.dumps({"train": rep_train, "best_cc_mAP": best}, indent=2))


@torch.no_grad()
def extract(model, samples, tf, device, batch=128):
    ds = PRCCImages(samples, tf)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=8, pin_memory=True)
    feats = []
    model.eval()
    for imgs, _, _ in loader:
        f, _ = model(imgs.to(device, non_blocking=True))
        feats.append(F.normalize(f, dim=1).cpu().numpy())
    return np.concatenate(feats)


def evaluate(model, root, tf, device, out: Path, epoch: int, dataset: str = "prcc"):
    from iareid.metrics import eval_distance_matrix as edm

    results = {}
    for setting in ("sc", "cc"):
        q, g = get_protocol(root, dataset, setting)
        fq = extract(model, q, tf, device)
        fg = extract(model, g, tf, device)

        dist = 1.0 - fq @ fg.T
        # LTCC query/gallery share camera labels, so the same-camera filter would
        # remove every true match; PRCC uses disjoint cameras and keeps it.
        cmc, mAP = edm(dist, np.array([s.pid for s in q]), np.array([s.pid for s in g]),
                       np.array([s.cam for s in q]), np.array([s.cam for s in g]),
                       same_camera_filter=(dataset != "ltcc"))
        results[f"{setting}_mAP"] = mAP
        results[f"{setting}_R1"] = float(cmc[0])

        np.savez_compressed(
            out / f"{setting}_emb_epoch{epoch}.npz",
            feat_q=fq, feat_g=fg,
            q_pid=np.array([s.pid for s in q]), g_pid=np.array([s.pid for s in g]),
            q_cam=np.array([s.cam for s in q]), g_cam=np.array([s.cam for s in g]),
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", default="prcc", choices=["prcc", "ltcc", "deepchange"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3.5e-3)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--weights", default=None, help="path to resnet50 state dict")
    ap.add_argument("--out", default="results/appearance")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only N training images")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
