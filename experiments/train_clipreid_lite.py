#!/usr/bin/env python3
"""CLIP-ReID-lite: a competitive backbone for PRCC / LTCC.

The paper's claim is only interesting if it is measured against strong models, so
this script provides one: a CLIP ViT-B/16 image tower (openai weights) with a
BNNeck, an ID loss and a batch-hard triplet loss, trained and evaluated on the
same protocols as the ResNet-50 baseline.  It is deliberately *not* a full
CLIP-ReID reproduction (no prompt learning, no SIE, no camera-aware sampler), so
it is a lower bound on what a strong method achieves -- which is the right
baseline for an honest comparison and leaves room for the full version later.

Usage
-----
python experiments/train_clipreid_lite.py --dataset prcc --root ~/datasets/reid/raws/PRCC \
    --epochs 40 --gpu 0 --seed 0 --out results/clip_prcc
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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.metrics import eval_distance_matrix  # noqa: E402
from iareid.protocol import same_camera_filter  # noqa: E402
from train_prcc_appearance import (  # noqa: E402
    PRCCImages,
    batch_hard_triplet,
    get_protocol,
    load_train_split,
)

CLIP_MEAN = (0.4815, 0.4578, 0.4082)
CLIP_STD = (0.2686, 0.2613, 0.2758)
IN_MEAN = (0.485, 0.456, 0.406)
IN_STD = (0.229, 0.224, 0.225)

# Backbone presets.  `dinov3` is self-supervised (no text tower) and uses
# ImageNet normalisation; the CLIP-family entries use CLIP statistics.  Mixing
# the two up silently costs several mAP points, so the choice lives here rather
# than at the call site.
ARCH_PRESETS = {
    "clip_b":   dict(arch="vit_base_patch16_clip_224.openai", dim=768,
                     mean=CLIP_MEAN, std=CLIP_STD),
    "dinov3_b": dict(arch="vit_base_patch16_dinov3.lvd1689m", dim=768,
                     mean=IN_MEAN, std=IN_STD),
    "dinov3_l": dict(arch="vit_large_patch16_dinov3.lvd1689m", dim=1024,
                     mean=IN_MEAN, std=IN_STD),
    "eva02_l":  dict(arch="eva02_large_patch14_clip_224.merged2b", dim=1024,
                     mean=CLIP_MEAN, std=CLIP_STD),
}


def build_transforms(height: int = 256, width: int = 128,
                     mean=CLIP_MEAN, std=CLIP_STD):
    import torchvision.transforms as T

    train_tf = T.Compose([
        T.Resize((height + 32, width + 32), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomCrop((height, width)),
        T.RandomHorizontalFlip(),
        T.Pad(10),
        T.RandomCrop((height, width)),
        T.ToTensor(),
        T.Normalize(mean, std),
        T.RandomErasing(p=0.5, value="random"),
    ])
    test_tf = T.Compose([
        T.Resize((height, width), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return train_tf, test_tf


class CLIPReIDLite(nn.Module):
    def __init__(self, num_classes: int, arch: str = "vit_base_patch16_clip_224.openai",
                 dim: int = 768, drop: float = 0.0):
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            arch, pretrained=True, num_classes=0, dynamic_img_size=True, drop_rate=drop,
        )
        self.bnneck = nn.BatchNorm1d(dim)
        self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(dim, num_classes, bias=False)

    def forward(self, x):
        feat = self.bnneck(self.backbone(x))
        return feat, self.classifier(feat)


def train(args) -> None:
    import random

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    root = Path(args.root).expanduser()

    samples, report = load_train_split(root, args.dataset)
    if args.limit:
        samples = samples[: args.limit]
    pids = sorted({s.pid for s in samples})
    pid2idx = {p: i for i, p in enumerate(pids)}

    preset = ARCH_PRESETS[args.arch]
    train_tf, test_tf = build_transforms(args.height, args.width,
                                         preset["mean"], preset["std"])
    loader = DataLoader(PRCCImages(samples, train_tf), batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, drop_last=True, pin_memory=True)

    model = CLIPReIDLite(len(pids), arch=preset["arch"], dim=preset["dim"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e + 1) / max(1, args.warmup) if e < args.warmup
        else 0.5 * (1 + math.cos(math.pi * (e - args.warmup) / max(1, args.epochs - args.warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    out = Path(args.out) / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for step, (imgs, pid, _) in enumerate(loader):
            if step % 100 == 0:
                print(f"  [e{epoch} it{step}/{len(loader)}] {running / max(1, step):.3f} "
                      f"{time.time() - t0:.0f}s", flush=True)
            imgs = imgs.to(device, non_blocking=True)
            labels = torch.tensor([pid2idx[int(p)] for p in pid], device=device)
            with torch.amp.autocast("cuda", enabled=args.amp):
                feat, logits = model(imgs)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.1) \
                    + args.tri * batch_hard_triplet(feat, labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += float(loss)
        sched.step()
        print(f"epoch {epoch:3d}  loss {running / max(1, len(loader)):.4f}  "
              f"{time.time() - t0:.1f}s  lr {sched.get_last_lr()[0]:.2e}", flush=True)

        if args.dataset == "deepchange":
            # the in-training evaluator is PRCC/LTCC specific; DeepChange is
            # evaluated afterwards by experiments/quick_eval.py on the dump
            if epoch == args.epochs:
                torch.save(model.state_dict(), out / "last.pth")
                print(f"[ckpt] last.pth written (deepchange, no in-training eval)", flush=True)
            continue

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            m = evaluate(model, root, test_tf, device, out, epoch, args.dataset)
            print(json.dumps(m, indent=1), flush=True)
            if m["cc_mAP"] > best:
                best = m["cc_mAP"]
                torch.save(model.state_dict(), out / "best.pth")

    # Save the final weights unconditionally: relying only on the "improved on the
    # eval epoch" branch silently produced no checkpoint when the last eval did not
    # beat the previous one.
    torch.save(model.state_dict(), out / "last.pth")
    (out / "train_report.json").write_text(json.dumps({"train": report, "best_cc_mAP": best}, indent=2))
    print(f"[ckpt] last.pth written, best cc_mAP {best:.4f}", flush=True)


@torch.no_grad()
def extract(model, samples, tf, device, batch=64):
    loader = DataLoader(PRCCImages(samples, tf), batch_size=batch, shuffle=False,
                        num_workers=8, pin_memory=True)
    feats = []
    model.eval()
    for imgs, _, _ in loader:
        f, _ = model(imgs.to(device, non_blocking=True))
        feats.append(F.normalize(f.float(), dim=1).cpu().numpy())
    return np.concatenate(feats)


def evaluate(model, root, tf, device, out: Path, epoch: int, dataset: str):
    results = {}
    for setting in ("sc", "cc"):
        q, g = get_protocol(root, dataset, setting)
        fq, fg = extract(model, q, tf, device), extract(model, g, tf, device)
        dist = 1.0 - fq @ fg.T
        cmc, mAP = eval_distance_matrix(
            dist, np.array([s.pid for s in q]), np.array([s.pid for s in g]),
            np.array([s.cam for s in q]), np.array([s.cam for s in g]),
            same_camera_filter=same_camera_filter(dataset))
        results[f"{setting}_mAP"] = float(mAP)
        results[f"{setting}_R1"] = float(cmc[0])
        np.savez_compressed(out / f"{setting}_emb_epoch{epoch}.npz",
                            feat_q=fq, feat_g=fg,
                            q_pid=np.array([s.pid for s in q]), g_pid=np.array([s.pid for s in g]),
                            q_cam=np.array([s.cam for s in q]), g_cam=np.array([s.cam for s in g]))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prcc", choices=["prcc", "ltcc", "deepchange"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--tri", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--arch", default="clip_b", choices=sorted(ARCH_PRESETS))
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/clip")
    ap.add_argument("--amp", action="store_true")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
