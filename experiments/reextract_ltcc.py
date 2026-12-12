#!/usr/bin/env python3
"""Re-extract LTCC features under the corrected protocol.

The LTCC gallery used to be filtered to the queried identities; it is now the full
test set.  Cached features were computed for the filtered gallery, so every LTCC
number has to be recomputed from the checkpoints.

    python experiments/reextract_ltcc.py --arch resnet50 --ckpt results/appearance_ltcc/seed0/best.pth
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iareid.data import index_ltcc_split, ltcc_official_protocol  # noqa: E402

IN_MEAN = [0.485, 0.456, 0.406]
IN_STD = [0.229, 0.224, 0.225]


class Images(Dataset):
    def __init__(self, samples, tf):
        self.samples, self.tf = samples, tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        with Image.open(s.path) as im:
            return self.tf(im.convert("RGB")), s.pid, s.cam


class ResNetReID(nn.Module):
    def __init__(self, num_classes, dim=2048):
        super().__init__()
        import torchvision
        m = torchvision.models.resnet50(weights=None)
        m.fc = nn.Identity()
        self.backbone = m
        self.bnneck = nn.BatchNorm1d(dim)
        self.classifier = nn.Linear(dim, num_classes, bias=False)

    def forward(self, x):
        f = self.bnneck(self.backbone(x))
        return f, self.classifier(f)


class ViTReID(nn.Module):
    def __init__(self, num_classes, arch, dim):
        super().__init__()
        import timm
        self.backbone = timm.create_model(arch, pretrained=False, num_classes=0)
        self.bnneck = nn.BatchNorm1d(dim)
        self.classifier = nn.Linear(dim, num_classes, bias=False)

    def forward(self, x):
        f = self.bnneck(self.backbone(x))
        return f, self.classifier(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["resnet50", "dinov3_b"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/LTCC"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--setting", default="cc")
    args = ap.parse_args()

    import torchvision.transforms as T
    tf = T.Compose([T.Resize((256, 128), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(IN_MEAN, IN_STD)])

    train, _ = index_ltcc_split(args.root, "train", verbose=False)
    n_cls = len({s.pid for s in train})

    if args.arch == "resnet50":
        model = ResNetReID(n_cls)
    else:
        model = ViTReID(n_cls, "vit_base_patch16_dinov3.lvd1689m", 768)

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    res = model.load_state_dict(sd, strict=False)
    print(f"[gate] missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
    if res.missing_keys:
        print("  ", res.missing_keys[:5])
        raise SystemExit("[GATE FAIL] checkpoint does not match")

    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()

    q, g = ltcc_official_protocol(args.root, verbose=True)[args.setting]
    print(f"[protocol] query {len(q)} ({len({s.pid for s in q})} ids), "
          f"gallery {len(g)} ({len({s.pid for s in g})} ids)")

    @torch.no_grad()
    def run(samples, tag):
        dl = DataLoader(Images(samples, tf), batch_size=args.batch, shuffle=False,
                        num_workers=8, pin_memory=True)
        out = []
        for k, (imgs, _, _) in enumerate(dl):
            f, _ = model(imgs.to(dev, non_blocking=True))
            out.append(F.normalize(f.float(), dim=1).cpu().numpy())
            if k % 20 == 0:
                print(f"  [{tag}] {min((k+1)*args.batch, len(samples))}/{len(samples)}", flush=True)
        return np.concatenate(out)

    Fq, Fg = run(q, "query"), run(g, "gallery")
    p = Path(args.out).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, feat_q=Fq, feat_g=Fg,
                        q_pid=np.array([s.pid for s in q]), g_pid=np.array([s.pid for s in g]),
                        q_cam=np.array([s.cam for s in q]), g_cam=np.array([s.cam for s in g]))
    print(f"[dump] {p}  q{Fq.shape} g{Fg.shape}")


if __name__ == "__main__":
    main()
