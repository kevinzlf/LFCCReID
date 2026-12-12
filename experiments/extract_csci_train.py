#!/usr/bin/env python3
"""Extract CSCI appearance features for the PRCC training split.

The output must line up row-for-row with ``prcc_train_beta.npz``; rather than
re-deriving the order we read the *paths from the beta cache itself* and iterate
in that exact sequence, so a silent misalignment is impossible by construction.

    python experiments/extract_csci_train.py --gpu 3
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csci", default=str(Path.home() / "assets/CSCI"))
    ap.add_argument("--ckpt", default=str(Path.home() / "assets/ckpt/prcc_csci.pth"))
    ap.add_argument("--beta-cache", default=str(Path.home() / "datasets/reid/cache/prcc_train_beta.npz"))
    ap.add_argument("--out", default="results/emb_csci/train_feat.npz")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--extra-dim", type=int, default=768)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    csci = Path(args.csci).expanduser()
    sys.path.insert(0, str(csci / "stubs"))
    sys.path.insert(0, str(csci))
    os.chdir(csci)

    from config import cfg
    from model import build_model

    cfg.merge_from_file(str(csci / "configs/prcc_eva02_l_cloth.yml"))
    cfg.MODEL.PRETRAIN = False
    cfg.MODEL.NAME = "eva02_img_extra_token"
    cfg.MODEL.EXTRA_DIM = args.extra_dim

    model = build_model(cfg, 150, 300)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    res = model.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise SystemExit(f"[GATE FAIL] checkpoint mismatch: "
                         f"{len(res.missing_keys)} missing / {len(res.unexpected_keys)} unexpected")

    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()

    import torchvision.transforms as T
    from PIL import Image

    tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    cache = np.load(args.beta_cache, allow_pickle=True)
    paths = [str(p) for p in cache["path"]]
    pids = cache["pid"]
    if args.limit:
        paths, pids = paths[: args.limit], pids[: args.limit]
    print(f"[data] {len(paths)} training images (order taken from the beta cache)")

    feats = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(paths), args.batch):
            batch = paths[i:i + args.batch]
            imgs = torch.stack([tf(Image.open(p).convert("RGB")) for p in batch]).to(dev)
            f = model(imgs)
            if isinstance(f, (tuple, list)):
                f = f[0]
            feats.append(f.float().cpu())
            if (i // args.batch) % 50 == 0:
                done = min(i + args.batch, len(paths))
                rate = done / max(time.time() - t0, 1e-6)
                print(f"  {done}/{len(paths)}  {rate:.1f} img/s", flush=True)

    feat = torch.cat(feats).numpy()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, feat=feat, pid=np.asarray(pids), path=np.array(paths))
    print(f"[dump] {out}  feat {feat.shape}")


if __name__ == "__main__":
    main()
