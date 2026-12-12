#!/usr/bin/env python3
"""Reproduce CSCI (ICCV 2025) without their mmcv-based test.py.

Their evaluation script needs mmcv/mmengine only for checkpoint IO and logging;
the model itself is plain torch+timm.  This loader instantiates their model with
the exact config their checkpoint was trained with, loads the weights with a
strict equality check, and evaluates on our PRCC protocol.

Gate (fixed before the run): PRCC-CC mAP must land within +/-0.5 of the published
62.3 and R1 within +/-0.5 of 66.5.  Anything else means the protocol differs and
the number must not be reported as a baseline.

    python experiments/repro_csci.py --setting cc --gpu 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.data import prcc_protocol  # noqa: E402
from iareid.metrics import eval_distance_matrix  # noqa: E402

TARGET = {"cc": (62.3, 66.5), "sc": (99.4, 100.0)}   # published (mAP, R1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csci", default=str(Path.home() / "assets/CSCI"))
    ap.add_argument("--ckpt", default=str(Path.home() / "assets/ckpt/prcc_csci.pth"))
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/PRCC"))
    ap.add_argument("--setting", default="cc", choices=["cc", "sc"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--extra-dim", type=int, default=768)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/repro")
    ap.add_argument("--downsample-to", default="", help="WxH to resample to before the model transform")
    args = ap.parse_args()

    csci = Path(args.csci).expanduser()
    sys.path.insert(0, str(csci / "stubs"))
    sys.path.insert(0, str(csci))
    import os

    os.chdir(csci)          # their config loader resolves paths relative to the repo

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
    print(f"[gate] missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
    if res.missing_keys or res.unexpected_keys:
        raise SystemExit("[GATE FAIL] checkpoint does not match the model exactly")

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    import torchvision.transforms as T
    from PIL import Image

    ds = None
    if args.downsample_to:
        w, h = (int(v) for v in args.downsample_to.lower().split("x"))
        ds = (w, h)
        print(f"[downsample] every image is resampled to {w}x{h} = {w*h} pixels before the model transform")

    tf = T.Compose([
        T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        # EVA-02 uses ImageNet statistics; their defaults node is not named PIXEL_MEAN here
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    @torch.no_grad()
    def feats(samples):
        out = []
        for i in range(0, len(samples), args.batch):
            batch = samples[i:i + args.batch]
            if ds is not None:
                imgs = torch.stack([tf(Image.open(s.path).convert("RGB").resize(ds, Image.BICUBIC))
                                    for s in batch]).to(device)
            else:
                imgs = torch.stack([tf(Image.open(s.path).convert("RGB")) for s in batch]).to(device)
            f = model(imgs)
            if isinstance(f, (tuple, list)):
                f = f[0]
            out.append(f.float().cpu())
        X = torch.cat(out).numpy()
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

    q, g = prcc_protocol(args.root, setting=args.setting, verbose=False)
    if args.limit:
        q, g = q[: args.limit], g[: args.limit]
    print(f"[data] {len(q)} query / {len(g)} gallery")

    Fq, Fg = feats(q), feats(g)

    # dump features so downstream fusion experiments reuse this exact forward pass
    emb_dir = Path(args.out)
    emb_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        emb_dir / (f"csci_{args.setting}_emb.npz" if not ds else f"csci_{args.setting}_ds{ds[0]}x{ds[1]}_emb.npz"),
        feat_q=Fq, feat_g=Fg,
        q_pid=np.array([s.pid for s in q]), g_pid=np.array([s.pid for s in g]),
        q_cam=np.array([s.cam for s in q]), g_cam=np.array([s.cam for s in g]),
    )
    print(f"[dump] {emb_dir / f'csci_{args.setting}_emb.npz'}")
    dist = 1.0 - Fq @ Fg.T
    cmc, mAP = eval_distance_matrix(
        dist, np.array([s.pid for s in q]), np.array([s.pid for s in g]),
        np.array([s.cam for s in q]), np.array([s.cam for s in g]),
        same_camera_filter=True)
    mAP, r1 = float(mAP) * 100, float(cmc[0]) * 100

    tgt_mAP, tgt_r1 = TARGET[args.setting]
    ok = abs(mAP - tgt_mAP) <= 0.5 and abs(r1 - tgt_r1) <= 0.5
    print(json.dumps({"setting": args.setting, "mAP": round(mAP, 2), "R1": round(r1, 2),
                      "target_mAP": tgt_mAP, "target_R1": tgt_r1, "reproduced": ok}, indent=1))

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"csci_{args.setting}.json").write_text(json.dumps(
        {"setting": args.setting, "mAP": mAP, "R1": r1,
         "target": {"mAP": tgt_mAP, "R1": tgt_r1}, "reproduced": ok}, indent=2))

    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
