#!/usr/bin/env python3
"""Extract CSCI appearance features for LTCC (query + gallery).

Saves the same npz schema as the PRCC dump so downstream scripts (c3b, c3) run
unchanged:

    feat_q, feat_g, q_pid, g_pid, q_cam, g_cam

LTCC needs its own checkpoint: the PRCC-trained model is a different training run
with a different variant, and evaluating it on LTCC would conflate a model change
with a protocol change.

    python experiments/extract_csci_ltcc.py --gpu 1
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

from iareid.data import ltcc_official_protocol  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csci", default=str(Path.home() / "assets/CSCI"))
    ap.add_argument("--ckpt", default=str(Path.home() / "assets/ckpt/ltcc/eva02_l_cloth_best.pth"))
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/LTCC"))
    ap.add_argument("--out", default="results/emb_csci/ltcc_cc_emb.npz")
    ap.add_argument("--config", default="configs/ltcc_eva02_l_cloth.yml")
    ap.add_argument("--model-name", default="eva02_l_cloth")
    ap.add_argument("--n-classes", type=int, default=77)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--extra-dim", type=int, default=None)
    args = ap.parse_args()

    csci = Path(args.csci).expanduser()
    sys.path.insert(0, str(csci / "stubs"))
    sys.path.insert(0, str(csci))
    os.chdir(csci)

    from config import cfg
    from model import build_model

    cfg.merge_from_file(str(csci / args.config))
    cfg.MODEL.PRETRAIN = False
    cfg.MODEL.NAME = args.model_name
    if args.extra_dim:
        cfg.MODEL.EXTRA_DIM = args.extra_dim

    model = build_model(cfg, args.n_classes, 300)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    res = model.load_state_dict(sd, strict=False)
    print(f"[gate] missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
    if res.missing_keys or res.unexpected_keys:
        print("  sample missing:", res.missing_keys[:5])
        print("  sample unexpected:", res.unexpected_keys[:5])
        raise SystemExit("[GATE FAIL] checkpoint does not match the model")

    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()

    import torchvision.transforms as T
    from PIL import Image

    tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    q, g = ltcc_official_protocol(args.root, verbose=True)[args.setting if hasattr(args, "setting") else "cc"]

    @torch.no_grad()
    def feats(samples, tag):
        out, t0 = [], time.time()
        for i in range(0, len(samples), args.batch):
            chunk = samples[i:i + args.batch]
            imgs = torch.stack([tf(Image.open(s.path).convert("RGB")) for s in chunk]).to(dev)
            f = model(imgs)
            if isinstance(f, (tuple, list)):
                f = f[0]
            out.append(f.float().cpu())
            if (i // args.batch) % 20 == 0:
                done = min(i + args.batch, len(samples))
                print(f"  [{tag}] {done}/{len(samples)} "
                      f"{done / max(time.time() - t0, 1e-6):.1f} img/s", flush=True)
        return torch.cat(out).numpy()

    Fq, Fg = feats(q, "query"), feats(g, "gallery")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, feat_q=Fq, feat_g=Fg,
                        q_pid=np.array([s.pid for s in q]), g_pid=np.array([s.pid for s in g]),
                        q_cam=np.array([s.cam for s in q]), g_cam=np.array([s.cam for s in g]))
    print(f"[dump] {out}  q{Fq.shape} g{Fg.shape}")


if __name__ == "__main__":
    main()
