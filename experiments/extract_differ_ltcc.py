#!/usr/bin/env python3
"""Extract LTCC features with the PRCC-trained DIFFER checkpoint (zero-shot).

Same offline trick as extract_differ.py: force the timm builder away from the Hub,
then load the released weights, which cover every parameter.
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
    ap.add_argument("--differ", default=str(Path.home() / "assets/DIFFER"))
    ap.add_argument("--ckpt", default=str(Path.home() / "assets/ckpt/differ/eva02_l_bio_best.pth"))
    ap.add_argument("--config", default=str(Path.home() / "assets/ckpt/differ/config.yml"))
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/LTCC"))
    ap.add_argument("--out", default="results/emb_differ/ltcc_zeroshot.npz")
    ap.add_argument("--num-classes", type=int, default=150)
    ap.add_argument("--camera-num", type=int, default=3,
                    help="must match the checkpoint; PRCC-trained DIFFER has 3")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--setting", default="cc")
    args = ap.parse_args()

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"

    differ = Path(args.differ).expanduser()
    sys.path.insert(0, str(differ))
    os.chdir(differ)

    from config import cfg as cfg_obj
    import model.eva_meta_bio as emb
    from model.build import build_model

    cfg_obj.merge_from_file(args.config)
    cfg_obj.MODEL.PRETRAIN = False
    _orig = emb.build_model_with_cfg
    emb.build_model_with_cfg = lambda cls, var, pre, **kw: _orig(cls, var, False, **kw)
    model = build_model(cfg_obj, args.num_classes, args.camera_num)

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    res = model.load_state_dict(sd, strict=False)
    print(f"[gate] missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
    if res.missing_keys or res.unexpected_keys:
        raise SystemExit("[GATE FAIL] checkpoint does not match the model")

    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()

    import torchvision.transforms as T
    from PIL import Image
    tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    from iareid.data import ltcc_official_protocol
    q, g = ltcc_official_protocol(args.root, verbose=True)[args.setting]

    @torch.no_grad()
    def feats(samples, tag):
        out, t0 = [], time.time()
        for i in range(0, len(samples), args.batch):
            chunk = samples[i:i + args.batch]
            imgs = torch.stack([tf(Image.open(s.path).convert("RGB")) for s in chunk]).to(dev)
            cam = torch.zeros(len(chunk), dtype=torch.long, device=dev)
            f = model(imgs, cam_label=cam)
            if isinstance(f, (tuple, list)):
                f = f[0]
            out.append(f.float().cpu())
            if (i // args.batch) % 20 == 0:
                done = min(i + args.batch, len(samples))
                print(f"  [{tag}] {done}/{len(samples)} "
                      f"{done / max(time.time() - t0, 1e-6):.1f} img/s", flush=True)
        return torch.cat(out).numpy()

    # The PRCC checkpoint carries only three camera embeddings, so a 14-camera
    # target has no correct mapping.  Rather than invent one, we pin the camera
    # attribute to 0 for every sample: the model then sees no camera signal at
    # all, which is the neutral choice for a zero-shot transfer.
    # The model input must use a camera index the checkpoint knows (0..2), but the
    # camera ids written to the npz must be the real ones: the evaluator's junk rule
    # excludes same-camera true matches, and pinning them all to 0 would delete every
    # ground-truth match and report mAP = 0.
    print("[cam] model sees camera 0; real camera ids are kept for evaluation")

    Fq, Fg = feats(q, "query"), feats(g, "gallery")
    np.savez_compressed(out_path, feat_q=Fq, feat_g=Fg,
                        q_pid=np.array([s.pid for s in q]), g_pid=np.array([s.pid for s in g]),
                        q_cam=np.array([s.cam for s in q]), g_cam=np.array([s.cam for s in g]))
    print(f"[dump] {out_path}  q{Fq.shape} g{Fg.shape}")


if __name__ == "__main__":
    main()
