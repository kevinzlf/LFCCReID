#!/usr/bin/env python3
"""Extract features with the released C2R-ReID checkpoints.

C2R-ReID (Digital Signal Processing 2026) is the only method we have a
genuinely LTCC-trained checkpoint for, so it replaces the cross-dataset rows in
the main table.  The released file holds `model_state_dict` for the backbone only
(`base`, `gfc_block`, `lfr_block`, `uncloth_net`, `contour_net`); `forward`
returns `(identity_feature, uncloth_img, cont_img, clo_img)` and we keep the first.

    python experiments/extract_c2r.py --dataset ltcc --gpu 0
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c2r", default=str(Path.home() / "assets/C2R-ReID"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", required=True, choices=["prcc", "ltcc"])
    ap.add_argument("--setting", default="cc")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    c2r = Path(args.c2r).expanduser()
    sys.path.insert(0, str(c2r))
    os.chdir(c2r)

    from types import SimpleNamespace
    from configs.default_img import get_img_config
    from models import build_model

    # update_config() reads a fixed set of attributes; supply them all
    ns = SimpleNamespace(cfg=str(c2r / "configs/res50_cels_cal.yaml"),
                         root=args.root, output="", resume="", eval=False, infer=True,
                         tag="extract", dataset=args.dataset, gpu="0", amp=False,
                         spr=1, sacr=1, rr=1)
    cfg = get_img_config(ns)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    print(f"[ckpt] rank1={ck.get('rank1')} epoch={ck.get('epoch')} tensors={len(sd)}")

    model, _, _ = build_model(cfg, 150, 16)
    res = model.load_state_dict(sd, strict=True)
    print("[gate] strict load OK")

    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()

    import torchvision.transforms as T
    from PIL import Image
    tf = T.Compose([T.Resize((384, 192), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    if args.dataset == "ltcc" and args.setting == "all":
        # C2R-ReID evaluates on the *whole* LTCC query set, not the cloth-change
        # identity subset; this branch reproduces that choice for comparison
        from iareid.data import index_ltcc_split
        q, _ = index_ltcc_split(args.root, "query", verbose=False)
        g, _ = index_ltcc_split(args.root, "test", verbose=False)
        print(f"[ltcc/all] query {len(q)} ({len({s.pid for s in q})} ids), "
              f"gallery {len(g)} ({len({s.pid for s in g})} ids)")
        filt = True
    elif args.dataset == "ltcc":
        from iareid.data import ltcc_official_protocol
        q, g = ltcc_official_protocol(args.root, verbose=True)[args.setting]
        filt = True
    else:
        from iareid.data import prcc_protocol
        q, g = prcc_protocol(args.root, setting=args.setting, verbose=True)
        filt = True

    @torch.no_grad()
    def run(items, tag):
        out, t0 = [], time.time()
        for i in range(0, len(items), args.batch):
            chunk = items[i:i + args.batch]
            imgs = torch.stack([tf(Image.open(s.path).convert("RGB")) for s in chunk]).to(dev)
            f = model(imgs)
            if isinstance(f, (tuple, list)):
                f = f[0]
            out.append(torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy())
            if (i // args.batch) % 20 == 0:
                done = min(i + args.batch, len(items))
                print(f"  [{tag}] {done}/{len(items)} {done/max(time.time()-t0,1e-6):.1f} img/s",
                      flush=True)
        return np.concatenate(out)

    Fq, Fg = run(q, "query"), run(g, "gallery")
    np.savez_compressed(out_path, feat_q=Fq, feat_g=Fg,
                        q_pid=np.array([s.pid for s in q]), g_pid=np.array([s.pid for s in g]),
                        q_cam=np.array([s.cam for s in q]), g_cam=np.array([s.cam for s in g]))
    print(f"[dump] {out_path}  q{Fq.shape} g{Fg.shape}")


if __name__ == "__main__":
    main()
