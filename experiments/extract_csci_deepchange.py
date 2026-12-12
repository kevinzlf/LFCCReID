#!/usr/bin/env python3
"""Extract DeepChange features with the PRCC-trained CSCI encoder (zero-shot).

DeepChange ships flat directories of bbox crops plus `*-bbox.txt` files of the form
`<name>,<pid>`.  Identity and camera are both encoded in the filename
(`p0001_c04_<date>_<time>_<frame>_bbox.jpg`), so the index is built from the names
and the bbox list is used only to define the split.

DeepChange carries **no clothing labels**, which is the point: it is the only
benchmark here on which a label-free gallery method can be tested without the
protocol leaking something.

    python experiments/extract_csci_deepchange.py --split val
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

PAT = re.compile(r"^p(\d+)_c(\d+)_(\d{8})_(\d+)_(\d+)_bbox\.jpg$")


def index(root: Path, split: str):
    """[(path, pid, cam)] for one DeepChange split, in file order."""
    d = root / split
    txt = root / f"{split}-bbox.txt"
    names = []
    if txt.exists():
        for line in txt.read_text().splitlines():
            line = line.strip()
            if line:
                names.append(line.split(",")[0])
    else:
        names = sorted(p.name for p in d.glob("*.jpg"))
    out = []
    for n in names:
        m = PAT.match(n)
        if not m:
            continue
        out.append((str(d / n), int(m.group(1)), int(m.group(2))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/DeepChange"))
    ap.add_argument("--csci", default=str(Path.home() / "assets/CSCI"))
    ap.add_argument("--ckpt", default=str(Path.home() / "assets/ckpt/prcc_csci.pth"))
    ap.add_argument("--config", default="configs/prcc_eva02_l_cloth.yml")
    ap.add_argument("--model-name", default="eva02_img_extra_token")
    ap.add_argument("--extra-dim", type=int, default=768)
    ap.add_argument("--n-classes", type=int, default=150)
    ap.add_argument("--split", default="val")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    out_path = Path(args.out or f"results/emb_deepchange/{args.split}_zeroshot.npz").resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"

    csci = Path(args.csci).expanduser()
    sys.path.insert(0, str(csci / "stubs"))
    sys.path.insert(0, str(csci))
    os.chdir(csci)

    from config import cfg
    from model import build_model

    cfg.merge_from_file(str(csci / args.config))
    cfg.MODEL.PRETRAIN = False
    cfg.MODEL.NAME = args.model_name
    cfg.MODEL.EXTRA_DIM = args.extra_dim
    model = build_model(cfg, args.n_classes, 300)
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

    # DeepChange names its splits "val-set-query", "test-set-gallery", ...
    prefix = {"val": "val-set", "test": "test-set"}[args.split]
    q = index(root, f"{prefix}-query")
    g = index(root, f"{prefix}-gallery")
    if not q or not g:
        raise SystemExit(f"[GATE FAIL] empty split for {args.split}: q={len(q)} g={len(g)}")
    if args.limit:
        q, g = q[:args.limit], g[:args.limit]
    print(f"[{args.split}] query {len(q)} ({len({x[1] for x in q})} ids), "
          f"gallery {len(g)} ({len({x[1] for x in g})} ids)")

    @torch.no_grad()
    def run(items, tag):
        out, t0 = [], time.time()
        for i in range(0, len(items), args.batch):
            chunk = items[i:i + args.batch]
            imgs = torch.stack([tf(Image.open(c[0]).convert("RGB")) for c in chunk]).to(dev)
            f = model(imgs)          # CSCI takes the image batch only
            if isinstance(f, (tuple, list)):
                f = f[0]
            out.append(f.float().cpu().numpy())
            if (i // args.batch) % 20 == 0:
                done = min(i + args.batch, len(items))
                print(f"  [{tag}] {done}/{len(items)} "
                      f"{done / max(time.time() - t0, 1e-6):.1f} img/s", flush=True)
        return np.concatenate(out)

    Fq, Fg = run(q, "query"), run(g, "gallery")
    np.savez_compressed(out_path, feat_q=Fq, feat_g=Fg,
                        q_pid=np.array([x[1] for x in q]), g_pid=np.array([x[1] for x in g]),
                        q_cam=np.array([x[2] for x in q]), g_cam=np.array([x[2] for x in g]))
    print(f"[dump] {out_path}  q{Fq.shape} g{Fg.shape}")


if __name__ == "__main__":
    main()
