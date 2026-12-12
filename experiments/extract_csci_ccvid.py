#!/usr/bin/env python3
"""Extract track-level features for CCVID with the PRCC-trained CSCI encoder.

CCVID is a video benchmark: each query/gallery item is a track (a directory of
frames), so features are averaged over a fixed sample of frames rather than taken
from one image. Sampling is needed for cost: the test split has ~1908 tracks and
several hundred thousand frames.

    python experiments/extract_csci_ccvid.py --frames 8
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


def read_list(path: Path):
    items = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        items.append((parts[0], int(parts[1])))
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csci", default=str(Path.home() / "assets/CSCI"))
    ap.add_argument("--ckpt", default=str(Path.home() / "assets/ckpt/prcc_csci.pth"))
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/CCVID"))
    ap.add_argument("--out", default="results/emb_csci/ccvid_zeroshot.npz")
    ap.add_argument("--config", default="configs/prcc_eva02_l_cloth.yml")
    ap.add_argument("--model-name", default="eva02_img_extra_token")
    ap.add_argument("--extra-dim", type=int, default=768)
    ap.add_argument("--n-classes", type=int, default=150)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    # resolve the output against the caller's cwd before chdir into the CSCI repo,
    # otherwise the relative path is created inside their checkout
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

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
        raise SystemExit("[GATE FAIL] checkpoint does not match the model")

    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()

    import torchvision.transforms as T
    from PIL import Image

    tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    root = Path(args.root)
    q_list, g_list = read_list(root / "query.txt"), read_list(root / "gallery.txt")

    def frames_of(rel: str):
        d = root / rel
        if not d.is_dir():
            return []
        fs = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".png"))
        if not fs:
            return []
        if len(fs) <= args.frames:
            return fs
        idx = np.linspace(0, len(fs) - 1, args.frames).round().astype(int)
        return [fs[i] for i in idx]

    @torch.no_grad()
    def track_feats(items, tag):
        paths, owners = [], []
        for rel, _ in items:
            for p in frames_of(rel):
                paths.append(p)
                owners.append(rel)
        print(f"  [{tag}] {len(items)} tracks -> {len(paths)} frames", flush=True)

        sums, counts, order = {}, {}, []
        t0 = time.time()
        for i in range(0, len(paths), args.batch):
            chunk = paths[i:i + args.batch]
            imgs = torch.stack([tf(Image.open(p).convert("RGB")) for p in chunk]).to(dev)
            f = model(imgs)
            if isinstance(f, (tuple, list)):
                f = f[0]
            f = f.float().cpu().numpy()
            for rel, v in zip(owners[i:i + args.batch], f):
                if rel not in sums:
                    sums[rel] = np.zeros_like(v)
                    counts[rel] = 0
                    order.append(rel)
                sums[rel] += v
                counts[rel] += 1
            if (i // args.batch) % 25 == 0:
                done = min(i + args.batch, len(paths))
                print(f"    {done}/{len(paths)} {done / max(time.time() - t0, 1e-6):.1f} img/s",
                      flush=True)
        feats = np.stack([sums[r] / max(counts[r], 1) for r in order])
        return feats, order

    Fq, qo = track_feats(q_list, "query")
    Fg, go = track_feats(g_list, "gallery")

    q_pid = {rel: pid for rel, pid in q_list}
    g_pid = {rel: pid for rel, pid in g_list}
    np.savez_compressed(
        out_path, feat_q=Fq, feat_g=Fg,
        q_pid=np.array([q_pid[r] for r in qo]), g_pid=np.array([g_pid[r] for r in go]),
        q_cam=np.array([int(r.split("/")[0].replace("session", "")) for r in qo]),
        g_cam=np.array([int(r.split("/")[0].replace("session", "")) for r in go]),
        q_track=np.array(qo), g_track=np.array(go))
    print(f"[dump] {out_path}  q{Fq.shape} g{Fg.shape}")


if __name__ == "__main__":
    main()
