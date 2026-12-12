#!/usr/bin/env python3
"""Extract CCV-S track features with the PRCC-trained CSCI encoder.

CCV-S is video: each line of query.txt / gallery.txt names a *track* directory
`rgb/<pid>/<clothes>/<cam>/` plus its identity and clothing labels.  We sample a
fixed number of frames per track and average, then evaluate at track level.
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


def read_list(p: Path):
    out = []
    for line in p.read_text().splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        rel, pid, cloth = parts[0], int(parts[1]), int(parts[2])
        out.append((rel.replace("rgb/", "image/"), pid, cloth))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/CCV-S/SCCVReID"))
    ap.add_argument("--csci", default=str(Path.home() / "assets/CSCI"))
    ap.add_argument("--ckpt", default=str(Path.home() / "assets/ckpt/prcc_csci.pth"))
    ap.add_argument("--config", default="configs/prcc_eva02_l_cloth.yml")
    ap.add_argument("--model-name", default="eva02_img_extra_token")
    ap.add_argument("--extra-dim", type=int, default=768)
    ap.add_argument("--n-classes", type=int, default=150)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="results/emb_ccvs/ccvs_zeroshot.npz")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    out_path = Path(args.out).resolve()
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
                    T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    q_list = read_list(root / "query.txt")
    g_list = read_list(root / "gallery.txt")
    print(f"[ccv-s] query {len(q_list)} tracks ({len({x[1] for x in q_list})} ids), "
          f"gallery {len(g_list)} tracks ({len({x[1] for x in g_list})} ids)")

    def frames_of(rel: str):
        d = root / rel
        if not d.is_dir():
            return []
        fs = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".png"))
        if not fs:
            return []
        if len(fs) <= args.frames:
            return fs
        return [fs[i] for i in np.linspace(0, len(fs) - 1, args.frames).round().astype(int)]

    @torch.no_grad()
    def run(items, tag):
        paths, owners = [], []
        for rel, _, _ in items:
            for f in frames_of(rel):
                paths.append(f); owners.append(rel)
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
                    sums[rel] = np.zeros_like(v); counts[rel] = 0; order.append(rel)
                sums[rel] += v; counts[rel] += 1
            if (i // args.batch) % 50 == 0:
                done = min(i + args.batch, len(paths))
                print(f"    {done}/{len(paths)} {done/max(time.time()-t0,1e-6):.1f} img/s",
                      flush=True)
        return np.stack([sums[r] / max(counts[r], 1) for r in order]), order

    Fq, qo = run(q_list, "query")
    Fg, go = run(g_list, "gallery")
    qmap = {r: (p, c) for r, p, c in q_list}
    gmap = {r: (p, c) for r, p, c in g_list}

    def cam_of(rel):
        # image/<pid>/<clothes>/<cam>/frame.jpg
        return int(Path(rel).parts[2])

    np.savez_compressed(out_path, feat_q=Fq, feat_g=Fg,
                        q_pid=np.array([qmap[r][0] for r in qo]),
                        g_pid=np.array([gmap[r][0] for r in go]),
                        q_cam=np.array([cam_of(r) for r in qo]),
                        g_cam=np.array([cam_of(r) for r in go]))
    print(f"[dump] {out_path}  q{Fq.shape} g{Fg.shape}")


if __name__ == "__main__":
    main()
