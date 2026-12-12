#!/usr/bin/env python3
"""Extract DeepChange test features with the ResNet-50 trained on DeepChange.

`extract_csci_deepchange.py` covers the zero-shot probe; this one uses the model
trained on the DeepChange training split (450 identities), so the reported numbers
are a same-dataset baseline rather than a transfer result.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

from extract_csci_deepchange import index  # noqa: E402
from train_prcc_appearance import ReIDNet  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/DeepChange"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--num-classes", type=int, default=450)
    ap.add_argument("--split", default="test")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = Path(args.root).expanduser()

    model = ReIDNet(args.num_classes)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    res = model.load_state_dict(sd, strict=True)
    print("[gate] strict load OK")
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()

    import torchvision.transforms as T
    from PIL import Image
    tf = T.Compose([T.Resize((256, 128), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    prefix = {"val": "val-set", "test": "test-set"}[args.split]
    q = index(root, f"{prefix}-query")
    g = index(root, f"{prefix}-gallery")
    print(f"[{args.split}] query {len(q)} ({len({x[1] for x in q})} ids), "
          f"gallery {len(g)} ({len({x[1] for x in g})} ids)")

    @torch.no_grad()
    def run(items, tag):
        out, t0 = [], time.time()
        for i in range(0, len(items), args.batch):
            chunk = items[i:i + args.batch]
            imgs = torch.stack([tf(Image.open(c[0]).convert("RGB")) for c in chunk]).to(dev)
            f, _ = model(imgs)
            out.append(torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy())
            if (i // args.batch) % 40 == 0:
                done = min(i + args.batch, len(items))
                print(f"  [{tag}] {done}/{len(items)} {done/max(time.time()-t0,1e-6):.1f} img/s",
                      flush=True)
        return np.concatenate(out)

    Fq, Fg = run(q, "query"), run(g, "gallery")
    np.savez_compressed(out_path, feat_q=Fq, feat_g=Fg,
                        q_pid=np.array([x[1] for x in q]), g_pid=np.array([x[1] for x in g]),
                        q_cam=np.array([x[2] for x in q]), g_cam=np.array([x[2] for x in g]))
    print(f"[dump] {out_path}  q{Fq.shape} g{Fg.shape}")


if __name__ == "__main__":
    main()
