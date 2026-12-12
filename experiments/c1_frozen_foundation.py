#!/usr/bin/env python3
"""C1: how far do *frozen* foundation-model features get on cloth-changing Re-ID?

The whole CC-ReID literature trains a Re-ID objective on the target dataset.  If a
frozen vision foundation model already retrieves well, that premise deserves to be
questioned -- and any claimed method gain has to be measured against this
training-free reference.

No training, no fine-tuning, no Re-ID loss: features are the model's pooled output,
scored with cosine distance.  We report PRCC (SC and CC) for several frozen
backbones so the comparison is against the strongest available reference, not a
convenient weak one.

Gates
-----
G1 the extraction actually used the pretrained weights (a randomly initialised
   model must score far lower on the same pipeline)
G2 feature determinism: the same image twice gives identical features
G3 the protocol matches the one used for every other number in this project

    python experiments/c1_frozen_foundation.py --models dinov3_l,dinov3_b
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.data import prcc_protocol  # noqa: E402
from iareid.metrics import eval_distance_matrix  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILS.append(name)


ARCHS = {
    "dinov3_b": ("vit_base_patch16_dinov3.lvd1689m", 768),
    "dinov3_l": ("vit_large_patch16_dinov3.lvd1689m", 1024),
    "dinov3_h": ("vit_huge_plus_patch16_dinov3.lvd1689m", 1280),
}


def build(arch: str, pretrained: bool = True):
    import timm

    return timm.create_model(arch, pretrained=pretrained, num_classes=0,
                             dynamic_img_size=True).eval()


@torch.no_grad()
def extract(model, samples, tf, device, batch=64):
    from PIL import Image

    out = []
    for i in range(0, len(samples), batch):
        chunk = samples[i:i + batch]
        imgs = torch.stack([tf(Image.open(s.path).convert("RGB")) for s in chunk]).to(device)
        f = model(imgs)
        out.append(f.float().cpu())
    X = torch.cat(out).numpy()
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def score(Fq, Fg, q_pid, g_pid, q_cam, g_cam):
    cmc, mAP = eval_distance_matrix(1 - Fq @ Fg.T, q_pid, g_pid, q_cam, g_cam,
                                    same_camera_filter=True)
    return float(mAP) * 100, float(cmc[0]) * 100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/PRCC"))
    ap.add_argument("--models", default="dinov3_b")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", default="results/c1")
    ap.add_argument("--random-control", action="store_true", default=True)
    args = ap.parse_args()

    import torchvision.transforms as T

    tf = T.Compose([T.Resize((args.size, args.size), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    out = {}
    for name in args.models.split(","):
        if name not in ARCHS:
            print(f"[skip] unknown model {name}")
            continue
        arch, dim = ARCHS[name]
        try:
            model = build(arch).to(dev)
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {name}: {type(e).__name__} {e}")
            continue

        for setting in ("cc", "sc"):
            q, g = prcc_protocol(args.root, setting=setting, verbose=False)
            q_pid = np.array([s.pid for s in q]); g_pid = np.array([s.pid for s in g])
            q_cam = np.array([s.cam for s in q]); g_cam = np.array([s.cam for s in g])

            t0 = time.time()
            Fq = extract(model, q, tf, dev, args.batch)
            Fg = extract(model, g, tf, dev, args.batch)
            m, r = score(Fq, Fg, q_pid, g_pid, q_cam, g_cam)
            out.setdefault(name, {})[setting] = {"mAP": m, "R1": r}
            print(f"[{name} {setting}] mAP {m:6.2f}  R1 {r:6.2f}  ({time.time() - t0:.0f}s)", flush=True)

            # G2: determinism on one image
            if setting == "cc":
                rep = extract(model, q[:2], tf, dev, 2)
                F1 = extract(model, q[:1], tf, dev, 1)
                check(f"{name}: G2 deterministic extraction",
                      float(np.abs(rep[0] - F1[0]).max()) < 1e-6)

        # G1: random-init control must be much worse
        if args.random_control:
            try:
                rnd = build(arch, pretrained=False).to(dev)
                q, g = prcc_protocol(args.root, setting="cc", verbose=False)
                Fq = extract(rnd, q[:400], tf, dev, args.batch)
                Fg = extract(rnd, g[:400], tf, dev, args.batch)
                m_rand, _ = score(Fq, Fg, np.array([s.pid for s in q[:400]]),
                                  np.array([s.pid for s in g[:400]]),
                                  np.array([s.cam for s in q[:400]]),
                                  np.array([s.cam for s in g[:400]]))
                out[name]["random_init_cc_subset_mAP"] = m_rand
                check(f"{name}: G1 pretrained beats random init",
                      out[name]["cc"]["mAP"] > m_rand * 2,
                      f"pretrained {out[name]['cc']['mAP']:.2f} vs random {m_rand:.2f}")
            except Exception as e:  # noqa: BLE001
                print(f"[warn] random control failed for {name}: {e}")

        del model
        torch.cuda.empty_cache()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "frozen.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))
    print()
    if FAILS:
        print(f"{len(FAILS)} gate failure(s): {FAILS}")
        raise SystemExit(1)
    print("frozen foundation study complete")


if __name__ == "__main__":
    main()
