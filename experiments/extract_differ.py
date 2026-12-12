#!/usr/bin/env python3
"""Extract PRCC features from the DIFFER checkpoint without touching HuggingFace.

DIFFER's own test.py hangs because model construction calls
``build_model_with_cfg(..., pretrained=True)``, which tries to pull the EVA-02
backbone from the Hub, and the Hub is unreachable from this machine.  The
fine-tuned checkpoint overwrites every backbone parameter anyway, so the download
is pure overhead at inference: we patch the builder to force ``pretrained=False``,
load the released checkpoint, and read image features with the same call their
``test()`` uses, ``model(imgs, cam_label=camids)``.

The script fails loudly if the checkpoint does not cover the model, because a
silently half-loaded network produces plausible-looking but meaningless features.

    python experiments/extract_differ.py --split cc --gpu 1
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
    ap.add_argument("--differ", default=str(Path.home() / "assets/DIFFER"))
    ap.add_argument("--ckpt", default=str(Path.home() / "assets/ckpt/differ/eva02_l_bio_best.pth"))
    ap.add_argument("--config", default=str(Path.home() / "assets/ckpt/differ/config.yml"))
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/PRCC"))
    ap.add_argument("--out", default="results/emb_differ/prcc_cc_emb.npz")
    ap.add_argument("--num-classes", type=int, default=150)
    ap.add_argument("--camera-num", type=int, default=3)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="debug: only N images per split")
    ap.add_argument("--split", default="cc", choices=["cc", "sc"], help="PRCC protocol")
    args = ap.parse_args()

    # Never let anything reach the network; fail fast instead of hanging.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    differ = Path(args.differ).expanduser()
    sys.path.insert(0, str(differ))
    os.chdir(differ)

    from config import cfg as cfg_obj  # noqa: E402  their yacs config
    import model.eva_meta_bio as emb  # noqa: E402
    from model.build import build_model  # noqa: E402

    cfg_obj.merge_from_file(args.config)
    cfg_obj.MODEL.PRETRAIN = False
    print(f"[cfg] TYPE={cfg_obj.MODEL.TYPE!r} NAME={cfg_obj.MODEL.NAME!r} "
          f"DATASET={cfg_obj.DATA.DATASET} LAST_LAYER={cfg_obj.MODEL.LAST_LAYER}")

    # force pretrained=False through timm's builder
    _orig = emb.build_model_with_cfg

    def _offline(model_cls, variant, pretrained, **kw):
        return _orig(model_cls, variant, False, **kw)

    emb.build_model_with_cfg = _offline

    model = build_model(cfg_obj, args.num_classes, args.camera_num)

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}

    # the released file holds the EVA backbone; try the wrapper first, then the base
    target = getattr(model, "base", None)
    candidates = [("model", model), ("model.base", target)] if target is not None else [("model", model)]
    best = None
    for name, mod in candidates:
        if mod is None:
            continue
        res = mod.load_state_dict(sd, strict=False)
        hit = len(sd) - len(res.unexpected_keys)
        print(f"[load] into {name}: missing={len(res.missing_keys)} "
              f"unexpected={len(res.unexpected_keys)} hit={hit}/{len(sd)}")
        if best is None or hit > best[1]:
            best = (name, hit, res)
    name, hit, res = best
    print(f"[gate] best target={name} covered {hit}/{len(sd)} checkpoint tensors")
    if hit < len(sd):
        raise SystemExit(f"[GATE FAIL] only {hit}/{len(sd)} tensors matched; refusing to "
                         f"extract features from a partially loaded model")

    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()

    import torchvision.transforms as T
    from PIL import Image

    tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    from iareid.data import prcc_protocol  # noqa: E402
    q, g = prcc_protocol(args.root, setting=args.split, verbose=True)
    if args.limit:
        q, g = q[:args.limit], g[:args.limit]

    @torch.no_grad()
    def feats(samples, tag):
        out, t0 = [], time.time()
        for i in range(0, len(samples), args.batch):
            chunk = samples[i:i + args.batch]
            imgs = torch.stack([tf(Image.open(s.path).convert("RGB")) for s in chunk]).to(dev)
            cam = torch.tensor([s.cam for s in chunk], dtype=torch.long, device=dev)
            f = model(imgs, cam_label=cam)
            if isinstance(f, (tuple, list)):
                f = f[0]
            out.append(f.float().cpu())
            if (i // args.batch) % 20 == 0:
                done = min(i + args.batch, len(samples))
                print(f"  [{tag}] {done}/{len(samples)} "
                      f"{done / max(time.time() - t0, 1e-6):.1f} img/s", flush=True)
        return torch.cat(out).numpy()

    # the released model indexes camera_embed with 0-based ids; PRCC file names
    # number cameras from 1, so shift once here rather than at every call site
    base = min(min(s.cam for s in q), min(s.cam for s in g))
    if base == 1:
        print(f"[cam] shifting camera ids by -1 (found min cam {base})")
        for s_ in list(q) + list(g):
            object.__setattr__(s_, "cam", s_.cam - 1)

    Fq, Fg = feats(q, f"query/{args.split}"), feats(g, "gallery")

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, feat_q=Fq, feat_g=Fg,
                        q_pid=np.array([s.pid for s in q]),
                        g_pid=np.array([s.pid for s in g]),
                        q_cam=np.array([s.cam for s in q]),
                        g_cam=np.array([s.cam for s in g]))
    print(f"[dump] {out}  q{Fq.shape} g{Fg.shape}")


if __name__ == "__main__":
    main()
