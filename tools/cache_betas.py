#!/usr/bin/env python3
"""Cache frozen-teacher betas for a dataset split.

The teacher is the expensive part of the geometric branch, so it runs once and
its output is stored per split.  Everything downstream (functionals, posterior,
calibration) then reads a small npz instead of touching a 2.6GB checkpoint.

    python tools/cache_betas.py --dataset prcc --root ~/datasets/reid/raws/PRCC \
        --splits test --out ~/datasets/reid/cache --gpu 0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from iareid.data import index_ltcc_split, index_prcc  # noqa: E402


def collect(dataset: str, root: str, split: str):
    if dataset == "prcc":
        if split == "train":
            samples, _ = index_prcc(root, "train", verbose=False)
        else:
            samples, _ = index_prcc(root, split, verbose=False)
    else:
        samples, _ = index_ltcc_split(root, split, verbose=False)
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prcc", choices=["prcc", "ltcc"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--splits", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from teacher_4dh import HMR2Teacher

    teacher = HMR2Teacher(args.ckpt, device=f"cuda:{args.gpu}", repo=args.repo,
                          smpl_cache=str(Path.home() / "assets/smpl/x.pkl"))
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        samples = collect(args.dataset, args.root, split)
        if args.limit:
            samples = samples[: args.limit]
        paths = [s.path for s in samples]
        print(f"[{split}] {len(paths)} images", flush=True)

        t0 = time.time()
        betas = teacher.forward_batch(paths, batch_size=args.batch)
        dt = time.time() - t0
        print(f"[{split}] done in {dt:.1f}s ({len(paths)/max(dt,1e-6):.1f} img/s)", flush=True)

        np.savez_compressed(
            out / f"{args.dataset}_{split}_beta.npz",
            beta=betas.astype(np.float32),
            pid=np.array([s.pid for s in samples]),
            cam=np.array([s.cam for s in samples]),
            cloth=np.array([s.cloth for s in samples]),
            path=np.array(paths),
        )
        print(f"[{split}] wrote {out / f'{args.dataset}_{split}_beta.npz'}", flush=True)


if __name__ == "__main__":
    main()
