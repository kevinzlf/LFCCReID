#!/usr/bin/env python3
"""Gate 4: prove a cached beta file actually came from the images it claims.

Three silent failures this catches:
  * the teacher was not loaded (random or mean weights) -- betas would be nearly
    constant across identities;
  * the cache was written in a different order than the index -- re-running the
    teacher on a few sampled rows would disagree;
  * the cache came from a different split or dataset -- counts would not match.

    python tools/verify_cache.py --cache ~/datasets/reid/cache/prcc_test_beta.npz \
        --dataset prcc --root ~/datasets/reid/raws/PRCC --split test --resample 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from iareid.data import index_ltcc_split, index_prcc  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILS.append(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--dataset", default="prcc", choices=["prcc", "ltcc"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--resample", type=int, default=0,
                    help="re-run the teacher on N random rows and compare")
    ap.add_argument("--ckpt")
    ap.add_argument("--repo")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    d = np.load(args.cache, allow_pickle=True)
    beta = d["beta"]
    print(f"cache: {beta.shape[0]} rows x {beta.shape[1]} betas")

    if args.dataset == "prcc":
        samples, _ = index_prcc(args.root, args.split, verbose=False)
    else:
        samples, _ = index_ltcc_split(args.root, args.split, verbose=False)

    check("row count matches the split", beta.shape[0] == len(samples),
          f"{beta.shape[0]} vs {len(samples)}")
    check("paths align with the index",
          beta.shape[0] == len(d["path"]) and bool((d["path"][:5] ==
                                                   np.array([s.path for s in samples[:5]])).all()))

    # A teacher that ignores its input is the failure mode that matters, but the
    # *population* std of beta is a property of the data, not a correctness test:
    # HMR regresses towards the mean shape, so a small spread is expected.  We
    # therefore test sensitivity directly (below, with --resample) and only
    # report the spread as a diagnostic.
    per_dim_std = beta.std(axis=0)
    print(f"  info per-dim beta std: {np.round(per_dim_std, 3)}")
    check("betas are not constant", float(per_dim_std.max()) > 0.01,
          f"max per-dim std {per_dim_std.max():.4f}")
    check("no exploding shapes", float(np.abs(beta).max()) < 8.0,
          f"max |beta| {float(np.abs(beta).max()):.2f}")

    # identity consistency: the same person should have more similar betas than
    # two random people (a very weak but input-sensitive signal)
    pid = d["pid"]
    rng = np.random.default_rng(0)
    within, between = [], []
    for _ in range(200):
        i, j = rng.integers(0, len(pid), 2)
        if pid[i] == pid[j]:
            within.append(np.linalg.norm(beta[i] - beta[j]))
        else:
            between.append(np.linalg.norm(beta[i] - beta[j]))
    if within and between:
        check("same-identity betas closer than random pairs",
              np.mean(within) < np.mean(between),
              f"within {np.mean(within):.3f} vs between {np.mean(between):.3f}")

    if args.resample and args.ckpt and args.repo:  # determinism + sensitivity
        from teacher_4dh import HMR2Teacher

        teacher = HMR2Teacher(args.ckpt, device=f"cuda:{args.gpu}", repo=args.repo,
                              smpl_cache=str(Path.home() / "assets/smpl/x.pkl"))
        idx = rng.choice(len(samples), size=min(args.resample, len(samples)), replace=False)
        paths = [samples[i].path for i in idx]
        fresh = teacher.forward_batch(paths, batch_size=len(paths))
        diff = float(np.abs(fresh - beta[idx]).max())
        check("re-sampled betas reproduce the cache", diff < 1e-3, f"max diff {diff:.4f}")

        # same image twice must be bit-identical; two different images must differ
        dup = teacher.forward_batch([paths[0], paths[0]], batch_size=2)
        check("teacher is deterministic", float(np.abs(dup[0] - dup[1]).max()) == 0.0)
        if len(paths) > 1:
            other = teacher.forward_batch([paths[0], paths[1]], batch_size=2)
            delta = float(np.abs(other[0] - other[1]).max())
            check("teacher responds to the image", delta > 1e-3, f"diff {delta:.4f}")

    print()
    if FAILS:
        print(f"{len(FAILS)} failure(s): {FAILS}")
        raise SystemExit(1)
    print("cache verified")


if __name__ == "__main__":
    main()
