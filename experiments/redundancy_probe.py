#!/usr/bin/env python3
"""Redundancy probe: how much of body shape is already encoded in appearance?

This is the mechanism evidence behind the paper's central curve.  The claim is
not just that the geometric gain shrinks as the appearance backbone strengthens,
but *why*: a stronger backbone has already absorbed the identity-bearing shape
information, so adding a shape channel becomes redundant.

We test that directly.  For each backbone we fit a ridge regression from pooled
appearance features to the ten SMPL shape coefficients and report cross-validated
R^2.  If R^2 rises with backbone strength, redundancy is the mechanism.

Controls (both required, otherwise an R^2 of 0.4 proves nothing):
  * random target   : same ridge, labels replaced by a fixed random 10-d vector
                      (upper bound on what the estimator returns for noise)
  * shuffled rows   : features permuted against betas, destroying the pairing

Alignment is the failure mode that matters here: features and betas come from two
different files with different orderings, and a silent misalignment would produce
a plausible-looking R^2 that means nothing.  We therefore align by *path* and
assert the pid arrays agree before fitting.

    python experiments/redundancy_probe.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.data import prcc_protocol  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILS.append(name)


def ridge_r2(X: np.ndarray, Y: np.ndarray, alpha: float = 1.0, k_folds: int = 5,
            seed: int = 0) -> np.ndarray:
    """Cross-validated R^2 per output column.

    R^2 is computed out-of-fold, so a model that merely memorises the training
    rows scores ~0 rather than 1.
    """
    n, d = X.shape
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k_folds)

    Y = np.atleast_2d(Y.T).T if Y.ndim == 1 else Y
    preds = np.zeros_like(Y)
    for f in folds:
        train = np.setdiff1d(idx, f)
        Xtr, Xte = X[train], X[f]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        Xtr = (Xtr - mu) / sd
        Xte = (Xte - mu) / sd
        Ytr = Y[train]
        ym = Ytr.mean(0)
        # closed-form ridge; d is small enough (<2048) for a direct solve
        A = Xtr.T @ Xtr + alpha * np.eye(d)
        B = Xtr.T @ (Ytr - ym)
        W = np.linalg.solve(A, B)
        preds[f] = Xte @ W + ym

    ss_res = ((Y - preds) ** 2).sum(0)
    ss_tot = ((Y - Y.mean(0)) ** 2).sum(0)
    return 1.0 - ss_res / (ss_tot + 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/PRCC"))
    ap.add_argument("--cache", default=str(Path.home() / "datasets/reid/cache"))
    ap.add_argument("--out", default="results/redundancy")
    ap.add_argument("--alpha", type=float, default=10.0)
    args = ap.parse_args()

    # ---------------- align features to betas by path -----------------------
    d = np.load(Path(args.cache) / "prcc_test_beta.npz", allow_pickle=True)
    beta, paths, pid = d["beta"], [str(p) for p in d["path"]], d["pid"]
    idx = {p: i for i, p in enumerate(paths)}

    _, gallery = prcc_protocol(args.root, setting="cc", verbose=False)
    g_rows = np.array([idx[s.path] for s in gallery])
    g_pid = np.array([s.pid for s in gallery])

    check("gallery rows aligned to betas", len(g_rows) == len(gallery) == 3384,
          f"{len(g_rows)}")
    check("pid arrays agree after alignment", bool((pid[g_rows] == g_pid).all()),
          "alignment mismatch -- every R^2 below would be meaningless")

    Y = beta[g_rows]                      # [N, 10] shape coefficients
    print(f"[data] {len(Y)} gallery images, target {Y.shape[1]}-d")

    backbones = {
        # name: (npz path, appearance mAP from our own evaluation)
        "resnet50": ("results/appearance/cc_emb_epoch60.npz", 27.74),  # seed0 predates the seed subdirs
        "dinov3_b": ("results/dino_prcc/seed0/cc_emb_epoch20.npz", 29.88),
        "csci": ("results/emb_csci/cc_emb_epoch0.npz", 62.42),
    }

    rng = np.random.default_rng(0)
    random_target = rng.normal(size=(len(Y), 10))
    shuffle_idx = rng.permutation(len(Y))

    out = {"n_gallery": int(len(Y)), "alpha": args.alpha, "backbones": {}}
    for name, (rel, mAP) in backbones.items():
        p = Path(rel)
        if not p.exists():
            print(f"[skip] {name}: {rel} missing")
            continue
        emb = np.load(p)
        Fe = emb["feat_g"]
        check(f"{name}: feature rows == gallery rows", Fe.shape[0] == len(Y),
              f"{Fe.shape[0]} vs {len(Y)}")
        # the dump was written in protocol order; confirm it agrees with ours
        check(f"{name}: pid order matches the protocol",
              bool((emb["g_pid"] == g_pid).all()), "pid order differs")

        r2 = ridge_r2(Fe, Y, alpha=args.alpha)
        r2_rand = ridge_r2(Fe, random_target, alpha=args.alpha)
        r2_shuf = ridge_r2(Fe, Y[shuffle_idx], alpha=args.alpha)

        out["backbones"][name] = {
            "appearance_mAP": mAP,
            "r2_mean": float(r2.mean()), "r2_per_dim": r2.tolist(),
            "r2_random_target": float(r2_rand.mean()),
            "r2_shuffled_pairing": float(r2_shuf.mean()),
        }
        print(f"[{name:9s}] mAP {mAP:5.2f}  R^2 {r2.mean():+.3f}  "
              f"(random {r2_rand.mean():+.3f}, shuffled {r2_shuf.mean():+.3f})")

    # ---------------- monotonicity: the paper's claim -----------------------
    bs = out["backbones"]
    if len(bs) >= 2:
        ordered = sorted(bs.items(), key=lambda kv: kv[1]["appearance_mAP"])
        r2s = [v["r2_mean"] for _, v in ordered]
        mono = all(b >= a - 1e-3 for a, b in zip(r2s, r2s[1:]))
        check("R^2 rises with backbone strength", mono, f"sequence {r2s}")
        out["monotone"] = bool(mono)
        out["order"] = [k for k, _ in ordered]

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "redundancy.json").write_text(json.dumps(out, indent=2))

    print()
    if FAILS:
        print(f"{len(FAILS)} gate failure(s): {FAILS}")
        raise SystemExit(1)
    print("redundancy probe complete")


if __name__ == "__main__":
    main()
