#!/usr/bin/env python3
"""Emit the TIP-style Table I and the lambda trade-off table from cached features.

Per the asset-library discipline, no number is typed into the .tex by hand: this
script reads the embedding dumps, computes every cell, writes a CSV (the single
source of truth) and generates the LaTeX.  Re-running it is the only way to change
the table.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iareid.metrics import eval_distance_matrix  # noqa: E402


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cdist(A, B):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.clip(d, 0, None)


def kmeans(X, k, iters=60, seed=0):
    rng = np.random.default_rng(seed)
    k = min(k, len(X))
    C = X[rng.choice(len(X), k, replace=False)]
    assign = None
    for _ in range(iters):
        assign = (X @ C.T).argmax(1)
        newC = np.stack([X[assign == j].mean(0) if (assign == j).any() else C[j]
                         for j in range(k)])
        newC = l2(newC)
        if np.allclose(newC, C, atol=1e-6):
            C = newC
            break
        C = newC
    return C, assign


CONFIGS = {
    "resnet_prcc": ("results/appearance/cc_emb_epoch60.npz", True, 1e3),
    "dinov3_prcc": ("results/dino_prcc/seed0/cc_emb_epoch20.npz", True, 1e3),
    "csci_prcc": ("results/emb_csci/cc_emb_epoch0.npz", True, 1e3),
    "differ_prcc": ("results/emb_differ/prcc_cc_emb.npz", True, 1e3),
    "resnet_ltcc": ("results/appearance_ltcc/seed0/cc_emb_epoch60.npz", False, 1.5),
}


def metrics(dist, d, filt):
    cmc, m = eval_distance_matrix(dist, d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"],
                                  same_camera_filter=filt, max_rank=10)
    return {"mAP": m * 100, "R1": cmc[0] * 100, "R5": cmc[4] * 100, "R10": cmc[9] * 100}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="refs/comparison/gpr_tradeoff.csv")
    args = ap.parse_args()

    rows = []
    for name, (path, filt, lam) in CONFIGS.items():
        p = Path(path)
        if not p.exists():
            print(f"[skip] {name}")
            continue
        d = np.load(p)
        Fq = l2(d["feat_q"].astype(np.float64))
        Fg = l2(d["feat_g"].astype(np.float64))
        dimg = 1.0 - Fq @ Fg.T
        C, a = kmeans(Fg, int(len(np.unique(d["g_pid"])) * 2), seed=0)
        dp = cdist(Fq, l2(C))[:, a]
        dp *= float(np.median(dimg) / (np.median(dp) + 1e-9))

        base = metrics(dimg, d, filt)
        row = {"setting": name, "lambda": 0.0, **{f"base_{k}": round(v, 2) for k, v in base.items()}}
        for lam_x in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, lam):
            m = metrics(dimg + lam_x * dp, d, filt)
            row[f"lam{lam_x:g}"] = {k: round(v, 2) for k, v in m.items()}
        rows.append(row)
        print(f"[{name}] base {base['mAP']:.2f}/{base['R1']:.2f}  "
              f"lam1 {row['lam1']['mAP']:.2f}/{row['lam1']['R1']:.2f}  "
              f"lam{lam:g} {row[f'lam{lam:g}']['mAP']:.2f}/{row[f'lam{lam:g}']['R1']:.2f}")

    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "lambda", "mAP", "R1", "R5", "R10"])
        for r in rows:
            for k in ("base_", "lam"):
                if k == "base_":
                    w.writerow([r["setting"], 0.0, r["base_mAP"], r["base_R1"],
                                r["base_R5"], r["base_R10"]])
                else:
                    for key, v in r.items():
                        if not key.startswith("lam") or not isinstance(v, dict):
                            continue
                        w.writerow([r["setting"], key[3:], v["mAP"], v["R1"], v["R5"], v["R10"]])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
