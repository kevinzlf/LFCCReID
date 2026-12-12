#!/usr/bin/env python3
"""Honest lambda selection with an extended grid.

The earlier honest-split analysis capped the grid at lambda=1.0, which silently
truncated the search.  This script re-runs the identity-split protocol with the
full grid (0 to 3) and reports, for each backbone, the lambda chosen on the
calibration half and the gain measured on the held-out half.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iareid.metrics import eval_distance_matrix  # noqa: E402

LAMBDAS = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 1e3)


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cdist(A, B):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.clip(d, 0, None)


def kmeans(X, k, iters=60, seed=0):
    rng = np.random.default_rng(seed)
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


def main() -> None:
    configs = {
        "prcc_resnet50": ("results/appearance/cc_emb_epoch60.npz", True),
        "prcc_dinov3b": ("results/dino_prcc/seed0/cc_emb_epoch20.npz", True),
        "prcc_csci": ("results/emb_csci/cc_emb_epoch0.npz", True),
        "ltcc_resnet50": ("results/appearance_ltcc/seed0/cc_emb_epoch60.npz", False),
    }
    out = {}
    for label, (path, filt) in configs.items():
        p = Path(path)
        if not p.exists():
            continue
        d = np.load(p)
        Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
        q_pid, g_pid = d["q_pid"], d["g_pid"]
        q_cam, g_cam = d["q_cam"], d["g_cam"]
        d_img = 1.0 - Fq @ Fg.T
        C, assign = kmeans(Fg, int(len(np.unique(g_pid)) * 2), seed=0)
        d_proto = cdist(Fq, C)[:, assign]
        d_proto *= float(np.median(d_img) / (np.median(d_proto) + 1e-9))

        def mAP(dist, rows):
            _, m = eval_distance_matrix(dist[rows], q_pid[rows], g_pid, q_cam[rows], g_cam,
                                        same_camera_filter=filt)
            return float(m) * 100

        ids = np.unique(q_pid)
        gains, lams, base_full = [], [], mAP(d_img, np.arange(len(q_pid)))
        for s in range(10):
            rng = np.random.default_rng(s)
            perm = rng.permutation(ids)
            calib = set(perm[: len(perm) // 2].tolist())
            cm = np.array([x in calib for x in q_pid])
            held = np.where(~cm)[0]
            best_lam, best = LAMBDAS[0], -1.0
            for lam in LAMBDAS:
                m = mAP(d_img + lam * d_proto, np.where(cm)[0])
                if m > best:
                    best_lam, best = lam, m
            b = mAP(d_img, held)
            f = mAP(d_img + best_lam * d_proto, held)
            gains.append(f - b); lams.append(best_lam)

        out[label] = {
            "baseline": base_full,
            "honest_gain_mean": float(np.mean(gains)),
            "honest_gain_std": float(np.std(gains)),
            "chosen_lambdas": lams,
            "median_lambda": float(np.median(lams)),
        }
        print(f"[{label:14s}] base {base_full:6.2f}  honest gain {np.mean(gains):+.2f}"
              f" ± {np.std(gains):.2f}   lambdas {sorted(set(lams))}")

    Path("results/journal").mkdir(parents=True, exist_ok=True)
    Path("results/journal/honest_lambda.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
