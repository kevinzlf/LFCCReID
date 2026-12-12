#!/usr/bin/env python3
"""Sweep lambda for every backbone so Table VI has a single source of truth."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iareid.metrics import eval_distance_matrix  # noqa: E402

LAMBDAS = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0)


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
    out = Path("results/journal")
    out.mkdir(parents=True, exist_ok=True)
    configs = {
        "prcc_resnet50": ("results/appearance/cc_emb_epoch60.npz", True),
        "prcc_dinov3b": ("results/dino_prcc/seed0/cc_emb_epoch20.npz", True),
        "prcc_csci": ("results/emb_csci/cc_emb_epoch0.npz", True),
        "ltcc_resnet50": ("results/appearance_ltcc/seed0/cc_emb_epoch60.npz", False),
    }
    table = {}
    for label, (path, filt) in configs.items():
        p = Path(path)
        if not p.exists():
            continue
        d = np.load(p)
        Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
        d_img = 1.0 - Fq @ Fg.T
        C, assign = kmeans(Fg, int(len(np.unique(d["g_pid"])) * 2), seed=0)
        d_proto = cdist(Fq, C)[:, assign]
        d_proto *= float(np.median(d_img) / (np.median(d_proto) + 1e-9))
        row = {}
        for lam in LAMBDAS:
            _, m = eval_distance_matrix(d_img + lam * d_proto, d["q_pid"], d["g_pid"],
                                        d["q_cam"], d["g_cam"], same_camera_filter=filt)
            row[f"{lam:g}"] = float(m) * 100
        table[label] = row
        print(label, {k: round(v, 2) for k, v in row.items()})
    (out / "lambda_sweep.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
