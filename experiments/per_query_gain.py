#!/usr/bin/env python3
"""Per-query gain distribution and cluster-size statistics.

An aggregate mAP delta can hide a lopsided effect.  This script reports, for each
setting, how many queries improve, how many degrade, and how the gain is spread,
plus the distribution of cluster sizes that produced it.

    python experiments/per_query_gain.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))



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


def main() -> None:
    configs = {
        "prcc_csci": ("results/emb_csci/cc_emb_epoch0.npz", 1e3, True),
        "ltcc_resnet50": ("results/appearance_ltcc/seed0/cc_emb_epoch60.npz", 1.5, False),
    }
    out = {}
    for label, (path, lam, filt) in configs.items():
        p = Path(path)
        if not p.exists():
            continue
        d = np.load(p)
        Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
        q_pid, g_pid = d["q_pid"], d["g_pid"]
        q_cam, g_cam = d["q_cam"], d["g_cam"]
        C, a = kmeans(Fg, int(len(np.unique(g_pid)) * 2), seed=0)
        d_img = 1.0 - Fq @ Fg.T
        dp = cdist(Fq, l2(C))[:, a]
        dp *= float(np.median(d_img) / (np.median(dp) + 1e-9))

        def ap(dist):
            # same per-query AP definition as eval_distance_matrix, kept inline so
            # the vector of APs is available rather than only its mean
            out = np.zeros(len(q_pid))
            order = np.argsort(dist, axis=1)
            for i in range(len(q_pid)):
                g_idx = order[i]
                pid, cam = g_pid[g_idx], g_cam[g_idx]
                if filt:
                    keep = ~((cam == q_cam[i]) & (pid == q_pid[i]))
                    pid = pid[keep]
                hit = pid == q_pid[i]
                if not hit.any():
                    continue
                cum = np.cumsum(hit)
                out[i] = float((cum[hit] / (np.where(hit)[0] + 1.0)).mean())
            return out

        a0, a1 = ap(d_img.copy()), ap((d_img + lam * dp).copy())
        delta = a1 - a0
        sizes = np.bincount(a)
        out[label] = {
            "n_query": int(len(delta)),
            "frac_improved": float((delta > 1e-9).mean()),
            "frac_degraded": float((delta < -1e-9).mean()),
            "frac_tied": float((np.abs(delta) <= 1e-9).mean()),
            "mean_delta": float(delta.mean()) * 100,
            "median_delta": float(np.median(delta)) * 100,
            "gain_from_top_decile": float(np.sort(delta)[-max(1, len(delta) // 10):].sum()
                                          / max(delta.sum(), 1e-9)),
            "cluster_size_mean": float(sizes.mean()),
            "cluster_size_p50": float(np.median(sizes)),
            "cluster_size_max": int(sizes.max()),
            "cluster_size_min": int(sizes.min()),
            "singleton_clusters": int((sizes == 1).sum()),
        }
        print(f"[{label}] improved {out[label]['frac_improved']:.1%}  "
              f"degraded {out[label]['frac_degraded']:.1%}  "
              f"mean ΔAP {out[label]['mean_delta']:+.2f}  "
              f"top-decile share {out[label]['gain_from_top_decile']:.1%}  "
              f"cluster size {out[label]['cluster_size_mean']:.1f} "
              f"(min {out[label]['cluster_size_min']}, max {out[label]['cluster_size_max']})")

    Path("results/journal").mkdir(parents=True, exist_ok=True)
    Path("results/journal/per_query.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
