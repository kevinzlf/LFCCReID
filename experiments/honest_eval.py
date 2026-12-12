#!/usr/bin/env python3
"""Honest lambda selection for any cached embedding dump.

Reports, over ten identity splits, the lambda chosen on the calibration half and
the mAP gain measured on the held-out half.  Used to check that the DIFFER result
is not a lucky operating point.

    python experiments/honest_eval.py --emb results/emb_differ/prcc_cc_emb.npz \
        --label differ_prcc --camera-filter true
"""

from __future__ import annotations

import argparse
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--camera-filter", default="true")
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--out", default="results/journal/honest_eval.json")
    args = ap.parse_args()
    filt = args.camera_filter.lower() in ("1", "true", "yes")

    d = np.load(args.emb)
    Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
    q_pid, g_pid, q_cam, g_cam = d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"]
    d_img = 1.0 - Fq @ Fg.T
    C, a = kmeans(Fg, int(len(np.unique(g_pid)) * 2), seed=0)
    dp = cdist(Fq, l2(C))[:, a]
    dp *= float(np.median(d_img) / (np.median(dp) + 1e-9))

    def map_of(dist, rows):
        _, m = eval_distance_matrix(dist[rows], q_pid[rows], g_pid, q_cam[rows], g_cam,
                                    same_camera_filter=filt)
        return float(m) * 100

    allrows = np.arange(len(q_pid))
    base_full = map_of(d_img, allrows)
    full = {lam: map_of(d_img + lam * dp, allrows) for lam in LAMBDAS}
    best_full = max(full, key=full.get)

    ids = np.unique(q_pid)
    gains, lams = [], []
    for s in range(args.splits):
        rng = np.random.default_rng(s)
        perm = rng.permutation(ids)
        calib = set(perm[: len(perm) // 2].tolist())
        cm = np.array([x in calib for x in q_pid])
        held = np.where(~cm)[0]
        best_lam, best = LAMBDAS[0], -1.0
        for lam in LAMBDAS:
            m = map_of(d_img + lam * dp, np.where(cm)[0])
            if m > best:
                best_lam, best = lam, m
        gains.append(map_of(d_img + best_lam * dp, held) - map_of(d_img, held))
        lams.append(best_lam)

    res = {
        "label": args.label,
        "baseline_full": round(base_full, 2),
        "best_lambda_full": best_full,
        "best_full_mAP": round(full[best_full], 2),
        "gain_at_best_full": round(full[best_full] - base_full, 2),
        "honest_gain_mean": round(float(np.mean(gains)), 2),
        "honest_gain_std": round(float(np.std(gains)), 2),
        "chosen_lambdas": lams,
        "sweep": {str(k): round(v, 2) for k, v in full.items()},
    }
    print(json.dumps(res, indent=2))

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev[args.label] = res
    p.write_text(json.dumps(prev, indent=2))


if __name__ == "__main__":
    main()
