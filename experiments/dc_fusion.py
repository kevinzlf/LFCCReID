#!/usr/bin/env python3
"""Rank fusion instead of score fusion, on DeepChange val.

Linear score blending needs the two distances on a comparable scale and, as the
paper shows, trades mAP against the CMC ranks.  Reciprocal rank fusion combines the
two *orderings*, which is scale-free and may not inherit that trade-off.

    rrf(q,g) = 1/(k + rank_app(q,g)) + w/(k + rank_proto(q,g))
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iareid.fast_metrics import eval_fast  # noqa: E402


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def kmeans(X, k, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    k = min(k, len(X))
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        nC = np.stack([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
        nC = l2(nC)
        if np.allclose(nC, C, atol=1e-6):
            C = nC
            break
        C = nC
    return C, a


def main() -> None:
    split = os.environ.get("DC_SPLIT", "val")
    d = np.load(f"results/emb_deepchange/{split}_zeroshot.npz")
    Fq = l2(d["feat_q"].astype(np.float32))
    Fg = l2(d["feat_g"].astype(np.float32))
    qp, gp, qc, gc = d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"]
    B = Fq @ Fg.T
    dimg = (1.0 - B).astype(np.float32)

    C, a = kmeans(Fg, int(len(np.unique(gp)) * 2), seed=0)
    A = Fq @ l2(C).astype(np.float32).T
    dproto = (1.0 - A[:, a]).astype(np.float32)

    out = {}
    for k in (10, 60):
        for w in (0.5, 1.0, 1.5, 2.0):
            # ranks in [0, G-1]; smaller score is better, so negate for fusion
            r_app = np.argsort(np.argsort(dimg, axis=1), axis=1)
            r_pro = np.argsort(np.argsort(dproto, axis=1), axis=1)
            fused = -(1.0 / (k + r_app) + w / (k + r_pro))
            cmc, m = eval_fast(fused, qp, gp, qc, gc, same_camera_filter=True, max_rank=10)
            key = f"rrf_k{k}_w{w}"
            out[key] = {"mAP": round(float(m) * 100, 2), "R1": round(float(cmc[0]) * 100, 2),
                        "R5": round(float(cmc[4]) * 100, 2), "R10": round(float(cmc[9]) * 100, 2)}
            print(f"{key:16s} mAP {m*100:6.2f} R1 {cmc[0]*100:6.2f} "
                  f"R5 {cmc[4]*100:6.2f} R10 {cmc[9]*100:6.2f}", flush=True)

    # reference: the linear blend at its best point
    for lam in (3.0, 20.0):
        cmc, m = eval_fast(dimg + lam * dproto, qp, gp, qc, gc,
                           same_camera_filter=True, max_rank=10)
        out[f"linear_l{lam:g}"] = {"mAP": round(float(m) * 100, 2),
                                   "R1": round(float(cmc[0]) * 100, 2),
                                   "R5": round(float(cmc[4]) * 100, 2),
                                   "R10": round(float(cmc[9]) * 100, 2)}
        print(f"linear lam={lam:<5g}   mAP {m*100:6.2f} R1 {cmc[0]*100:6.2f} "
              f"R5 {cmc[4]*100:6.2f} R10 {cmc[9]*100:6.2f}", flush=True)

    Path(f"results/journal/dc_fusion_{split}.json").write_text(json.dumps(out, indent=2))
    best = max(out.items(), key=lambda kv: kv[1]["mAP"])
    print(f"\nBEST {best[0]}: {best[1]}")


if __name__ == "__main__":
    main()
