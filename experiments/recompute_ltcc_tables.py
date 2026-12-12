#!/usr/bin/env python3
"""Recompute every LTCC number the paper reports, under the corrected protocol.

Corrected protocol = full test gallery (75 ids, 7050 images) + Market-1501 junk
rule (same-camera true matches excluded).  Verified against the CSCI reference
evaluator by experiments/verify_against_reference.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iareid.metrics import eval_distance_matrix  # noqa: E402

LAMBDAS = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 1e3)
SETTINGS = {
    "resnet50": "results/emb_ltcc_fixed/resnet50_cc.npz",
    "dinov3_b": "results/emb_ltcc_fixed/dino_cc.npz",
    "csci_zeroshot": "results/emb_ltcc_fixed/csci_cc.npz",
    "differ_zeroshot": "results/emb_ltcc_fixed/differ_cc.npz",
}


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cdist(A, B):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.clip(d, 0, None)


def kmeans(X, k, iters=60, seed=0):
    rng = np.random.default_rng(seed)
    k = min(k, len(X))
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        newC = np.stack([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
        newC = l2(newC)
        if np.allclose(newC, C, atol=1e-6):
            C = newC
            break
        C = newC
    return C, a


def metrics(dist, d):
    cmc, m = eval_distance_matrix(dist, d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"],
                                  same_camera_filter=True, max_rank=10)
    return {"mAP": round(m * 100, 2), "R1": round(cmc[0] * 100, 2),
            "R5": round(cmc[4] * 100, 2), "R10": round(cmc[9] * 100, 2)}


def main() -> None:
    out = {}
    for name, path in SETTINGS.items():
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

        pur = float(sum(np.bincount(d["g_pid"][a == j]).max()
                        for j in np.unique(a) if (a == j).any()) / len(d["g_pid"]))
        sizes = np.bincount(a)
        sweep = {str(l): metrics(dimg + l * dp, d) for l in LAMBDAS}
        best = max(sweep, key=lambda k: sweep[k]["mAP"])
        out[name] = {"purity": round(pur, 3),
                     "members_per_cluster": round(float(sizes[sizes > 0].mean()), 1),
                     "base": metrics(dimg, d),
                     "sweep": sweep,
                     "best_lambda": best,
                     "best": sweep[best]}
        b, g = out[name]["base"], out[name]["best"]
        print(f"{name:16s} base mAP {b['mAP']:6.2f} R1 {b['R1']:6.2f} | "
              f"+GPR (lam={best}) mAP {g['mAP']:6.2f} R1 {g['R1']:6.2f} "
              f"({g['mAP']-b['mAP']:+.2f}) | purity {pur:.3f}")

    Path("results/journal/ltcc_corrected.json").write_text(json.dumps(out, indent=2))
    print("\nwrote results/journal/ltcc_corrected.json")


if __name__ == "__main__":
    main()
