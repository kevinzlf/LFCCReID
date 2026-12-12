#!/usr/bin/env python3
"""How the gain depends on images per identity in the gallery.

The variance argument predicts that the centroid's nuisance variance falls as
1/m.  This script subsamples the gallery to m images per identity and measures
the GPR gain, which turns that prediction into a measurement and explains why
CCVID (2.4 images per cluster) does not benefit.

    python experiments/gallery_size_curve.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iareid.metrics import eval_distance_matrix  # noqa: E402

MS = (1, 2, 4, 8, 16, 32, 0)  # 0 means keep all


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cdist(A, B):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.sqrt(np.clip(d, 0, None))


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
        "prcc_csci": ("results/emb_csci/cc_emb_epoch0.npz", True, 1e3),
        # was appearance_ltcc/seed0 (gallery 6019, the old filtered gallery) with
        # no same-camera filter and lambda=1.5; the main results use the full
        # 7050-image gallery, the filter on, and the calibrated lambda.
        "ltcc_resnet50": ("results/emb_ltcc_fixed/resnet50_cc.npz", True, 1e3),
        "ccvid_zeroshot": ("results/emb_csci/ccvid_zeroshot.npz", True, 1e3),
    }
    out = {}
    for label, (path, filt, lam) in configs.items():
        p = Path(path)
        if not p.exists():
            continue
        d = np.load(p)
        Fq = l2(d["feat_q"].astype(np.float64))
        Fgall = l2(d["feat_g"].astype(np.float64))
        gp_all = d["g_pid"]
        rows = []
        for m in MS:
            rng = np.random.default_rng(0)
            if m == 0:
                keep = np.arange(len(gp_all))
            else:
                keep = []
                for pid in np.unique(gp_all):
                    idx = np.where(gp_all == pid)[0]
                    take = min(m, len(idx))
                    keep.extend(rng.choice(idx, take, replace=False).tolist())
                keep = np.array(sorted(keep))
            Fg, gp = Fgall[keep], gp_all[keep]
            d_img = 1.0 - Fq @ Fg.T
            C, a = kmeans(Fg, int(len(np.unique(gp)) * 2), seed=0)
            dp = cdist(Fq, l2(C))[:, a]
            dp *= float(np.median(d_img) / (np.median(dp) + 1e-9))
            _, m0 = eval_distance_matrix(d_img, d["q_pid"], gp, d["q_cam"], d["g_cam"][keep],
                                         same_camera_filter=filt)
            _, m1 = eval_distance_matrix(d_img + lam * dp, d["q_pid"], gp, d["q_cam"],
                                         d["g_cam"][keep], same_camera_filter=filt)
            per_id = len(gp) / max(len(np.unique(gp)), 1)
            rows.append({"m": m, "gallery": int(len(gp)), "per_id": round(per_id, 1),
                         "base": round(float(m0) * 100, 2),
                         "gpr": round(float(m1) * 100, 2),
                         "gain": round(float(m1 - m0) * 100, 2)})
            print(f"[{label}] m={m:>2} gal={len(gp):5d} base={m0*100:6.2f} "
                  f"+GPR={m1*100:6.2f} gain={(m1-m0)*100:+6.2f}")
        out[label] = rows
    Path("results/journal/gallery_size.json").write_text(json.dumps(out, indent=2))
    print("wrote results/journal/gallery_size.json")


if __name__ == "__main__":
    main()
