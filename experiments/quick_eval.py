#!/usr/bin/env python3
"""Fast evaluation: one clustering, one lambda sweep, full protocol only.

Used when the box is loaded and the ten-split honest evaluation is too slow.  It
reports the operating point and the sweep; the identity-split version can follow.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iareid.fast_metrics import eval_fast  # noqa: E402

LAMBDAS = (0.0, 1.0, 3.0, 20.0, 1e3)


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cdist(A, B):
    """Euclidean distance, matching ||f_q - mu||_2 in Eq. (score).

    This previously returned the *squared* distance while the appearance term is
    a linear 1 - cos, so intermediate lambdas mixed a squared prototype term with
    a linear appearance term.  At lambda = 1000 the prototype dominates and the
    ordering is unaffected, which is why the headline numbers never showed it; the
    lambda = 1, 3 and 20 columns did.
    """
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.sqrt(np.clip(d, 0, None))


def kmeans(X, k, iters=40, seed=0):
    rng = np.random.default_rng(seed)
    k = min(k, len(X))
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        # Vectorised centroid update.  The obvious `[X[a == j].mean(0) for j in
        # range(k)]` rescans all N points once per cluster, which is O(k*N) Python
        # work per iteration; at DeepChange scale (k=2242, N=62956) that alone took
        # hours.  bincount + np.add.at is the same arithmetic in one C pass.
        sums = np.zeros((k, X.shape[1]), dtype=X.dtype)
        np.add.at(sums, a, X)
        counts = np.bincount(a, minlength=k).astype(X.dtype)
        empty = counts == 0
        newC = sums / np.maximum(counts, 1.0)[:, None]
        if empty.any():
            newC[empty] = C[empty]
        newC = l2(newC)
        if np.allclose(newC, C, atol=1e-6):
            C = newC
            break
        C = newC
    return C, a


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--camera-filter", default="true")
    ap.add_argument("--out", default="results/journal/quick_eval.json")
    ap.add_argument("--query-stride", type=int, default=1,
                    help="keep every Nth query; for datasets too large to sweep "  
                         "at full size on a loaded CPU (recorded in the json)")
    args = ap.parse_args()
    filt = args.camera_filter.lower() in ("1", "true", "yes")

    d = np.load(args.emb)
    Fq = l2(d["feat_q"].astype(np.float32))
    Fg = l2(d["feat_g"].astype(np.float32))
    qp, gp, qc, gc = d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"]
    if args.query_stride > 1:
        keep = np.arange(0, len(qp), args.query_stride)
        Fq, qp, qc = Fq[keep], qp[keep], qc[keep]
        print(f"[stride {args.query_stride}] evaluating {len(qp)} of {d['feat_q'].shape[0]} queries", flush=True)
    dimg = (1.0 - Fq @ Fg.T).astype(np.float32)

    C, a = kmeans(Fg, int(len(np.unique(gp)) * 2), seed=0)
    dp = cdist(Fq, l2(C).astype(np.float32))[:, a].astype(np.float32)
    dp *= float(np.median(dimg) / (np.median(dp) + 1e-9))
    # Market-1501 keeps distractor images in the gallery with pid = -1 (and junk
    # with pid = 0).  They can never be a true match and are correctly left in the
    # ranking as distractors, but bincount rejects negative ids, so purity is
    # computed over the labelled part only.
    real = gp > 0
    pur = (float(sum(np.bincount(gp[real][a[real] == j]).max()
                     for j in np.unique(a[real]) if (a[real] == j).any()) / real.sum())
           if real.any() else 0.0)
    sizes = np.bincount(a)

    res = {"label": args.label, "camera_filter": filt,
           "query_stride": args.query_stride,
           "n_query": int(len(qp)), "n_gallery": int(len(gp)),
           "gallery_ids": int(len(np.unique(gp))),
           "members_per_cluster": round(float(sizes[sizes > 0].mean()), 1),
           "purity": round(pur, 3), "sweep": {}}
    for lam in LAMBDAS:
        cmc, m = eval_fast(dimg + lam * dp, qp, gp, qc, gc,
                           same_camera_filter=filt, max_rank=10)
        res["sweep"][str(lam)] = {"mAP": round(float(m) * 100, 2),
                                  "R1": round(float(cmc[0]) * 100, 2),
                                  "R5": round(float(cmc[4]) * 100, 2),
                                  "R10": round(float(cmc[9]) * 100, 2)}
        print(f"  lam {lam:<7g} mAP {m*100:6.2f} R1 {cmc[0]*100:6.2f} "
              f"R5 {cmc[4]*100:6.2f} R10 {cmc[9]*100:6.2f}", flush=True)

    base = res["sweep"]["0.0"]
    best = max(res["sweep"].items(), key=lambda kv: kv[1]["mAP"])
    res["best_lambda"], res["best"] = best[0], best[1]
    res["gain"] = round(best[1]["mAP"] - base["mAP"], 2)
    print(f"[{args.label}] base {base['mAP']:.2f} -> best {best[1]['mAP']:.2f} "
          f"(lam={best[0]}, {res['gain']:+.2f})  purity {pur:.3f} "
          f"m/cluster {res['members_per_cluster']}")

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev[args.label] = res
    p.write_text(json.dumps(prev, indent=2))


if __name__ == "__main__":
    main()
