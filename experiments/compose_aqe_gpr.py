#!/usr/bin/env python3
"""Does query expansion compose with gallery prototype refinement?

AQE and GPR act on opposite ends of the pipeline: AQE rewrites the *query* using
its nearest gallery items, GPR rewrites the *gallery* by clustering it.  If they
compose, the combination should beat either alone; if they overlap, it will not.

Reported for every row, on every split:
    none                          the encoder alone
    AQE (k=5)                     query side only
    GPR (best lambda)             gallery side only
    AQE + GPR (best lambda)       both
    AQE-random + GPR              control: the query rewrite carries no information

The control matters.  If random-neighbour expansion plus GPR matches real
expansion plus GPR, then whatever AQE contributes is not neighbourhood
information, and the "composition" claim is empty.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

from iareid.fast_metrics import eval_fast  # noqa: E402
from postproc_compare import aqe, aqe_random_neighbours, l2, sqdist_to_sim  # noqa: E402


def kmeans(X, k, iters=40, seed=0):
    rng = np.random.default_rng(seed)
    k = min(k, len(X))
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        sums = np.zeros((k, X.shape[1]), dtype=X.dtype)
        np.add.at(sums, a, X)
        counts = np.bincount(a, minlength=k).astype(X.dtype)
        newC = sums / np.maximum(counts, 1.0)[:, None]
        empty = counts == 0
        if empty.any():
            newC[empty] = C[empty]
        newC = l2(newC)
        if np.allclose(newC, C, atol=1e-6):
            C = newC
            break
        C = newC
    return C, a


def gpr_terms(Fq, Fg, assign, C):
    """Returns (d_app, d_proto) with the prototype term scaled to the same units.

    Both operands are L2-normalised, so the Euclidean distance is
    sqrt(2 - 2 cos); building the (nq, K, d) broadcast array instead would need
    several GB and buys nothing.
    """
    d_app = 1.0 - sqdist_to_sim(Fq, Fg)
    cos = sqdist_to_sim(Fq, l2(C))                       # (nq, K)
    d_pro = np.sqrt(np.maximum(2.0 - 2.0 * cos, 0.0))[:, assign]
    scale = float(np.median(d_app) / (np.median(d_pro) + 1e-9))
    return d_app.astype(np.float32), (d_pro * scale).astype(np.float32)


def score(D, qp, gp, qc, gc, filt):
    cmc, m = eval_fast(D, qp, gp, qc, gc, same_camera_filter=filt, max_rank=10)
    return {"mAP": round(float(m) * 100, 2), "R1": round(float(cmc[0]) * 100, 2),
            "R5": round(float(cmc[4]) * 100, 2), "R10": round(float(cmc[9]) * 100, 2)}


LAMBDAS = (0.0, 0.5, 1.0, 3.0, 10.0, 20.0, 100.0, 1e3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--camera-filter", default="true")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=3.0)
    ap.add_argument("--clusters", type=float, default=2.0,
                    help="cluster count as a multiple of the gallery identity count")
    ap.add_argument("--out", default="results/journal/compose.json")
    args = ap.parse_args()

    filt = args.camera_filter.lower() in ("1", "true", "yes")
    d = np.load(args.emb)
    Fq, Fg = l2(d["feat_q"].astype(np.float32)), l2(d["feat_g"].astype(np.float32))
    qp, gp, qc, gc = d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"]
    n_ids = len(np.unique(gp))
    K = int(n_ids * args.clusters)
    print(f"[{args.label}] {len(qp)} query / {len(gp)} gallery / {n_ids} ids / K={K}",
          flush=True)

    res = {"label": args.label, "K": K, "k": args.k, "alpha": args.alpha,
           "camera_filter": filt, "rows": {}}

    # one clustering, shared by every gallery-side row so the comparison isolates
    # the query transform rather than re-running k-means with a different seed
    C, assign = kmeans(Fg, K, seed=0)

    def run(tag, Fq_used):
        d_app, d_pro = gpr_terms(Fq_used, Fg, assign, C)
        sweep = {}
        for lam in LAMBDAS:
            sweep[str(lam)] = score(d_app + lam * d_pro, qp, gp, qc, gc, filt)
        best = max(sweep.items(), key=lambda kv: kv[1]["mAP"])
        res["rows"][tag] = {"sweep": sweep, "best_lambda": best[0], "best": best[1]}
        print(f"  {tag:24s} none {sweep['0.0']['mAP']:6.2f} | "
              f"best {best[1]['mAP']:6.2f} @lam={best[0]:<5s} "
              f"({best[1]['mAP'] - sweep['0.0']['mAP']:+.2f})", flush=True)
        return sweep, best

    run("plain", Fq)
    Fq_aqe, _ = aqe(Fq, Fg, args.k, args.alpha)
    run("AQE", Fq_aqe)
    Fq_rnd, _ = aqe_random_neighbours(Fq, Fg, args.k, args.alpha, seed=0)
    run("AQE-random", Fq_rnd)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev[args.label] = res
    out.write_text(json.dumps(prev, indent=2))
    print(f"[dump] {out}", flush=True)


if __name__ == "__main__":
    main()
