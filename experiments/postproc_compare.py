#!/usr/bin/env python3
"""Post-processing comparison: AQE, alpha-QE, k-reciprocal, GPR, on one embedding.

The paper compares k-reciprocal and GPR, but names query expansion in the text
without measuring it.  This script puts every neighbourhood-based method on the
same footing.

Formulas, stated explicitly so the paper can quote them:

  AQE (query expansion, Zhong et al. 2017)
      for a query q with the k nearest gallery items g_1..g_k under cosine
      distance d_i = 1 - <q, g_i>,
          w_i = exp(-d_i) / sum_j exp(-d_j)
          q'  = (q + alpha * sum_i w_i g_i) / (1 + alpha)
      Nothing is learned; k and alpha are set to the published 5 and 3.

  alpha-QE (query-adaptive expansion)
      the same update with alpha chosen per query from the *margin* between the
      nearest neighbour and the k-th neighbour, so that a query whose neighbours
      are ambiguous expands less:
          alpha_i = alpha_max * exp(-beta * (d_1 - d_k) / (d_k + eps))
      This is our reading of the query-adaptive idea; we do not claim it is the
      authors' exact formulation and label it as such wherever it is reported.

  Counter-example test (--selftest)
      On a split where neighbourhoods ARE informative (same clothing), AQE must
      improve mAP.  If it does not, the implementation is wrong and the numbers
      on the cloth-changing split mean nothing.  This runs first and aborts on
      failure.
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
from c3d_kreciprocal import k_reciprocal  # noqa: E402


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def sqdist_to_sim(Fq, Fg):
    """cosine similarity; both inputs are already L2-normalised"""
    return Fq @ Fg.T


def aqe(Fq, Fg, k=5, alpha=3.0):
    """Query expansion: replace q by a weighted average with its k neighbours."""
    S = sqdist_to_sim(Fq, Fg)
    idx = np.argpartition(-S, kth=k, axis=1)[:, :k]
    s = np.take_along_axis(S, idx, axis=1)
    order = np.argsort(-s, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    s = np.take_along_axis(s, order, axis=1)

    d = 1.0 - s                                   # cosine distance
    e = np.exp(-(d - d.min(axis=1, keepdims=True)))
    w = e / (e.sum(axis=1, keepdims=True) + 1e-12)

    newq = Fq.copy()
    for i in range(k):
        newq = newq + alpha * w[:, i:i + 1] * Fg[idx[:, i]]
    newq = newq / (1.0 + alpha)
    return l2(newq), {"k": k, "alpha": alpha}


def aqe_random_neighbours(Fq, Fg, k=5, alpha=3.0, seed=0):
    """Control: the same averaging, but the k blended items are drawn at random.

    If this also improves mAP, then AQE's gain is the generic effect of mixing
    gallery features into the query and says nothing about neighbourhoods.  If it
    does not, AQE is genuinely exploiting informative neighbours.
    """
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.choice(len(Fg), k, replace=False) for _ in range(len(Fq))])
    w = np.full((len(Fq), k), 1.0 / k, dtype=np.float32)
    newq = Fq.copy()
    for i in range(k):
        newq = newq + alpha * w[:, i:i + 1] * Fg[idx[:, i]]
    newq = newq / (1.0 + alpha)
    return l2(newq), {"k": k, "alpha": alpha, "neighbours": "random"}


def alpha_qe(Fq, Fg, k=5, alpha_max=3.0, beta=2.0):
    """Query-adaptive expansion: ambiguous queries expand less."""
    S = sqdist_to_sim(Fq, Fg)
    idx = np.argpartition(-S, kth=k, axis=1)[:, :k]
    s = np.take_along_axis(S, idx, axis=1)
    order = np.argsort(-s, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    s = np.take_along_axis(s, order, axis=1)

    d = 1.0 - s
    margin = d[:, k - 1] - d[:, 0]                 # d_k - d_1, >= 0
    a_i = alpha_max * np.exp(-beta * margin / (d[:, k - 1] + 1e-6))
    a_i = np.clip(a_i, 0.0, alpha_max)[:, None]

    e = np.exp(-(d - d.min(axis=1, keepdims=True)))
    w = e / (e.sum(axis=1, keepdims=True) + 1e-12)

    newq = Fq.copy()
    for i in range(k):
        newq = newq + a_i * w[:, i:i + 1] * Fg[idx[:, i]]
    newq = newq / (1.0 + a_i)
    return l2(newq), {"k": k, "alpha_max": alpha_max, "beta": beta}


def score(D, qp, gp, qc, gc, filt):
    cmc, m = eval_fast(D, qp, gp, qc, gc, same_camera_filter=filt, max_rank=10)
    return {"mAP": round(float(m) * 100, 2),
            "R1": round(float(cmc[0]) * 100, 2),
            "R5": round(float(cmc[4]) * 100, 2),
            "R10": round(float(cmc[9]) * 100, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--camera-filter", default="true")
    ap.add_argument("--selftest", action="store_true",
                    help="abort unless AQE improves mAP on this split")
    ap.add_argument("--out", default="results/journal/postproc.json")
    args = ap.parse_args()

    filt = args.camera_filter.lower() in ("1", "true", "yes")
    d = np.load(args.emb)
    Fq, Fg = l2(d["feat_q"].astype(np.float32)), l2(d["feat_g"].astype(np.float32))
    qp, gp, qc, gc = d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"]
    print(f"[{args.label}] {len(qp)} query / {len(gp)} gallery / "
          f"{len(np.unique(gp))} ids", flush=True)

    res = {"label": args.label, "camera_filter": filt, "methods": {}}

    def record(name, D, info=None):
        r = score(D, qp, gp, qc, gc, filt)
        if info:
            r["params"] = info
        res["methods"][name] = r
        print(f"  {name:28s} mAP {r['mAP']:6.2f}  R1 {r['R1']:6.2f}", flush=True)
        return r

    base = record("none", 1.0 - sqdist_to_sim(Fq, Fg))

    # ---- counter-example gate -------------------------------------------
    qa, info = aqe(Fq, Fg, 5, 3.0)
    r_aqe = record("AQE (k=5, alpha=3)", 1.0 - sqdist_to_sim(qa, Fg), info)

    if args.selftest:
        ok = r_aqe["mAP"] > base["mAP"]
        print(f"  [gate] AQE must improve this split: "
              f"{base['mAP']:.2f} -> {r_aqe['mAP']:.2f}  "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            print("  [gate] ABORT: the implementation is wrong, numbers below "
                  "would be meaningless", flush=True)
            sys.exit(1)

    # ---- the rest --------------------------------------------------------
    qb, info_b = aqe(Fq, Fg, 10, 3.0)
    record("AQE (k=10, alpha=3)", 1.0 - sqdist_to_sim(qb, Fg), info_b)

    qc_, info_c = alpha_qe(Fq, Fg, 5, 3.0, 2.0)
    record("alpha-QE (ours impl.)", 1.0 - sqdist_to_sim(qc_, Fg), info_c)

    # ---- the control that decides what AQE's gain actually means ----------
    qr, info_r = aqe_random_neighbours(Fq, Fg, 5, 3.0, seed=0)
    record("AQE w/ RANDOM neighbours", 1.0 - sqdist_to_sim(qr, Fg), info_r)

    D_kr = k_reciprocal(Fq, Fg, k1=20, k2=6, lambda_value=0.3)
    record("k-reciprocal (k1=20,k2=6)", D_kr)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev[args.label] = res
    out.write_text(json.dumps(prev, indent=2))
    print(f"[dump] {out}", flush=True)


if __name__ == "__main__":
    main()
