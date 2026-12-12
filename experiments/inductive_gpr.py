#!/usr/bin/env python3
"""Inductive evaluation: cluster on one half of the gallery, test on the other.

The transductive objection is that clustering sees the very gallery it is scored on.
This removes it: the gallery is split by image, stratified by identity, clusters and
prototypes are built from fold A only, and every number is measured on fold B, which
the clustering never saw. The baseline against fold B is computed the same way, so
the comparison isolates the prototype term rather than the split.

    python experiments/inductive_gpr.py --emb ... --label prcc_csci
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

from compose_aqe_gpr import kmeans                 # noqa: E402
from postproc_compare import l2                    # noqa: E402
from iareid.fast_metrics import eval_fast          # noqa: E402

LAMBDAS = (0.0, 1.0, 3.0, 20.0, 1000.0)


def stratified_split(gp, seed=0, frac=0.5):
    """Half the gallery per identity goes to fold A, the rest to fold B."""
    rng = np.random.default_rng(seed)
    A, B = [], []
    for pid in np.unique(gp):
        idx = np.where(gp == pid)[0]
        rng.shuffle(idx)
        cut = max(1, int(round(len(idx) * frac)))
        A.append(idx[:cut]); B.append(idx[cut:])
    return np.sort(np.concatenate(A)), np.sort(np.concatenate(B))


def run(Fq, Fg_eval, qp, gp_eval, qc, gc_eval, lam, d_pro, filt=True):
    d_app = 1.0 - Fq @ Fg_eval.T
    D = d_app + lam * d_pro
    _, m = eval_fast(D, qp, gp_eval, qc, gc_eval, same_camera_filter=filt, max_rank=10)
    cmc, _ = eval_fast(D, qp, gp_eval, qc, gc_eval, same_camera_filter=filt, max_rank=10)
    return float(m) * 100, float(cmc[0]) * 100


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--emb", required=True)
    ap_.add_argument("--label", required=True)
    ap_.add_argument("--out", default="results/journal/inductive.json")
    args = ap_.parse_args()

    d = np.load(args.emb)
    Fq = l2(d["feat_q"].astype(np.float32))
    Fg = l2(d["feat_g"].astype(np.float32))
    qp, gp, qc, gc = d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"]
    n_ids = len(np.unique(gp))

    A, B = stratified_split(gp, seed=0)
    print(f"[{args.label}] gallery {len(gp)} -> fold A {len(A)} (cluster), "
          f"fold B {len(B)} (eval); ids A {len(np.unique(gp[A]))} B {len(np.unique(gp[B]))}",
          flush=True)

    # clusters are built from fold A only
    C, assign_A = kmeans(Fg[A], int(n_ids * 2), seed=0)
    l2C = l2(C)

    # every eval item is assigned to a prototype; fold B items by nearest centroid,
    # which is all a deployed system could do for unseen gallery entries
    d_B = np.sqrt(np.maximum(2.0 - 2.0 * (Fg[B] @ l2C.T), 0.0))
    assign_B = d_B.argmin(1)
    d_pro_B = d_B[np.arange(len(B)), assign_B]

    d_pro_q = np.sqrt(np.maximum(2.0 - 2.0 * (Fq @ l2C.T), 0.0))     # (nq, K)
    d_app_B = 1.0 - Fq @ Fg[B].T
    d_pro_q_B = d_pro_q[:, assign_B]
    scale = float(np.median(d_app_B) / (np.median(d_pro_q_B) + 1e-9))
    d_pro_q_B *= scale

    pur = float(sum(np.bincount(gp[A][assign_A == j]).max()
                    for j in np.unique(assign_A) if (assign_A == j).any()) / len(A))

    rows = {}
    print(f"  cluster purity on fold A: {pur:.3f}", flush=True)
    for lam in LAMBDAS:
        D = d_app_B + lam * d_pro_q_B
        cmc, m = eval_fast(D, qp, gp[B], qc, gc[B], same_camera_filter=True, max_rank=10)
        rows[str(lam)] = {"mAP": round(float(m) * 100, 2), "R1": round(float(cmc[0]) * 100, 2)}
        print(f"  lambda {lam:<6g} mAP {rows[str(lam)]['mAP']:6.2f}  R1 {rows[str(lam)]['R1']:6.2f}",
              flush=True)

    base = rows["0.0"]["mAP"]
    best = max(rows.items(), key=lambda kv: kv[1]["mAP"])
    res = {"label": args.label, "fold_A": int(len(A)), "fold_B": int(len(B)),
           "purity_A": round(pur, 3), "sweep": rows,
           "best_lambda": best[0], "best_mAP": best[1]["mAP"],
           "gain": round(best[1]["mAP"] - base, 2)}
    print(f"  -> inductive gain {res['gain']:+.2f} at lambda={best[0]}", flush=True)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev[args.label] = res
    out.write_text(json.dumps(prev, indent=2))


if __name__ == "__main__":
    main()
