#!/usr/bin/env python3
"""Per-query Rank-1 and AP changes between the baseline and the refined ranking.

The paper reports a Rank-1 change alongside the mAP change and attributes the
former to either a cluster picking the wrong member or a competing cluster
outranking the correct one.  Those attributions have to come from per-query data,
so this script recomputes them: it evaluates the same queries with and without the
prototype term, counts gains and losses, and bootstraps the mean change.

    python experiments/rank1_churn.py --emb ... --label prcc_csci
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

from compose_aqe_gpr import kmeans, gpr_terms   # noqa: E402
from postproc_compare import l2                 # noqa: E402


def per_query(D, qp, gp, qc, gc, same_cam=True):
    nq = D.shape[0]
    ap = np.zeros(nq); r1 = np.zeros(nq); first = np.zeros(nq, dtype=int)
    for i in range(nq):
        junk = (gp == qp[i]) & (gc == qc[i]) if same_cam else np.zeros(len(gp), bool)
        keep = ~junk
        order = np.argsort(D[i], kind="stable")
        order = order[keep[order]]
        rel = gp[order] == qp[i]
        nr = rel.sum()
        if nr == 0:
            continue
        hits = np.cumsum(rel)
        prec = hits / (np.arange(len(rel)) + 1)
        ap[i] = (prec * rel).sum() / nr
        r1[i] = 1.0 if rel[0] else 0.0
        first[i] = int(np.argmax(rel)) + 1 if rel.any() else 10 ** 9
    return ap, r1, first


def boot(v, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(v), (n, len(v)), replace=True)
    m = v[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--emb", required=True)
    ap_.add_argument("--label", required=True)
    ap_.add_argument("--lam", type=float, default=1000.0)
    ap_.add_argument("--out", default="results/journal/rank1_churn.json")
    args = ap_.parse_args()

    d = np.load(args.emb)
    Fq, Fg = l2(d["feat_q"].astype(np.float32)), l2(d["feat_g"].astype(np.float32))
    qp, gp, qc, gc = d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"]
    K = int(len(np.unique(gp)) * 2)
    C, assign = kmeans(Fg, K, seed=0)
    d_app, d_pro = gpr_terms(Fq, Fg, assign, C)

    ap0, r10, f0 = per_query(d_app, qp, gp, qc, gc)
    ap1, r11, f1 = per_query(d_app + args.lam * d_pro, qp, gp, qc, gc)

    gain = int(((r11 == 1) & (r10 == 0)).sum())
    loss = int(((r10 == 1) & (r11 == 0)).sum())

    # Attribute each lost rank-1.  The question is whether the cluster that now
    # holds the top-1 is the one that holds most of the query's true matches:
    # if it is, the cluster was found but ranked a wrong member first
    # (impurity); if it is not, a competing cluster displaced the correct one.
    impurity = wrong = 0
    D1 = d_app + args.lam * d_pro
    for i in range(len(qp)):
        if not (r10[i] == 1 and r11[i] == 0):
            continue
        junk = (gp == qp[i]) & (gc == qc[i])
        keep = ~junk
        # cluster that carries the most true matches for this query
        true_idx = np.where(keep & (gp == qp[i]))[0]
        if len(true_idx) == 0:
            continue
        major = np.bincount(assign[true_idx]).argmax()
        o1 = np.argsort(D1[i], kind="stable")
        o1 = o1[keep[o1]]
        if assign[o1[0]] == major:
            impurity += 1
        else:
            wrong += 1

    r = {"label": args.label, "lam": args.lam, "n_query": int(len(qp)),
         "d_mAP": round(float((ap1 - ap0).mean()) * 100, 2),
         "d_mAP_ci": [round(x * 100, 2) for x in boot(ap1 - ap0)],
         "d_R1": round(float((r11 - r10).mean()) * 100, 2),
         "d_R1_ci": [round(x * 100, 2) for x in boot(r11 - r10)],
         "gained": gain, "lost": loss, "impurity": impurity, "wrong_cluster": wrong,
         "loss_first_rank_median": int(np.median(f1[(r10 == 1) & (r11 == 0)]))
         if loss else 0,
         "loss_beyond_20": int((f1[(r10 == 1) & (r11 == 0)] > 20).sum()) if loss else 0}
    print(json.dumps(r, indent=1))
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev[args.label] = r
    out.write_text(json.dumps(prev, indent=2))


if __name__ == "__main__":
    main()
