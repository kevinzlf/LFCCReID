#!/usr/bin/env python3
"""Audit the mAP > Rank-1 inversion on the refined rows.

Under cluster-level ranking a query whose nearest prototype is wrong loses every
true match at once, so Rank-1 = 0 while average precision can still be large if
the correct cluster sits immediately below the wrong one.  That makes mAP > Rank-1
possible, but it is unusual enough that it has to be demonstrated rather than
argued.

This script, on one embedding:
  1. rebuilds the exact distance matrix the tables use at a given lambda,
  2. recomputes per-query AP and rank-1 from scratch, with no shared code, and
  3. cross-checks mAP and CMC against iareid.fast_metrics.

If (3) disagrees, the table is wrong.  If (2) shows large AP on queries with
rank-1 = 0, the inversion is real and is a property of cluster-level ranking.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

from iareid.fast_metrics import eval_fast          # noqa: E402
from compose_aqe_gpr import kmeans, gpr_terms      # noqa: E402
from postproc_compare import l2                    # noqa: E402


def ap_r1_scratch(D, qp, gp, qc, gc, same_cam):
    """Straightforward per-query AP and rank-1, written independently."""
    nq = D.shape[0]
    aps, r1 = np.zeros(nq), np.zeros(nq)
    for i in range(nq):
        # Market-1501 junk rule: only same-identity AND same-camera is junk;
        # the same person seen by another camera is a true match.
        junk = (gp == qp[i]) & (gc == qc[i])
        keep = ~junk if same_cam else np.ones(len(gp), dtype=bool)
        order = np.argsort(D[i], kind="stable")
        order = order[keep[order]]
        rel = gp[order] == qp[i]
        n_rel = rel.sum()
        if n_rel == 0:
            continue
        hits = np.cumsum(rel)
        prec = hits / (np.arange(len(rel)) + 1)
        aps[i] = (prec * rel).sum() / n_rel
        r1[i] = 1.0 if rel[0] else 0.0
    return aps, r1


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--emb", required=True)
    ap_.add_argument("--label", required=True)
    ap_.add_argument("--lam", type=float, default=1e3)
    ap_.add_argument("--limit", type=int, default=1500,
                     help="queries to audit; the slow loop is O(nq*N log N)")
    args = ap_.parse_args()

    d = np.load(args.emb)
    Fq, Fg = l2(d["feat_q"].astype(np.float32)), l2(d["feat_g"].astype(np.float32))
    qp, gp, qc, gc = d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"]
    K = int(len(np.unique(gp)) * 2)

    C, assign = kmeans(Fg, K, seed=0)
    d_app, d_pro = gpr_terms(Fq, Fg, assign, C)
    D = d_app + args.lam * d_pro

    n = min(args.limit, len(qp))
    Ds, qps, qcs = D[:n], qp[:n], qc[:n]

    # ---- (1) fast path, the one the tables use -------------------------
    cmc, m_fast = eval_fast(Ds, qps, gp, qcs, gc, same_camera_filter=True, max_rank=10)
    # ---- (2) independent recomputation --------------------------------
    aps, r1 = ap_r1_scratch(Ds, qps, gp, qcs, gc, True)
    m_slow, r1_slow = aps.mean(), r1.mean()

    print(f"[{args.label}] lam={args.lam}  n_query={n}")
    print(f"  fast  mAP {m_fast*100:6.2f}  R1 {cmc[0]*100:6.2f}")
    print(f"  audit mAP {m_slow*100:6.2f}  R1 {r1_slow*100:6.2f}")
    dm = abs(m_fast - m_slow) * 100
    dr = abs(cmc[0] - r1_slow) * 100
    print(f"  delta mAP {dm:.4f}  delta R1 {dr:.4f}   "
          f"{'AGREE' if dm < 0.05 and dr < 0.05 else 'MISMATCH'}")

    # ---- (3) where does the AP come from? -----------------------------
    miss = r1 < 0.5
    print(f"\n  queries with rank-1 = 0 : {miss.sum()} ({miss.mean()*100:.1f}%)")
    if miss.any():
        print(f"    their mean AP         : {aps[miss].mean()*100:.2f}")
        print(f"    their AP median       : {np.median(aps[miss])*100:.2f}")
        print(f"    their AP > 0.2 share  : {(aps[miss] > 0.2).mean()*100:.1f}%")
    hit = ~miss
    if hit.any():
        print(f"  queries with rank-1 = 1 : {hit.sum()} ({hit.mean()*100:.1f}%)")
        print(f"    their mean AP         : {aps[hit].mean()*100:.2f}")

    # contiguity: on missed queries, where does the first true match sit?
    first_rank = []
    for i in range(n):
        keep = ~((gp == qps[i]) & (gc == qcs[i]))
        o = np.argsort(Ds[i], kind="stable")
        o = o[keep[o]]
        w = np.where(gp[o] == qps[i])[0]
        if len(w):
            first_rank.append(w[0] + 1)
    first_rank = np.array(first_rank)
    if len(first_rank):
        print(f"\n  first true match at rank: median {np.median(first_rank):.0f}, "
              f"mean {first_rank.mean():.1f}, 90th pct {np.percentile(first_rank, 90):.0f}")
    else:
        print("\n  no true matches survived filtering -- check the protocol")


if __name__ == "__main__":
    main()
