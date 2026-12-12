#!/usr/bin/env python3
"""Independent check of the mAP-up / CMC-down result.

Nothing here imports the project's metric code: AP and CMC are re-derived from
scratch so that a bug in `iareid.metrics` cannot produce the same wrong answer
twice.  We also test a falsifiable prediction of the cluster-block explanation:

    if the ranking is decided by the nearest cluster, then for every query
        Rank-1 hit  ==  Rank-10 hit  ==  [the nearest cluster is the true one]
    so R1 and R10 must coincide, and both must equal the fraction of queries
    whose nearest prototype carries the true identity.

If that identity holds to within rounding, the CMC collapse is a property of the
method, not of the evaluator.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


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


def independent_metrics(dist, q_pid, g_pid):
    """AP and CMC written from scratch, one query at a time.

    PRCC's query and gallery cameras are disjoint, so no junk filtering is
    needed here; we assert that instead of assuming it.
    """
    n_q, n_g = dist.shape
    aps, r1, r5, r10 = [], [], [], []
    for i in range(n_q):
        order = np.argsort(dist[i], kind="stable")   # stable: ties keep index order
        hits = (g_pid[order] == q_pid[i])
        n_pos = hits.sum()
        if n_pos == 0:
            continue
        # AP: mean of precision@k over the positions of the true matches
        pos = np.flatnonzero(hits) + 1              # 1-based ranks of the hits
        prec = np.arange(1, len(pos) + 1) / pos
        aps.append(prec.mean())
        r1.append(bool(hits[0]))
        r5.append(bool(hits[:5].any()))
        r10.append(bool(hits[:10].any()))
    return {
        "mAP": 100 * float(np.mean(aps)),
        "R1": 100 * float(np.mean(r1)),
        "R5": 100 * float(np.mean(r5)),
        "R10": 100 * float(np.mean(r10)),
    }


def main() -> None:
    cases = [("DIFFER/PRCC", "results/emb_differ/prcc_cc_emb.npz", 1e3),
             ("CSCI/PRCC", "results/emb_csci/cc_emb_epoch0.npz", 1e3)]

    for name, path, lam in cases:
        if not Path(path).exists():
            print(f"[skip] {name}")
            continue
        d = np.load(path)
        Fq = l2(d["feat_q"].astype(np.float64))
        Fg = l2(d["feat_g"].astype(np.float64))
        q_pid, g_pid = d["q_pid"], d["g_pid"]
        assert set(d["q_cam"].tolist()).isdisjoint(set(d["g_cam"].tolist())), \
            "query and gallery cameras overlap; junk filtering would be needed"

        dimg = 1.0 - Fq @ Fg.T
        C, a = kmeans(Fg, int(len(np.unique(g_pid)) * 2), seed=0)
        Cn = l2(C)
        dp = cdist(Fq, Cn)[:, a]
        dp *= float(np.median(dimg) / (np.median(dp) + 1e-9))

        print(f"\n=== {name} (independent implementation) ===")
        for tag, dist in (("baseline", dimg), (f"+GPR (lam={lam:g})", dimg + lam * dp)):
            m = independent_metrics(dist, q_pid, g_pid)
            print(f"  {tag:18s} mAP {m['mAP']:6.2f}  R1 {m['R1']:6.2f}  "
                  f"R5 {m['R5']:6.2f}  R10 {m['R10']:6.2f}")

        # Falsifiable prediction.  With a large lambda the score is decided by
        # the cluster, so the top-1 gallery item belongs to the nearest
        # *non-empty* cluster, and a query scores a Rank-k hit only if that
        # cluster is the true one and its block starts within k.
        score = dimg + lam * dp
        top1 = score.argmin(1)
        pid_of = {}
        for j in range(len(Cn)):
            members = g_pid[a == j]
            if len(members):
                pid_of[j] = np.bincount(members).argmax()
        top_cluster = a[top1]
        pred_ok = np.array([pid_of[j] == q_pid[i] for i, j in enumerate(top_cluster)])
        print(f"  P(top-1 sits in a cluster carrying the true identity) = "
              f"{100 * pred_ok.mean():.2f}")
        print(f"  measured R1 under the same score = "
              f"{100 * float((g_pid[top1] == q_pid).mean()):.2f}")

        # how far past rank 10 does the true block start when the top cluster is wrong?
        first_hit = np.array([np.flatnonzero(g_pid[np.argsort(score[i], kind='stable')]
                                             == q_pid[i])[:1].tolist() + [10**6]
                              for i in range(len(q_pid))])[:, 0] + 1
        wrong = ~pred_ok
        print(f"  queries whose top cluster is wrong: {int(wrong.sum())}")
        if wrong.any():
            print(f"    their true match's median rank = {np.median(first_hit[wrong]):.0f}, "
                  f"share beyond rank 10 = {100 * float((first_hit[wrong] > 10).mean()):.1f}%")
        print(f"    -> predicts R10 ~= P(top cluster correct) + small correction, "
              f"measured R10 = {100 * float((first_hit <= 10).mean()):.2f}")

        # and under the baseline, where does the true match sit for those same queries?
        base_first = np.array([np.flatnonzero(g_pid[np.argsort(dimg[i], kind='stable')]
                                              == q_pid[i])[:1].tolist() + [10**6]
                               for i in range(len(q_pid))])[:, 0] + 1
        if wrong.any():
            print(f"  for those same queries under the baseline: "
                  f"share within rank 10 = {100 * float((base_first[wrong] <= 10).mean()):.1f}%")
        print(f"  baseline R10 = {100 * float((base_first <= 10).mean()):.2f} (check)")


if __name__ == "__main__":
    main()
