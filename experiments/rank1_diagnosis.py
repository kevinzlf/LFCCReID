#!/usr/bin/env python3
"""Why does Rank-1 drop when mAP rises?

Implements four diagnostics that can falsify the mechanism claimed in the paper:

1. paired bootstrap over queries, so a Rank-1 delta is reported with a CI rather
   than as a bare difference;
2. a tie census: with a large lambda every member of a cluster receives the same
   prototype distance, so how many gallery items tie at the top-1 distance;
3. for queries that lose rank-1, where the true match goes, and whether the new
   top-1 sits in the *same cluster* as the true match (which would locate the
   loss in cluster impurity rather than in the scoring rule);
4. a rank-1-vs-lambda curve: if the loss is caused by cluster-level ties, a
   smaller lambda must preserve rank-1 better.

    python experiments/rank1_diagnosis.py
"""

from __future__ import annotations

import json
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


def masked(dist, q_pid, g_pid, q_cam, g_cam, filt):
    """Distance matrix with the same-camera exclusion applied by +inf."""
    d = dist.copy()
    if filt:
        for i in range(len(q_pid)):
            m = (g_cam == q_cam[i]) & (g_pid == q_pid[i])
            d[i, m] = np.inf
    return d


def ap_rank(d, q_pid, g_pid):
    """Per-query AP and rank-1 hit, using the Market-1501 removal rule.

    Junk entries are marked with +inf by ``masked`` and must be *dropped* from the
    list, not merely pushed to the end: leaving them in changes the AP denominator.
    """
    n = len(q_pid)
    ap = np.zeros(n)
    hit1 = np.zeros(n, dtype=bool)
    rank = np.full(n, 10**6, dtype=np.int64)
    order = np.argsort(d, axis=1)
    for i in range(n):
        idx = order[i]
        keep = np.isfinite(d[i, idx])
        pid = g_pid[idx][keep]
        h = pid == q_pid[i]
        if not h.any():
            continue
        rank[i] = int(np.argmax(h)) + 1
        hit1[i] = bool(h[0])
        cum = np.cumsum(h)
        ap[i] = float((cum[h] / (np.where(h)[0] + 1.0)).mean())
    return ap, hit1, rank


def boot_ci(a, b, n=2000, seed=0):
    """Paired bootstrap CI for mean(b) - mean(a) over queries."""
    rng = np.random.default_rng(seed)
    diff = b - a
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def diagnose(label, d, lam, filt, out):
    Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
    q_pid, g_pid = d["q_pid"], d["g_pid"]
    q_cam, g_cam = d["q_cam"], d["g_cam"]
    C, a = kmeans(Fg, int(len(np.unique(g_pid)) * 2), seed=0)
    d_img = 1.0 - Fq @ Fg.T
    dp = cdist(Fq, l2(C))[:, a]
    dp *= float(np.median(d_img) / (np.median(dp) + 1e-9))

    d0 = masked(d_img, q_pid, g_pid, q_cam, g_cam, filt)
    d1 = masked(d_img + lam * dp, q_pid, g_pid, q_cam, g_cam, filt)

    ap0, h0, r0 = ap_rank(d0, q_pid, g_pid)
    ap1, h1, r1 = ap_rank(d1, q_pid, g_pid)

    dm, lo, hi = boot_ci(h0.astype(float), h1.astype(float))
    am, alo, ahi = boot_ci(ap0, ap1)

    lost = h0 & ~h1
    won = ~h0 & h1
    # for losers: where does the true match go, and is the new top-1 a cluster-mate?
    new_top1 = d1.argmin(1)
    same_cluster = a[new_top1] == a[d0.argmin(1)]

    # decisive test: does the true match sit in the same cluster as the new top-1?
    #   yes -> the cluster was found but an impure member won (impurity)
    #   no  -> a different cluster outranked the true one (cluster-level confusion)
    true_in_winner_cluster = np.zeros(len(q_pid), dtype=bool)
    for i in range(len(q_pid)):
        hits = np.where((g_pid == q_pid[i]) & np.isfinite(d1[i]))[0]
        if len(hits) == 0:
            continue
        true_in_winner_cluster[i] = a[new_top1[i]] in set(a[hits].tolist())
    rank_after = r1

    bins = {"2": 0, "3-5": 0, "6-20": 0, ">20": 0}
    for r in rank_after[lost]:
        if r == 2:
            bins["2"] += 1
        elif r <= 5:
            bins["3-5"] += 1
        elif r <= 20:
            bins["6-20"] += 1
        else:
            bins[">20"] += 1

    # tie census: how many gallery items tie with the top-1 prototype distance
    top_proto = np.sort(dp, axis=1)
    ties_top = (np.abs(dp - top_proto[:, :1]) < 1e-9).sum(1)

    res = {
        "n_query": int(len(q_pid)),
        "mAP_base": float(ap0.mean()) * 100,
        "mAP_gpr": float(ap1.mean()) * 100,
        "d_mAP": am * 100, "d_mAP_ci": [alo * 100, ahi * 100],
        "R1_base": float(h0.mean()) * 100,
        "R1_gpr": float(h1.mean()) * 100,
        "d_R1": dm * 100, "d_R1_ci": [lo * 100, hi * 100],
        "n_lost_r1": int(lost.sum()),
        "n_won_r1": int(won.sum()),
        "lost_true_rank_hist": bins,
        "lost_new_top1_same_cluster": int((same_cluster & lost).sum()),
        "lost_new_top1_other_cluster": int(((~same_cluster) & lost).sum()),
        "lost_true_in_winner_cluster": int((true_in_winner_cluster & lost).sum()),
        "lost_true_not_in_winner_cluster": int(((~true_in_winner_cluster) & lost).sum()),
        "mean_ties_at_top1": float(ties_top.mean()),
        "max_ties_at_top1": int(ties_top.max()),
        "frac_queries_with_ties": float((ties_top > 1).mean()),
    }
    out[label] = res
    print(f"\n[{label}] lambda={lam}")
    print(f"  mAP {res['mAP_base']:.2f} -> {res['mAP_gpr']:.2f}  "
          f"(Δ {res['d_mAP']:+.2f}, 95% CI [{res['d_mAP_ci'][0]:+.2f}, {res['d_mAP_ci'][1]:+.2f}])")
    print(f"  R1  {res['R1_base']:.2f} -> {res['R1_gpr']:.2f}  "
          f"(Δ {res['d_R1']:+.2f}, 95% CI [{res['d_R1_ci'][0]:+.2f}, {res['d_R1_ci'][1]:+.2f}])")
    print(f"  rank-1: won {won.sum()}  lost {lost.sum()}  of {len(q_pid)}")
    print(f"  losers' true rank after: {bins}")
    print(f"  losers' new top-1 in same cluster: {res['lost_new_top1_same_cluster']}, "
          f"other cluster: {res['lost_new_top1_other_cluster']}")
    print(f"  losers whose TRUE match shares the winner's cluster: "
          f"{res['lost_true_in_winner_cluster']} (impurity) vs "
          f"{res['lost_true_not_in_winner_cluster']} (wrong cluster won)")
    print(f"  ties at top-1 distance: mean {res['mean_ties_at_top1']:.2f}, "
          f"max {res['max_ties_at_top1']}, queries with ties {res['frac_queries_with_ties']:.1%}")
    return res


def main() -> None:
    out = {}
    cfgs = {
        "PRCC/CSCI (lam=1e3)": ("results/emb_csci/cc_emb_epoch0.npz", 1e3, True),
        "LTCC/ResNet50 (lam=1.5)": ("results/appearance_ltcc/seed0/cc_emb_epoch60.npz", 1.5, False),
        "CCVID/zero-shot (lam=1e3)": ("results/emb_csci/ccvid_zeroshot.npz", 1e3, True),
    }
    for label, (path, lam, filt) in cfgs.items():
        p = Path(path)
        if not p.exists():
            print(f"[skip] {label}: {path} missing")
            continue
        diagnose(label, np.load(p), lam, filt, out)

    # rank-1 vs lambda: if cluster-level ties cause the loss, smaller lambda must
    # preserve rank-1 better while keeping most of the mAP
    print("\n=== rank-1 vs lambda (LTCC, ResNet-50) ===")
    d = np.load("results/appearance_ltcc/seed0/cc_emb_epoch60.npz")
    Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
    q_pid, g_pid, q_cam, g_cam = d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"]
    C, a = kmeans(Fg, int(len(np.unique(g_pid)) * 2), seed=0)
    d_img = 1.0 - Fq @ Fg.T
    dp = cdist(Fq, l2(C))[:, a]
    dp *= float(np.median(d_img) / (np.median(dp) + 1e-9))
    curve = []
    for lam in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 20.0, 1e3):
        dd = masked(d_img + lam * dp, q_pid, g_pid, q_cam, g_cam, False)
        ap, h, _ = ap_rank(dd, q_pid, g_pid)
        curve.append({"lambda": lam, "mAP": float(ap.mean()) * 100,
                      "R1": float(h.mean()) * 100})
        print(f"  lam {lam:>7.1f}  mAP {ap.mean()*100:6.2f}  R1 {h.mean()*100:6.2f}")
    out["ltcc_lambda_R1_curve"] = curve

    Path("results/journal").mkdir(parents=True, exist_ok=True)
    Path("results/journal/rank1_diagnosis.json").write_text(json.dumps(out, indent=2))
    print("\nwrote results/journal/rank1_diagnosis.json")


if __name__ == "__main__":
    main()
