#!/usr/bin/env python3
"""Pick the most legible query for Figure 1.

Eligible: the baseline ranks a stranger first, the refined score ranks the true
match first, and the true match is beyond rank 5 by appearance.  Among those we
maximise the margin between the nearest rival cluster and the nearest cluster that
actually contains the query's identity, because a margin of a few thousandths
would illustrate the mechanism badly however favourable it is.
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
    d = np.load("results/emb_differ/prcc_cc_emb.npz")
    Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
    q_pid, g_pid = d["q_pid"], d["g_pid"]
    dimg = 1.0 - Fq @ Fg.T
    C, a = kmeans(Fg, int(len(np.unique(g_pid)) * 2), seed=0)
    Cn = l2(C)
    dp = cdist(Fq, Cn)[:, a]
    scale = float(np.median(dimg) / (np.median(dp) + 1e-9))
    dp *= scale

    base_ok = g_pid[dimg.argmin(1)] == q_pid
    gpr_ok = g_pid[(dimg + 1e3 * dp).argmin(1)] == q_pid
    first = np.empty(len(q_pid), dtype=np.int64)
    for i in range(len(q_pid)):
        order = np.argsort(dimg[i], kind="stable")
        hit = np.flatnonzero(g_pid[order] == q_pid[i])
        first[i] = hit[0] + 1 if len(hit) else 10 ** 6

    rows = []
    for i in np.flatnonzero((~base_ok) & gpr_ok & (first > 5)):
        id_cl = sorted({int(j) for j in a[g_pid == q_pid[i]]})
        own = min(id_cl, key=lambda j: float(np.linalg.norm(Fq[i] - Cn[j])))
        oth = sorted({int(j) for j in a[g_pid != q_pid[i]]})
        comp = min(oth, key=lambda j: float(np.linalg.norm(Fq[i] - Cn[j])))
        d_own = float(np.linalg.norm(Fq[i] - Cn[own]))
        d_cmp = float(np.linalg.norm(Fq[i] - Cn[comp]))
        nn = np.argsort(dimg[i], kind="stable")[:10]
        rows.append((d_cmp - d_own, i, d_own, d_cmp, int(first[i]),
                     int((g_pid[nn] == q_pid[i]).sum()), own, comp))

    rows.sort(reverse=True)
    print(f"{len(rows)} eligible queries; ranked by cluster margin")
    for r in rows[:6]:
        print(f"  q{r[1]:5d} margin {r[0]:.3f}  own {r[2]:.3f} rival {r[3]:.3f} "
              f"true rank {r[4]:4d}  same-in-top10 {r[5]}")
    best = rows[0]
    np.savez("results/journal/fig1_query.npz", q=best[1], own=best[6], comp=best[7],
             margin=best[0], d_own=best[2], d_cmp=best[3], true_rank=best[4],
             same_in_top10=best[5])
    print(f"\nchosen query {best[1]}")


if __name__ == "__main__":
    main()
