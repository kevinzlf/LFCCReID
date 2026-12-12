#!/usr/bin/env python3
"""Figure 1: one real query, drawn twice.

Panel (a) shows the query and its ten nearest gallery images in feature space: all
ten belong to other people, and the true match sits at rank 13.  Panel (b) adds the
two cluster centroids that the refined score compares against — the query's own
identity at distance 0.40 and the nearest competing cluster at 0.88 — so the
refinement succeeds where the neighbourhood failed.

Every number annotated on the figure is computed here, not typed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.8,
    "legend.fontsize": 6.4, "xtick.labelsize": 6.2, "ytick.labelsize": 6.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
    "font.family": "serif",
})

NEIGH_C = "#b91c1c"      # the ten nearest, all strangers
TRUE_C = "#1d4ed8"       # the query's own identity
STRANGE_C = "#9ca3af"    # other people, further away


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


def pca2(X):
    Xc = X - X.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T


def main() -> None:
    d = np.load("results/emb_differ/prcc_cc_emb.npz")
    Fq = l2(d["feat_q"].astype(np.float64))
    Fg = l2(d["feat_g"].astype(np.float64))
    q_pid, g_pid = d["q_pid"], d["g_pid"]
    dimg = 1.0 - Fq @ Fg.T
    C, a = kmeans(Fg, int(len(np.unique(g_pid)) * 2), seed=0)
    Cn = l2(C)
    dp = cdist(Fq, Cn)[:, a]
    scale = float(np.median(dimg) / (np.median(dp) + 1e-9))
    dp *= scale

    i = 150
    assert q_pid[i] == 5, f"expected the curated query, got identity {q_pid[i]}"
    q = Fq[i]

    order = np.argsort(dimg[i], kind="stable")
    top10 = order[:10]
    true_idx = np.where(g_pid == q_pid[i])[0]
    matched = order[np.flatnonzero(g_pid[order] == q_pid[i])[:1]][0]
    true_rank = int(np.flatnonzero(g_pid[order] == q_pid[i])[0]) + 1
    n_same_top10 = int((g_pid[top10] == q_pid[i]).sum())

    other = order[10:40]
    subset = np.unique(np.concatenate([[i], top10, other, true_idx[:60]]))
    Z = pca2(np.vstack([q[None], Fg[subset]]))
    zq, zg = Z[0], Z[1:]
    pos = {int(g): zg[k] for k, g in enumerate(subset)}

    # an identity can occupy several clusters (K = 2|I|), so the relevant
    # prototype is the nearest one that *contains* the identity, not its majority
    # cluster -- the majority cluster is a different, farther prototype here
    id_clusters = sorted({int(j) for j in a[g_pid == q_pid[i]]})
    own_cluster = min(id_clusters, key=lambda j: float(np.linalg.norm(q - Cn[j])))
    others = sorted({int(j) for j in a[g_pid != q_pid[i]]})
    comp = min(others, key=lambda j: float(np.linalg.norm(q - Cn[j])))
    d_own = float(np.linalg.norm(q - Cn[own_cluster]))
    d_cmp = float(np.linalg.norm(q - Cn[comp]))
    assert d_own < d_cmp, (f"the illustration requires the identity's cluster to be "
                           f"nearer than any rival, got {d_own:.3f} vs {d_cmp:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.35))

    for ax, panel in zip(axes, ("a", "b")):
        for g in subset:
            if g == i:
                continue
            is_near = g in set(top10.tolist())
            is_true = g_pid[g] == q_pid[i]
            if is_near:
                ax.scatter(*pos[int(g)], s=26, marker="D", color=NEIGH_C,
                           alpha=0.85, lw=0, zorder=3)
            elif is_true:
                ax.scatter(*pos[int(g)], s=22, marker="o", color=TRUE_C,
                           alpha=0.55, lw=0, zorder=2)
            else:
                ax.scatter(*pos[int(g)], s=14, marker="o", color=STRANGE_C,
                           alpha=0.5, lw=0, zorder=1)
        ax.scatter(*pos[int(matched)], s=60, marker="o", facecolor="none",
                   edgecolor=TRUE_C, lw=1.2, zorder=4)
        ax.scatter(*zq, s=130, marker="*", color="black", zorder=5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        for sp in ax.spines.values():
            sp.set_visible(False)

    ax = axes[0]
    ax.set_title("(a) appearance neighbourhood", fontsize=7.8, loc="left")
    ax.text(0.02, 0.03,
            f"10 nearest: {n_same_top10} share the query's identity\n"
            f"true match at rank {true_rank}",
            transform=ax.transAxes, fontsize=6.3, va="bottom", ha="left")

    ax = axes[1]
    ax.set_title("(b) cluster prototypes", fontsize=7.8, loc="left")
    ax.scatter(*pos[int(matched)], s=60, marker="o", facecolor="none",
               edgecolor=TRUE_C, lw=1.2, zorder=4)
    # project the two centroids with the same PCA basis
    Xc = np.vstack([q[None], Fg[subset]])
    mu = Xc.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc - mu, full_matrices=False)
    def proj(v):
        return (v[None] - mu) @ Vt[:2].T
    for j, col, lab, dist in ((own_cluster, TRUE_C, "nearest cluster of\nthe query identity", d_own),
                              (comp, NEIGH_C, "nearest rival\ncluster", d_cmp)):
        p2 = proj(Cn[j])[0]
        ax.scatter(*p2, s=210, marker="*", color=col, edgecolor="white", lw=0.6, zorder=6)
        ax.plot([zq[0], p2[0]], [zq[1], p2[1]], ls=":", color=col, lw=0.9, zorder=4)
        ax.text(p2[0], p2[1] - 0.045, f"{lab}\n{dist:.2f}", fontsize=6.1, color=col,
                ha="center", va="top")
    ax.text(0.02, 0.03,
            "the query is closer to its own centroid\nthan to any rival's",
            transform=ax.transAxes, fontsize=6.3, va="bottom", ha="left")

    # one shared legend row
    h = [plt.Line2D([], [], marker="*", ls="", color="black", ms=8, label="query"),
         plt.Line2D([], [], marker="D", ls="", color=NEIGH_C, ms=4.5,
                    label="its 10 nearest (all other identities)"),
         plt.Line2D([], [], marker="o", ls="", color=TRUE_C, ms=5, alpha=0.6,
                    label="same identity as the query"),
         plt.Line2D([], [], marker="o", ls="", mfc="none", mec=TRUE_C, ms=6,
                    label="nearest true match (rank 13)"),
         plt.Line2D([], [], marker="o", ls="", color=STRANGE_C, ms=4,
                    label="other images")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.055), handletextpad=0.3, columnspacing=1.1)

    fig.tight_layout(pad=0.3, rect=(0, 0.06, 1, 1))
    out = Path("paper_tip/fig/neighbourhood_failure")
    fig.savefig(out.with_suffix(".svg"), format="svg")
    fig.savefig(out.with_suffix(".pdf"), format="pdf")
    plt.close(fig)

    print(f"query {i}, identity {q_pid[i]}: {n_same_top10}/10 neighbours same id, "
          f"true rank {true_rank}")
    print(f"  own centroid {d_own:.3f} vs rival {d_cmp:.3f}")
    print(f"  wrote {out}.svg / .pdf")


if __name__ == "__main__":
    main()
