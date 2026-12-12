#!/usr/bin/env python3
"""Figure 1: the neighbourhood assumption, measured.

Panel (a) asks how often a query's ten nearest gallery images actually belong to
the query.  Panel (b) asks what the refinement does for each of those regimes.

The second panel is deliberately not a success story: where the neighbourhood is
entirely wrong the gain is small, because the cluster is wrong for the same reason.
The refinement operates in the middle regime, where the appearance evidence is
partly right and averaging can recover it.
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
    "legend.fontsize": 6.4, "xtick.labelsize": 6.4, "ytick.labelsize": 6.4,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
    "font.family": "serif",
})

BASE_C = "#9ca3af"
GPR_C = "#b91c1c"
BAD_C = "#7f1d1d"

EDGES = [(0.0, 0.001), (0.001, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.001)]
LABELS = ["0", "0-0.2", "0.2-0.5", "0.5-0.8", "0.8-1"]


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cdist(A, B):
    # Euclidean distance, not its square (same bug as quick_eval.py): the
    # appearance term is linear in 1 - cos, so a squared prototype distance
    # changes the ranking at intermediate lambda.
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.sqrt(np.clip(d, 0, None))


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


def ap_vector(dist, q, gp):
    out = np.zeros(len(q))
    order = np.argsort(dist, axis=1)
    for i in range(len(q)):
        h = gp[order[i]] == q[i]
        if h.any():
            cum = np.cumsum(h)
            out[i] = (cum[h] / (np.where(h)[0] + 1.0)).mean()
    return out


def main() -> None:
    d = np.load("results/emb_differ/prcc_cc_emb.npz")
    Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
    q, gp = d["q_pid"], d["g_pid"]
    dimg = 1.0 - Fq @ Fg.T
    C, a = kmeans(Fg, int(len(np.unique(gp)) * 2), seed=0)
    dp = cdist(Fq, l2(C))[:, a]
    dp *= float(np.median(dimg) / (np.median(dp) + 1e-9))

    pur = (gp[np.argsort(dimg, axis=1)[:, :10]] == q[:, None]).sum(1) / 10.0
    ap0 = ap_vector(dimg, q, gp)
    ap1 = ap_vector(dimg + 1e3 * dp, q, gp)

    counts, b, g = [], [], []
    for lo, hi in EDGES:
        m = (pur >= lo) & (pur < hi)
        counts.append(int(m.sum()))
        b.append(ap0[m].mean() * 100 if m.any() else 0)
        g.append(ap1[m].mean() * 100 if m.any() else 0)
    counts = np.array(counts)
    share = counts / counts.sum() * 100

    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.95),
                             gridspec_kw={"width_ratios": [1, 1.25]})

    # (a) how pure is the neighbourhood
    ax = axes[0]
    cols = [BAD_C] + [BASE_C] * 4
    ax.bar(range(5), share, color=cols, width=0.68)
    ax.set_xticks(range(5))
    ax.set_xticklabels(LABELS, rotation=30, ha="right")
    ax.set_xlabel("share of the 10 nearest that\nbelong to the query", fontsize=6.6)
    ax.set_ylabel("queries (%)")
    ax.set_title("(a) the neighbourhood lies", fontsize=7.6, loc="left")
    ax.text(0, share[0] + 3.2, f"{share[0]:.0f}%", ha="center", fontsize=6.6,
            color=BAD_C, fontweight="bold")

    # (b) what refinement does in each regime
    ax = axes[1]
    x = np.arange(5)
    ax.bar(x - 0.19, b, 0.36, color=BASE_C, label="baseline")
    ax.bar(x + 0.19, g, 0.36, color=GPR_C, label="+GPR")
    for k in range(5):
        d_ = g[k] - b[k]
        ax.text(x[k], max(b[k], g[k]) + 3.5, f"{d_:+.0f}", ha="center", fontsize=6.2,
                color=GPR_C if d_ > 5 else "#6b7280")
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, rotation=30, ha="right")
    ax.set_xlabel("share of the 10 nearest that\nbelong to the query", fontsize=6.6)
    ax.set_ylabel("AP (%)")
    ax.set_ylim(0, 118)
    ax.set_title("(b) what refinement buys", fontsize=7.6, loc="left")
    ax.legend(frameon=False, loc="upper left", handlelength=1.0, borderaxespad=0.2)


    fig.tight_layout(pad=0.35)
    out = Path("paper_tip/fig/neighbourhood_quality")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".svg"), format="svg")
    fig.savefig(out.with_suffix(".pdf"), format="pdf")
    plt.close(fig)

    print(f"neighbourhood purity: mean {pur.mean():.3f}, "
          f"zero-share {share[0]:.1f}% of queries")
    for k in range(5):
        print(f"  [{LABELS[k]:>7}] n={counts[k]:5d} ({share[k]:4.1f}%)  "
              f"base AP {b[k]:5.1f}  +GPR {g[k]:5.1f}  gain {g[k]-b[k]:+5.1f}")
    print(f"overall: base {ap0.mean()*100:.2f} -> +GPR {ap1.mean()*100:.2f}")
    print(f"wrote {out}.svg / .pdf")


if __name__ == "__main__":
    main()
