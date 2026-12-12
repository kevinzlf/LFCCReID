#!/usr/bin/env python3
"""Figure: why the CMC curve collapses to a Bernoulli under cluster ranking.

Three panels, all driven by the cached DIFFER features:

  (a) schematic — the true identity's images either form the top block or are
      displaced wholesale, so a query has one of two outcomes rather than a
      graded one;
  (b) the measured distribution of the rank at which the first true match
      appears, baseline against GPR, on a log rank axis;
  (c) the CMC curves implied by (b).

Writes SVG and a PDF converted from that SVG.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
    "font.family": "serif",
})

BASE_C = "#6b7280"
GPR_C = "#b91c1c"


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


def first_hit_rank(dist, q_pid, g_pid):
    out = np.empty(len(q_pid), dtype=np.int64)
    for i in range(len(q_pid)):
        order = np.argsort(dist[i], kind="stable")
        hit = np.flatnonzero(g_pid[order] == q_pid[i])
        out[i] = hit[0] + 1 if len(hit) else 10 ** 6
    return out


def panel_a(ax):
    """Schematic: the true identity's images form one block that moves as a unit."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(0.0, 10.05, "(a) cluster-level ranking", fontsize=7.3, fontweight="bold",
            ha="left", va="top")

    x0, x1 = 0.15, 8.9
    n_cells = 18
    cw = (x1 - x0) / n_cells

    def strip(y, lo, hi, colour):
        for i in range(n_cells):
            c = colour if lo <= i < hi else "#d1d5db"
            ax.add_patch(Rectangle((x0 + i * cw, y), cw * 0.84, 0.42,
                                   facecolor=c, lw=0,
                                   alpha=0.9 if c != "#d1d5db" else 0.65))

    ax.text(0.0, 8.62, "cluster correct", fontsize=6.6, color=GPR_C, va="center")
    ax.text(9.9, 8.62, "hit", fontsize=6.4, color=GPR_C, ha="right", va="center")
    strip(7.85, 0, 4, GPR_C)
    ax.text(0.0, 7.32, "true images at ranks 1-$m$", fontsize=6.0, va="center")

    ax.text(0.0, 6.60, "cluster wrong", fontsize=6.6, color="#111827", va="center")
    ax.text(9.9, 6.60, "miss", fontsize=6.4, color="#111827", ha="right", va="center")
    strip(5.80, 11, 15, GPR_C)
    for i in range(11):
        ax.add_patch(Rectangle((x0 + i * cw, 5.80), cw * 0.84, 0.42,
                               facecolor="#9ca3af", lw=0, alpha=0.85))
    ax.text(0.0, 5.25, "stranger takes the top; true block pushed out",
            fontsize=6.0, va="center")

    ax.annotate("", xy=(x1, 4.15), xytext=(x0, 4.15),
                arrowprops=dict(arrowstyle="->", lw=0.6, color="black"))
    ax.text((x0 + x1) / 2, 3.80, "rank", fontsize=6.2, ha="center", va="center")

    ax.text(0.0, 2.60, "one Bernoulli draw per query:", fontsize=6.2, va="center")
    ax.text(0.0, 2.00, "all four metrics hit, or all four miss",
            fontsize=6.2, va="center", style="italic")


def main() -> None:
    d = np.load("results/emb_differ/prcc_cc_emb.npz")
    Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
    q_pid, g_pid = d["q_pid"], d["g_pid"]
    dimg = 1.0 - Fq @ Fg.T
    C, a = kmeans(Fg, int(len(np.unique(g_pid)) * 2), seed=0)
    dp = cdist(Fq, l2(C))[:, a]
    dp *= float(np.median(dimg) / (np.median(dp) + 1e-9))

    r_base = first_hit_rank(dimg, q_pid, g_pid)
    r_gpr = first_hit_rank(dimg + 1e3 * dp, q_pid, g_pid)
    np.savez("results/journal/cmc_collapse.npz", base=r_base, gpr=r_gpr)

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.0),
                             gridspec_kw={"width_ratios": [1.45, 1, 1]})
    panel_a(axes[0])

    # (b) distribution of the first-hit rank
    ax = axes[1]
    bins = np.logspace(0, np.log10(4000), 34)
    ax.hist(np.clip(r_base, 1, 4000), bins=bins, color=BASE_C, alpha=0.25,
            histtype="stepfilled", lw=0)
    ax.hist(np.clip(r_gpr, 1, 4000), bins=bins, color=GPR_C, alpha=0.25,
            histtype="stepfilled", lw=0)
    ax.step(bins[:-1], np.histogram(np.clip(r_base, 1, 4000), bins=bins)[0],
            where="post", color=BASE_C, lw=1.0, label="baseline")
    ax.step(bins[:-1], np.histogram(np.clip(r_gpr, 1, 4000), bins=bins)[0],
            where="post", color=GPR_C, lw=1.0, label="+GPR")
    ax.set_xscale("log")
    ax.set_xlabel("rank of the first true match")
    ax.set_ylabel("queries")
    ax.set_title("(b) measured, DIFFER / PRCC-CC", fontsize=7.5)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.22, lw=0.4)

    # (c) the CMC curves those distributions imply
    ax = axes[2]
    ks = np.arange(1, 21)
    for r, c, lab in ((r_base, BASE_C, "baseline"), (r_gpr, GPR_C, "+GPR")):
        ax.plot(ks, [(r <= k).mean() * 100 for k in ks], "-o", ms=2.4, lw=1.1,
                color=c, label=lab)
    ax.set_xlabel("rank $k$")
    ax.set_ylabel("CMC (%)")
    ax.set_title("(c) same data as a curve", fontsize=7.5)
    ax.set_ylim(60, 85)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.22, lw=0.4)
    ax.annotate("GPR: flat", xy=(13, (r_gpr <= 13).mean() * 100),
                xytext=(9.0, 65.0), fontsize=6, color=GPR_C,
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=GPR_C))

    fig.tight_layout(pad=0.4)
    out_svg = Path("paper_tip/fig/cmc_collapse.svg")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg")
    fig.savefig("paper_tip/fig/cmc_collapse.pdf", format="pdf")
    plt.close(fig)
    print(f"wrote {out_svg} and the pdf")
    for name, r in (("baseline", r_base), ("gpr", r_gpr)):
        print(f"  {name}: R1 {(r<=1).mean()*100:.2f}  R5 {(r<=5).mean()*100:.2f}  "
              f"R10 {(r<=10).mean()*100:.2f}")


if __name__ == "__main__":
    main()
