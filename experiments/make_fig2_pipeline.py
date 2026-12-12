#!/usr/bin/env python3
"""Figure 2: the pipeline, drawn in the style of the reference journal figures.

Real gallery images enter a frozen encoder; the gallery features are partitioned;
the centroids become prototypes; the score adds a prototype term and the ranking
is read off.  A dashed frame surrounds the whole panel and a legend row sits at the
bottom, matching the layout used by the reference papers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

plt.rcParams.update({
    "font.size": 7, "pdf.fonttype": 42, "font.family": "serif",
    "figure.dpi": 200, "savefig.bbox": "tight",
})

FROZEN = "#1d4ed8"
CLUST = "#ea580c"
PROTO = "#15803d"
SCORE = "#7c3aed"
GREY = "#6b7280"


def crop(path: str, height: int = 260) -> np.ndarray:
    """Whole pedestrian crop, aspect preserved: PRCC images are about 3.3:1."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    width = max(1, int(round(height * w / h)))
    return np.asarray(im.resize((width, height), Image.BICUBIC))


def box(ax, x, y, w, h, fc, ec, label, fs=6.2, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=fc, edgecolor=ec, lw=lw, zorder=3))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs,
            zorder=4, linespacing=1.25)


def arrow(ax, p, q, color="#374151", style="-|>", lw=1.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7,
                                 lw=lw, color=color, linestyle=ls, zorder=2,
                                 shrinkA=1, shrinkB=1))


def main() -> None:
    d = np.load("results/emb_differ/prcc_cc_emb.npz")
    from iareid.data import prcc_protocol
    _, g_samples = prcc_protocol(str(Path.home() / "datasets/reid/raws/PRCC"),
                                 setting="cc", verbose=False)
    g_pid = d["g_pid"]
    # six gallery images from three identities, for a legible strip
    # six images from six *different* identities: the first six gallery entries are
    # all the same person, which would misrepresent what a gallery looks like
    uniq_pids = list(dict.fromkeys(int(x) for x in g_pid))
    chosen = uniq_pids[:: max(1, len(uniq_pids) // 6)][:6]
    picks = [int(np.flatnonzero(g_pid == pid)[0]) for pid in chosen]
    assert len({int(g_pid[i]) for i in picks}) == 6, "expected six distinct identities"

    fig = plt.figure(figsize=(7.1, 2.5))
    ax = fig.add_axes([0.01, 0.12, 0.98, 0.86])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.0)
    ax.axis("off")

    # ---- input strip -------------------------------------------------
    TW, TH = 0.19, 0.19 * 3.3
    for k, idx in enumerate(picks):
        r, c = divmod(k, 3)
        x = 0.12 + c * 0.235
        ytop = 2.10 - r * (TH + 0.08)
        ax.imshow(crop(g_samples[idx].path), extent=(x, x + TW, ytop - TH, ytop),
                  zorder=3, aspect="auto")
        ax.add_patch(Rectangle((x, ytop - TH), TW, TH, fill=False, ec=GREY, lw=0.5,
                               zorder=4))
    ax.text(0.47, 0.68, "gallery\n(no labels)", ha="center", va="top", fontsize=6.0,
            color=GREY)
    arrow(ax, (0.90, 1.45), (1.42, 1.40))

    # ---- frozen encoder ----------------------------------------------
    box(ax, 1.45, 0.95, 1.15, 0.95, "#dbeafe", FROZEN, "frozen\nencoder\n$f(\\cdot)$", 6.2)
    ax.text(2.02, 0.78, "no parameter update", ha="center", va="top", fontsize=5.6,
            color=FROZEN, style="italic")
    arrow(ax, (2.62, 1.40), (2.92, 1.40))

    # ---- features -----------------------------------------------------
    rng = np.random.default_rng(0)
    fx, fy = 3.0 + rng.uniform(0, 0.62, 22), 1.05 + rng.uniform(0, 0.72, 22)
    ax.scatter(fx, fy, s=7, color=FROZEN, alpha=0.75, zorder=3, lw=0)
    ax.text(3.31, 0.88, "gallery features", ha="center", va="top", fontsize=6.0,
            color=FROZEN)
    arrow(ax, (3.70, 1.40), (4.00, 1.40))

    # ---- clustering ---------------------------------------------------
    box(ax, 4.03, 0.95, 1.30, 0.95, "#ffedd5", CLUST,
        "spherical\n$k$-means\n$K=2|\\mathcal{I}|$", 6.2)
    arrow(ax, (5.35, 1.40), (5.65, 1.40))

    # ---- prototypes ---------------------------------------------------
    for cx, cy, col in ((5.85, 1.72, PROTO), (6.35, 1.20, PROTO), (6.05, 1.45, PROTO)):
        ax.scatter(cx, cy, s=120, marker="*", color=col, edgecolor="white",
                   lw=0.5, zorder=4)
    for cx, cy in ((6.35, 1.20), (5.85, 1.72)):
        ax.plot([6.05, cx], [1.45, cy], ls=":", color=PROTO, lw=0.7, zorder=3)
    ax.text(6.10, 0.90, "prototypes\n$\\tilde\\mu_j$", ha="center", va="top",
            fontsize=6.0, color=PROTO)
    arrow(ax, (6.58, 1.40), (6.88, 1.40))

    # ---- scoring ------------------------------------------------------
    box(ax, 6.91, 1.00, 1.72, 0.86, "#ede9fe", SCORE, "", 6.0)
    ax.text(7.77, 1.43,
            r"$\tilde d(q,g)=d(q,g)$" + "\n" + r"$+\ \lambda\alpha\|f_q-\tilde\mu_{c(g)}\|$",
            ha="center", va="center", fontsize=6.4, zorder=5, linespacing=1.5)
    ax.text(7.77, 0.90, "score", ha="center", va="top", fontsize=6.0, color=SCORE)
    arrow(ax, (8.65, 1.40), (8.95, 1.40))

    # ---- ranking ------------------------------------------------------
    heights = np.array([0.55, 0.42, 0.30, 0.20])
    for k, h in enumerate(heights):
        ax.add_patch(Rectangle((8.98 + k * 0.24, 0.95), 0.20, h,
                               facecolor=PROTO if k < 2 else "#d1d5db", lw=0, zorder=3))
    ax.text(9.44, 0.90, "ranking", ha="center", va="top", fontsize=6.0, color="#374151")

    # ---- legend row ---------------------------------------------------
    ly = 0.22
    items = [(0.55, FROZEN, "frozen, not trained"),
             (2.55, CLUST, "gallery partition"),
             (4.45, PROTO, "prototype"),
             (6.05, SCORE, "refined score")]
    for x, col, label in items:
        ax.add_patch(Rectangle((x, ly - 0.055), 0.16, 0.11, facecolor=col, lw=0, zorder=3))
        ax.text(x + 0.24, ly, label, va="center", fontsize=5.9, color="#374151")
    arrow(ax, (7.85, ly), (8.30, ly), lw=0.9)
    ax.text(8.40, ly, "data flow", va="center", fontsize=5.9, color="#374151")

    fig.add_artist(FancyBboxPatch((0.012, 0.135), 0.976, 0.845,
                                  boxstyle="round,pad=0.004,rounding_size=0.008",
                                  transform=fig.transFigure, fill=False, ec="#9ca3af",
                                  lw=0.8, ls=(0, (4, 2, 1, 2))))

    out = Path("paper_tip/fig/fig2_pipeline")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".svg"), format="svg")
    fig.savefig(out.with_suffix(".pdf"), format="pdf")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")


if __name__ == "__main__":
    main()
