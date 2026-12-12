#!/usr/bin/env python3
"""Figure 2: the pipeline, redrawn against the TMM figure roadmap.

Requirements this version satisfies, taken from skills/tmm-paper-style/:

  * every module name on the canvas also appears verbatim in Sec. IV
    (gallery features / spherical k-means / cluster centroids / refined score),
  * tensor shapes are annotated, which reviewers of this journal expect,
  * the one calibrated quantity ($\\lambda$) is drawn as its own block so the
    reader can see it is the only learned-from-data setting,
  * the training/inference split is visible: nothing updates parameters.

Run from the repository root:

    python3 experiments/make_fig2_pipeline_v2.py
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
CALIB = "#b45309"
GREY = "#6b7280"

OUT = Path("paper_tip/fig/fig2_pipeline_v2.pdf")


def crop(path: str, height: int = 260) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    width = max(1, int(round(height * w / h)))
    return np.asarray(im.resize((width, height), Image.BICUBIC))


def box(ax, x, y, w, h, fc, ec, label, fs=6.0, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=fc, edgecolor=ec, lw=lw, zorder=3))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fs, zorder=4, linespacing=1.3)


def shape_tag(ax, x, y, text, color):
    ax.text(x, y, text, ha="center", va="top", fontsize=5.3, color=color,
            style="italic", zorder=5)


def arrow(ax, p, q, color="#374151", lw=1.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7,
                                 lw=lw, color=color, linestyle=ls, zorder=2,
                                 shrinkA=1, shrinkB=1))


def main() -> None:
    d = np.load("results/emb_differ/prcc_cc_emb.npz")
    from iareid.data import prcc_protocol

    _, g_samples = prcc_protocol(str(Path.home() / "datasets/reid/raws/PRCC"),
                                 setting="cc", verbose=False)
    g_pid = d["g_pid"]
    uniq = list(dict.fromkeys(int(x) for x in g_pid))
    chosen = uniq[:: max(1, len(uniq) // 6)][:6]
    picks = [int(np.flatnonzero(g_pid == p)[0]) for p in chosen]

    fig = plt.figure(figsize=(7.1, 2.75))
    ax = fig.add_axes([0.005, 0.145, 0.99, 0.845])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.05)
    ax.axis("off")

    # ---- (1) gallery -------------------------------------------------
    TW, TH = 0.150, 0.150 * 3.3
    for k, idx in enumerate(picks):
        r, c = divmod(k, 3)
        x = 0.13 + c * 0.205
        ytop = 2.02 - r * (TH + 0.04)
        ax.imshow(crop(g_samples[idx].path), extent=(x, x + TW, ytop - TH, ytop),
                  zorder=3, aspect="auto")
        ax.add_patch(Rectangle((x, ytop - TH), TW, TH, fill=False, ec=GREY,
                               lw=0.5, zorder=4))
    ax.text(0.36, 0.70, "gallery\n(no labels)", ha="center", va="top",
            fontsize=5.8, color=GREY)
    arrow(ax, (0.86, 1.42), (1.36, 1.42))

    # ---- (2) frozen encoder ------------------------------------------
    box(ax, 1.39, 0.98, 1.12, 0.92, "#dbeafe", FROZEN,
        "frozen\nencoder\n$f(\\cdot)$", 6.0)
    ax.text(1.95, 0.82, "no parameter\nupdate", ha="center", va="top",
            fontsize=5.3, color=FROZEN, style="italic")
    shape_tag(ax, 2.72, 1.72, "$N\\times d$", FROZEN)
    arrow(ax, (2.54, 1.42), (2.82, 1.42))

    # ---- (3) gallery features ----------------------------------------
    rng = np.random.default_rng(0)
    fx = 2.90 + rng.uniform(0, 0.58, 22)
    fy = 1.08 + rng.uniform(0, 0.68, 22)
    ax.scatter(fx, fy, s=7, color=FROZEN, alpha=0.75, zorder=3, lw=0)
    ax.text(3.19, 0.90, "gallery features\n$F\\in\\mathbb{R}^{N\\times d}$",
            ha="center", va="top", fontsize=5.8, color=FROZEN)
    arrow(ax, (3.52, 1.42), (3.80, 1.42))

    # ---- (4) spherical k-means ---------------------------------------
    box(ax, 3.83, 0.98, 1.26, 0.92, "#ffedd5", CLUST,
        "spherical\n$k$-means\n$K=2|\\mathcal{I}|$", 6.0)
    ax.text(4.46, 0.82, "normalised\nfeatures only", ha="center", va="top",
            fontsize=5.3, color=CLUST, style="italic")
    arrow(ax, (5.12, 1.42), (5.40, 1.42))

    # ---- (5) cluster centroids ---------------------------------------
    for cx, cy in ((5.56, 1.74), (6.04, 1.20), (5.76, 1.44)):
        ax.scatter(cx, cy, s=110, marker="*", color=PROTO, edgecolor="white",
                   lw=0.5, zorder=4)
    for cx, cy in ((6.04, 1.20), (5.56, 1.74)):
        ax.plot([5.76, cx], [1.44, cy], ls=":", color=PROTO, lw=0.7, zorder=3)
    ax.text(5.80, 0.90, "cluster centroids\n$\\mu_j\\in\\mathbb{R}^{K\\times d}$",
            ha="center", va="top", fontsize=5.8, color=PROTO)
    arrow(ax, (6.28, 1.42), (6.56, 1.42))

    # ---- (6) refined score -------------------------------------------
    box(ax, 6.60, 0.92, 1.92, 1.02, "#ede9fe", SCORE,
        "$\\tilde d(q,g)=d(q,g)$\n$+\\;\\lambda\\,\\alpha\\,\\|f_q-\\mu_{c(g)}\\|_2$", 6.0)
    ax.text(7.56, 0.70, "$\\alpha$: median ratio of the two\ndistance scales; nothing is trained", ha="center",
            va="top", fontsize=5.3, color="#4c1d95", style="italic")
    arrow(ax, (8.55, 1.42), (8.80, 1.42))

    # ---- (7) ranking --------------------------------------------------
    heights = [1.10, 0.72, 0.52, 0.40, 0.30, 0.22]
    cols = [PROTO, GREY, GREY, GREY, GREY, GREY]
    for k, (h, c) in enumerate(zip(heights, cols)):
        ax.add_patch(Rectangle((8.88 + k * 0.165, 0.98), 0.135, h,
                               facecolor=c, edgecolor="white", lw=0.4, zorder=3))
    ax.text(9.42, 0.80, "ranking", ha="center", va="top", fontsize=5.8, color=GREY)

    # ---- (8) calibration block ---------------------------------------
    ax.add_patch(FancyBboxPatch((6.60, 2.20), 1.92, 0.60,
                                boxstyle="round,pad=0.02,rounding_size=0.06",
                                facecolor="#fef3c7", edgecolor=CALIB, lw=0.9,
                                linestyle="--", zorder=3))
    ax.text(7.56, 2.50, "$\\lambda$ from a labelled probe set\n(grid spanning both limits)",
            ha="center", va="center", fontsize=5.6, color=CALIB, zorder=4,
            linespacing=1.3)
    arrow(ax, (7.56, 2.20), (7.56, 1.96), color=CALIB, ls="--", lw=0.8)

    plt.savefig(OUT)
    plt.savefig(str(OUT).replace(".pdf", ".png"), dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
