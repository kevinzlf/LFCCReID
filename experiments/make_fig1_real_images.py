#!/usr/bin/env python3
"""Figure 1, single column: the failure shown on real PRCC images.

Panel axes are laid out in *inches* with aspect='equal', so the extent of each
image is its true physical size and the 3.3:1 pedestrian aspect is preserved by
construction rather than by hand-tuned numbers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

plt.rcParams.update({
    "font.size": 6.2, "pdf.fonttype": 42, "font.family": "serif",
    "figure.dpi": 300, "savefig.bbox": "tight",
})

QUERY = 150
GOOD = "#1d4ed8"
BAD = "#b91c1c"
GREY = "#6b7280"
AR = 3.3
FW, FH = 3.35, 2.72          # inches


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def full_body(path, height=300):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    return np.asarray(im.resize((max(1, int(round(height * w / h))), height),
                                Image.BICUBIC))


def panel(fig, rect):
    ax = fig.add_axes(rect)
    w_in = rect[2] * FW
    h_in = rect[3] * FH
    ax.set_xlim(0, w_in)
    ax.set_ylim(0, h_in)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax, w_in, h_in


def main():
    d = np.load("results/emb_differ/prcc_cc_emb.npz")
    Fq = l2(d["feat_q"].astype(np.float64))
    Fg = l2(d["feat_g"].astype(np.float64))
    q_pid, g_pid = d["q_pid"], d["g_pid"]
    dimg = 1.0 - Fq @ Fg.T

    from iareid.data import prcc_protocol
    q_s, g_s = prcc_protocol(str(Path.home() / "datasets/reid/raws/PRCC"),
                             setting="cc", verbose=False)
    qpaths = [s.path for s in q_s]
    gpaths = [s.path for s in g_s]
    assert len(qpaths) == len(q_pid) and len(gpaths) == len(g_pid)

    i = QUERY
    order = np.argsort(dimg[i], kind="stable")
    top1 = int(order[0])
    tp = np.flatnonzero(g_pid[order] == q_pid[i])
    true_idx, true_rank = int(order[tp[0]]), int(tp[0]) + 1

    im_q = full_body(qpaths[i])
    im_t = full_body(gpaths[true_idx])
    im_w = full_body(gpaths[top1])

    fig = plt.figure(figsize=(FW, FH))

    # ---------------- (a) two pairs ----------------
    axa, Wa, Ha = panel(fig, [0.015, 0.53, 0.97, 0.44])
    h, w = 0.70, 0.70 / AR     # fits inside a 1.20 in panel with room for labels
    y0 = 0.24

    def pair(ax, xq, xm, img, edge):
        ax.imshow(full_body(qpaths[i]), extent=(xq, xq + w, y0, y0 + h),
                  zorder=2, aspect="auto")
        ax.add_patch(Rectangle((xq - .012, y0 - .012), w + .024, h + .024,
                               fill=False, ec="black", lw=1.0, zorder=3))
        ax.imshow(img, extent=(xm, xm + w, y0, y0 + h), zorder=2, aspect="auto")
        ax.add_patch(Rectangle((xm - .012, y0 - .012), w + .024, h + .024,
                               fill=False, ec=edge, lw=1.0, zorder=3))
        ax.annotate("", xy=(xm - .02, y0 + h / 2), xytext=(xq + w + .02, y0 + h / 2),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=edge))

    pair(axa, 0.10, 0.62, im_t, GOOD)
    pair(axa, 1.72, 2.24, im_w, BAD)
    for dx, dy in ((1, 1), (1, -1)):
        axa.plot([2.24 + w + 0.09 - 0.045 * dx, 2.24 + w + 0.09 + 0.045 * dx],
                 [y0 + h / 2 - 0.045 * dy, y0 + h / 2 + 0.045 * dy],
                 color=BAD, lw=1.1, solid_capstyle="round")
    axa.text(0.10 + w + 0.24, 0.12, "same identity, rank %d" % true_rank,
             ha="center", va="center", fontsize=5.5, color=GOOD)
    axa.text(1.72 + w + 0.24, 0.12, "other identity, rank 1",
             ha="center", va="center", fontsize=5.5, color=BAD)
    axa.text(Wa / 2, Ha - 0.09, "(a) what it should return, and what it does",
             ha="center", va="center", fontsize=6.2, fontweight="bold")

    # ---------------- (b) ten neighbours ----------------
    axb, Wb, Hb = panel(fig, [0.015, 0.03, 0.97, 0.44])
    hb = 0.70
    wb = hb / AR
    pitch = (Wb - 0.18 - wb) / 9
    for k, g in enumerate(order[:10]):
        x = 0.09 + k * pitch
        axb.imshow(full_body(gpaths[int(g)]), extent=(x, x + wb, 0.24, 0.24 + hb),
                   zorder=2, aspect="auto")
        same = g_pid[int(g)] == q_pid[i]
        col = GOOD if same else BAD
        axb.add_patch(Rectangle((x - .010, 0.23), wb + .020, hb + .020,
                                fill=False, ec=col, lw=0.9, zorder=3))
        axb.text(x + wb / 2, 0.13, str(k + 1), ha="center", va="center",
                 fontsize=5.2, color=GREY)
        for dx, dy in ((1, 1), (1, -1)):
            axb.plot([x + wb / 2 - 0.040 * dx, x + wb / 2 + 0.040 * dx],
                     [1.00 - 0.040 * dy, 1.00 + 0.040 * dy], color=col, lw=1.0,
                     solid_capstyle="round")
    axb.text(Wb / 2, Hb - 0.09, "(b) its ten nearest, none of them the query",
             ha="center", va="center", fontsize=6.2, fontweight="bold")

    for ax, rect in ((axa, [0.015, 0.53, 0.97, 0.44]), (axb, [0.015, 0.03, 0.97, 0.44])):
        fig.add_artist(FancyBboxPatch((rect[0] - 0.004, rect[1] - 0.006),
                                      rect[2] + 0.008, rect[3] + 0.012,
                                      boxstyle="round,pad=0.002,rounding_size=0.005",
                                      transform=fig.transFigure, fill=False,
                                      ec="#9ca3af", lw=0.7, ls=(0, (4, 2, 1, 2))))

    out = Path("paper_tip/fig/fig1_real")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".svg"), format="svg")
    fig.savefig(out.with_suffix(".pdf"), format="pdf")
    plt.close(fig)
    print("query %d pid %d: top-1 pid %d, true rank %d" % (i, q_pid[i], g_pid[top1], true_rank))


if __name__ == "__main__":
    main()
