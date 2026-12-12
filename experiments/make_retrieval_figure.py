#!/usr/bin/env python3
"""Qualitative retrieval comparison: several encoders, two datasets.

Each row is one query.  The middle block is what the encoder returns on its own,
the right block is the same encoder with gallery prototype refinement.  Green
border = the retrieved image has the query's identity, red = it does not.

The queries are selected (see pick_retrieval_examples.py) to make the difference
visible, not sampled at random; the caption says so.
"""
from __future__ import annotations

import json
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
    "font.size": 6.5, "pdf.fonttype": 42, "font.family": "serif",
    "figure.dpi": 300, "savefig.bbox": "tight",
})

GOOD = "#15803d"
BAD = "#b91c1c"
AR = 3.3
FW, FH = 7.1, 5.45


def full_body(path, height=220):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    return np.asarray(im.resize((max(1, int(round(height * w / h))), height),
                                Image.BICUBIC))


def load_paths(dataset):
    from iareid.data import ltcc_official_protocol, prcc_protocol
    if dataset == "PRCC":
        q, g = prcc_protocol(str(Path.home() / "datasets/reid/raws/PRCC"),
                             setting="cc", verbose=False)
    else:
        q, g = ltcc_official_protocol(str(Path.home() / "datasets/reid/raws/LTCC"),
                                      verbose=False)["cc"]
    return [s.path for s in q], [s.path for s in g], [s.pid for s in q], [s.pid for s in g]


def main() -> None:
    ex = json.loads(Path("results/journal/retrieval_examples.json").read_text())
    rows = [(k.split("|")[0], k.split("|")[1], v) for k, v in ex.items()]
    order = {"PRCC": 0, "LTCC": 1}
    rows.sort(key=lambda r: (order.get(r[0], 9), r[1]))

    cache = {}
    for ds, enc, v in rows:
        if ds not in cache:
            cache[ds] = load_paths(ds)

    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0.005, 0.02, 0.99, 0.93])
    ax.set_xlim(0, FW)
    ax.set_ylim(0, FH * 0.93)
    ax.set_aspect("equal")
    ax.axis("off")

    w = 0.34
    h = w * AR
    gap = 0.10
    block_gap = 0.35
    label_w = 0.78
    content = label_w + w + block_gap + 5 * (w + gap) + block_gap + 5 * (w + gap)
    x0 = label_w + max(0.0, (FW - content) / 3)   # a little left bias reads better

    top = FH * 0.93 - 0.34
    row_pitch = (top - 0.52) / len(rows)
    x_q = x0
    x_b = x_q + w + block_gap
    x_g = x_b + 5 * (w + gap) + block_gap

    ax.text(x_q + w / 2, top + 0.10, "query", ha="center", va="bottom", fontsize=6.3)
    ax.text(x_b + 2.5 * (w + gap) - gap / 2, top + 0.10, "baseline (top-5)",
            ha="center", va="bottom", fontsize=6.3)
    ax.text(x_g + 2.5 * (w + gap) - gap / 2, top + 0.10, "+ GPR (top-5)",
            ha="center", va="bottom", fontsize=6.3, color=GOOD)

    for r, (ds, enc, v) in enumerate(rows):
        qpaths, gpaths, qpids, gpids = cache[ds]
        qi = v["query"]
        y = top - (r + 1) * row_pitch + (row_pitch - h) / 2

        ax.text(0.02, y + h / 2, f"{ds}\n{enc}", ha="left", va="center",
                fontsize=6.2, linespacing=1.25)

        ax.imshow(full_body(qpaths[qi]), extent=(x_q, x_q + w, y, y + h),
                  zorder=2, aspect="auto")
        ax.add_patch(Rectangle((x_q - .012, y - .012), w + .024, h + .024,
                               fill=False, ec="black", lw=1.0, zorder=3))
        for k, gi in enumerate(v["baseline_top5"]):
            x = x_b + k * (w + gap)
            ax.imshow(full_body(gpaths[gi]), extent=(x, x + w, y, y + h),
                      zorder=2, aspect="auto")
            ok = gpids[gi] == qpids[qi]
            ax.add_patch(Rectangle((x - .012, y - .012), w + .024, h + .024,
                                   fill=False, ec=GOOD if ok else BAD, lw=1.1, zorder=3))
        for k, gi in enumerate(v["gpr_top5"]):
            x = x_g + k * (w + gap)
            ax.imshow(full_body(gpaths[gi]), extent=(x, x + w, y, y + h),
                      zorder=2, aspect="auto")
            ok = gpids[gi] == qpids[qi]
            ax.add_patch(Rectangle((x - .012, y - .012), w + .024, h + .024,
                                   fill=False, ec=GOOD if ok else BAD, lw=1.1, zorder=3))

        if r == 1:   # divider between the two datasets
            yd = top - 2 * row_pitch
            ax.plot([0.02, FW - 0.02], [yd, yd], ls=(0, (4, 2)), color="#9ca3af", lw=0.7)

    # legend
    ly = 0.16
    for i, (col, lab) in enumerate([(GOOD, "same identity"), (BAD, "different identity")]):
        x = 2.4 + i * 1.9
        ax.add_patch(Rectangle((x, ly - 0.022), 0.09, 0.044, fill=False, ec=col, lw=1.1))
        ax.text(x + 0.13, ly, lab, va="center", fontsize=6.0, color=col)

    out = Path("paper_tip/fig/retrieval_compare")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".svg"), format="svg")
    fig.savefig(out.with_suffix(".pdf"), format="pdf")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
