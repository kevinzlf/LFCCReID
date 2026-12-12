#!/usr/bin/env python3
"""Figure 1, redrawn against the TMM figure roadmap.

The roadmap asks Fig. 1 to be a *motivation* figure that contrasts the problem with
the paper's answer, not a pipeline. This version keeps one query and shows the same
five gallery slots twice: as the frozen encoder ranks them, and after the refinement.
Each thumbnail is marked with whether it is the query's identity, so the contrast is
readable without the caption.

Data: results/journal/retrieval_examples.json (written by the retrieval-figure step).
Run from the repository root:

    python3 experiments/make_fig1_v2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

plt.rcParams.update({
    "font.size": 6.2, "pdf.fonttype": 42, "font.family": "serif",
    "figure.dpi": 300, "savefig.bbox": "tight",
})

GOOD = "#15803d"
BAD = "#b91c1c"
GREY = "#6b7280"
AR = 3.3
FW, FH = 3.35, 2.55
OUT = Path("paper_tip/fig/fig1_v2.pdf")


def full_body(path: str, height: int = 240) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    return np.asarray(im.resize((max(1, int(round(height * w / h))), height),
                                Image.BICUBIC))


def load_paths(dataset: str):
    from iareid.data import prcc_protocol
    q, g = prcc_protocol(str(Path.home() / "datasets/reid/raws/PRCC"),
                         setting="cc", verbose=False)
    return [s.path for s in q], [s.path for s in g], [s.pid for s in q], [s.pid for s in g]


def main() -> None:
    ex = json.loads(Path("results/journal/retrieval_examples.json").read_text())
    key = next((k for k in ex if k.startswith("PRCC")), None)
    if key is None:
        raise SystemExit("no PRCC example in retrieval_examples.json")
    v = ex[key]
    qpaths, gpaths, qpids, gpids = load_paths("PRCC")

    baseline = v["baseline_top5"]
    refined = v["gpr_top5"]
    qidx = v.get("q", v.get("query", None))
    if qidx is None:
        qidx = 0
    qpid = qpids[qidx]

    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0.004, 0.006, 0.992, 0.988])
    ax.set_xlim(0, FW)
    ax.set_ylim(0, FH)
    ax.set_aspect("equal")
    ax.axis("off")

    w = 0.262
    h = w * AR
    gap = 0.085
    x0 = 0.05

    # query column
    qa = full_body(qpaths[qidx])
    ax.imshow(qa, extent=(x0, x0 + w, FH - 0.30 - h, FH - 0.30), zorder=3,
              aspect="auto")
    ax.add_patch(Rectangle((x0, FH - 0.30 - h), w, h, fill=False, ec="#111827",
                           lw=0.7, zorder=4))
    ax.text(x0 + w / 2, FH - 0.22, "query", ha="center", va="bottom", fontsize=6.0)

    # two ranked rows
    x1 = x0 + w + 0.22
    for row, (label, idxs, colour) in enumerate(
            (("frozen encoder", baseline, BAD), ("+ refinement", refined, GOOD))):
        ytop = FH - 0.26 - row * (h + 0.34)
        ax.text(x1 - 0.10, ytop - h / 2, label, ha="right", va="center",
                fontsize=6.0, color=colour, rotation=90)
        for k, gi in enumerate(idxs):
            x = x1 + k * (w + gap)
            im = full_body(gpaths[gi])
            ax.imshow(im, extent=(x, x + w, ytop - h, ytop), zorder=3, aspect="auto")
            hit = int(gpids[gi]) == int(qpid)
            ec = GOOD if hit else BAD
            ax.add_patch(Rectangle((x, ytop - h), w, h, fill=False, ec=ec,
                                   lw=1.0, zorder=4))
            ax.text(x + w / 2, ytop - h - 0.055, "%d" % (k + 1), ha="center",
                    va="top", fontsize=5.4, color=GREY)
            ax.text(x + w - 0.03, ytop - 0.055, "$\\checkmark$" if hit else "$\\times$",
                    ha="right", va="top", fontsize=7.0, color=ec, zorder=5)

    plt.savefig(OUT)
    plt.savefig(str(OUT).replace(".pdf", ".png"), dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
