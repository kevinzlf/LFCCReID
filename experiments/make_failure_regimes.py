#!/usr/bin/env python3
"""Figure: the three conditions under which the refinement cannot help.

Every panel is measured, not schematic:
  (a) too few images per identity -- gain against images per identity on PRCC;
  (b) impure clusters -- purity against gain for the four LTCC encoders;
  (c) no transfer -- the same encoder scores 62.42 mAP on PRCC and 6.62 on CCVID.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

plt.rcParams.update({
    "font.size": 6.6, "axes.labelsize": 6.6, "axes.titlesize": 7.0,
    "xtick.labelsize": 5.8, "ytick.labelsize": 5.8, "pdf.fonttype": 42,
    "font.family": "serif", "figure.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})

ACC = "#b91c1c"
GREY = "#9ca3af"


def main() -> None:
    gs = json.loads(Path("results/journal/gallery_size.json").read_text())
    lt = json.loads(Path("results/journal/ltcc_corrected.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.85))

    # ---------------- (a) redundancy ----------------
    ax = axes[0]
    rows = [r for r in gs["prcc_csci"] if r["m"] != 0]
    x = [r["per_id"] for r in rows]
    y = [r["gain"] for r in rows]
    ax.axhline(0, color=GREY, lw=0.6)
    ax.plot(x, y, "-o", ms=3, lw=1.1, color=ACC)
    ax.plot([rows[-1]["per_id"]], [gs["prcc_csci"][-1]["gain"]], "o", ms=3,
            color=ACC, mfc="white")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("images per identity")
    ax.set_ylabel("mAP gain")
    ax.set_title("(a) no redundancy", loc="left")
    ax.annotate("exactly 0\nbelow four", xy=(2.0, 0.3), xytext=(1.35, 3.4),
                fontsize=5.6, color=ACC,
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=ACC))
    ax.annotate("all", xy=(x[-1], gs["prcc_csci"][-1]["gain"]), xytext=(2, 6),
                textcoords="offset points", fontsize=5.2, color=ACC)
    ax.grid(alpha=0.2, lw=0.4)

    # ---------------- (b) purity ----------------
    ax = axes[1]
    names = {"resnet50": "ResNet-50", "dinov3_b": "DINOv3-B",
             "csci_zeroshot": "CSCI", "differ_zeroshot": "DIFFER"}
    px = [lt[k]["purity"] for k in names]
    py = [lt[k]["best"]["mAP"] - lt[k]["base"]["mAP"] for k in names]
    order = np.argsort(px)
    ax.plot([px[i] for i in order], [py[i] for i in order], "-o", ms=3, lw=1.1,
            color=ACC)
    offs = {"resnet50": (4, -7), "dinov3_b": (4, -7),
            "csci_zeroshot": (-14, 7), "differ_zeroshot": (4, -9)}
    for i, k in enumerate(names):
        ax.annotate(names[k], (px[i], py[i]), textcoords="offset points",
                    xytext=offs[k], fontsize=5.2, color="#374151")
    ax.set_xlabel("cluster purity")
    ax.set_ylabel("mAP gain")
    ax.set_title("(b) impure clusters (LTCC)", loc="left")
    ax.grid(alpha=0.2, lw=0.4)

    # ---------------- (c) transfer ----------------
    ax = axes[2]
    vals = [62.42, 6.62]
    ax.bar([0, 1], vals, color=["#6b7280", ACC], width=0.55)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["PRCC", "CCVID"])
    ax.set_ylabel("baseline mAP")
    ax.set_title("(c) no transfer", loc="left")
    for i, v in enumerate(vals):
        ax.text(i, v + 1.8, f"{v:.1f}", ha="center", fontsize=5.8)
    ax.set_ylim(0, 78)
    ax.text(1, 26, "same encoder,\ngain $-0.16$", ha="center", fontsize=5.4,
            color="#374151")

    fig.tight_layout(pad=0.35)
    out = Path("paper_tip/fig/failure_regimes")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".svg"), format="svg")
    fig.savefig(out.with_suffix(".pdf"), format="pdf")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")
    print("  (a) gains:", list(zip([round(v,1) for v in x], y)))
    print("  (b) purity/gain:", list(zip([round(v,3) for v in px],
                                         [round(v,2) for v in py])))


if __name__ == "__main__":
    main()
