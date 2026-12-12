#!/usr/bin/env python3
"""Panel (b) of the merged sensitivity figure: mAP against the weight lambda.

Values are the ones tabulated in Table VII, so the figure and the text cannot
drift apart. Drawn at the size it will occupy, half of a single column.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAM = ["0", "1", "3", "20", "1000"]
PRCC = {
    "ResNet-50": [27.74, 29.61, 30.66, 31.39, 31.50],
    "DINOv3-B":  [29.88, 32.10, 33.41, 34.44, 34.59],
    "CSCI":      [62.42, 66.89, 68.93, 70.39, 70.73],
    "DIFFER":    [64.67, 69.12, 71.22, 72.70, 73.02],
    "C2R-ReID":  [70.60, 71.82, 72.66, 73.42, 73.57],
}
LTCC = {
    "ResNet-50": [12.79, 15.03, 15.73, 15.99, 16.09],
    "DINOv3-B":  [15.90, 19.47, 20.72, 21.34, 21.50],
    "CSCI":      [29.07, 37.13, 39.95, 41.29, 41.33],
    "DIFFER":    [29.96, 38.37, 41.04, 42.03, 41.91],
}
plt.rcParams.update({"font.size": 6.2, "pdf.fonttype": 42, "font.family": "serif",
                     "figure.dpi": 300, "savefig.bbox": "tight"})
fig, ax = plt.subplots(figsize=(1.78, 1.15))
x = range(len(LAM))
for i, (k, v) in enumerate(PRCC.items()):
    ax.plot(x, v, marker="o", ms=2.2, lw=0.9, color="#1d4ed8",
            alpha=1.0 - 0.13 * i, label=None)
for i, (k, v) in enumerate(LTCC.items()):
    ax.plot(x, v, marker="s", ms=2.2, lw=0.9, color="#b45309",
            alpha=1.0 - 0.15 * i, linestyle="--")
ax.set_xticks(list(x)); ax.set_xticklabels(LAM)
ax.set_xlabel(r"$\lambda$")
ax.set_ylabel("mAP (%)")

ax.grid(True, lw=0.3, alpha=0.4)
ax.tick_params(length=2, pad=1.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
out = Path("paper_tip/fig/fig_lambda.pdf")
plt.savefig(out); plt.savefig(str(out).replace(".pdf", ".png"), dpi=200)
print("wrote", out)
