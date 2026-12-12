#!/usr/bin/env python3
"""Journal figures from cached analysis outputs.

Everything plotted here comes from results/journal/*, which
``experiments/journal_figures_data.py`` produced from the embedding dumps.  No
number is typed by hand.

    python scripts/make_journal_figures.py --data results/journal --out paper_tip/fig
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 160, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
COLORS = {"base": "#7f8c8d", "gpr": "#c0392b", "acc": "#2c3e50"}


def fig_cmc(data: Path, out: Path) -> None:
    files = sorted(data.glob("cmc_*.npz"))
    if not files:
        return
    fig, axes = plt.subplots(1, len(files), figsize=(2.1 * len(files), 1.9))
    if len(files) == 1:
        axes = [axes]
    for ax, f in zip(axes, files):
        d = np.load(f)
        x = np.arange(1, 21)
        ax.plot(x, d["cmc_base"][:20], color=COLORS["base"], lw=1.2, label="baseline")
        ax.plot(x, d["cmc_gpr"][:20], color=COLORS["gpr"], lw=1.2, label="+GPR")
        name = f.stem.replace("cmc_", "").replace("_", " ")
        ax.set_title(name, fontsize=8)
        ax.set_xlabel("rank")
        ax.set_ylabel("CMC")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=.25, lw=.4)
    axes[0].legend(frameon=False)
    fig.savefig(out / "fig_cmc.pdf")
    plt.close(fig)


def fig_sensitivity(data: Path, out: Path) -> None:
    files = sorted(Path("results").glob("c3c/c3c_*.json"))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    for f, style in zip(files, ["-o", "-s"]):
        d = json.loads(f.read_text())
        ks = sorted(int(k) for k in d["grid"])
        means = [d["grid"][str(k)]["mAP_mean"] for k in ks]
        stds = [d["grid"][str(k)]["mAP_std"] for k in ks]
        kt = d["k_true"]
        ax.errorbar(np.array(ks) / kt, means, yerr=stds, fmt=style, ms=3, lw=1,
                    capsize=2, label=d["label"])
    ax.axhline(0, color="none")
    ax.set_xlabel(r"$K / |\mathcal{I}|$")
    ax.set_ylabel("mAP")
    ax.legend(frameon=False)
    ax.grid(alpha=.25, lw=.4)
    fig.savefig(out / "fig_sensitivity.pdf")
    plt.close(fig)


def fig_distance(data: Path, out: Path) -> None:
    f = data / "disthist_prcc_csci.npz"
    if not f.exists():
        return
    d = np.load(f)
    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    bins = np.linspace(0, 2, 80)
    ax.hist(d["intra"], bins=bins, density=True, alpha=.55, color="#2980b9",
            label="same identity")
    ax.hist(d["inter"], bins=bins, density=True, alpha=.55, color="#c0392b",
            label="different identity")
    ax.set_xlabel("appearance distance")
    ax.set_ylabel("density")
    ax.legend(frameon=False)
    fig.savefig(out / "fig_distance.pdf")
    plt.close(fig)


def fig_generalization(data: Path, out: Path) -> None:
    f = data / "summary.json"
    if not f.exists():
        return
    s = json.loads(f.read_text())
    labels = list(s)
    base = [s[k]["mAP_base"] for k in labels]
    gpr = [s[k]["mAP_gpr"] for k in labels]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    ax.bar(x - .18, base, .34, color=COLORS["base"], label="baseline")
    ax.bar(x + .18, gpr, .34, color=COLORS["gpr"], label="+GPR")
    for i, (b, g) in enumerate(zip(base, gpr)):
        ax.text(i + .18, g + 1, f"+{g - b:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("prcc_", "P/").replace("ltcc_", "L/") for l in labels],
                       rotation=20, ha="right")
    ax.set_ylabel("mAP")
    ax.legend(frameon=False)
    fig.savefig(out / "fig_generalization.pdf")
    plt.close(fig)


def fig_convergence(logs: Path, out: Path) -> None:
    pat = re.compile(r"epoch\s+(\d+)\s+loss\s+([0-9.]+)")
    series = {}
    for name, path in {
        "PRCC ResNet-50": logs / "appearance.log",
        "LTCC ResNet-50": logs / "appearance_ltcc_s0.log",
    }.items():
        if not path.exists():
            continue
        ep, ls = [], []
        for line in path.read_text(errors="ignore").splitlines():
            m = pat.search(line)
            if m:
                ep.append(int(m.group(1))); ls.append(float(m.group(2)))
        if ep:
            series[name] = (ep, ls)
    if not series:
        return
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    for name, (ep, ls) in series.items():
        ax.plot(ep, ls, lw=1.2, label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss")
    ax.legend(frameon=False)
    ax.grid(alpha=.25, lw=.4)
    fig.savefig(out / "fig_convergence.pdf")
    plt.close(fig)


def fig_error_purity(data: Path, out: Path) -> None:
    f = data / "errdist_prcc_csci.json"
    if not f.exists():
        return
    rows = json.loads(f.read_text())
    if not rows:
        return
    centres = [(r["lo"] + r["hi"]) / 2 for r in rows]
    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    ax.plot(centres, [r["base_err"] for r in rows], "-o", ms=3, lw=1,
            color=COLORS["base"], label="baseline")
    ax.plot(centres, [r["gpr_err"] for r in rows], "-s", ms=3, lw=1,
            color=COLORS["gpr"], label="+GPR")
    ax.set_xlabel("purity of the nearest cluster")
    ax.set_ylabel("top-1 error")
    ax.legend(frameon=False)
    ax.grid(alpha=.25, lw=.4)
    fig.savefig(out / "fig_error_purity.pdf")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/journal")
    ap.add_argument("--logs", default=str(Path.home() / "kcodes/iareid/logs"))
    ap.add_argument("--out", default="paper_tip/fig")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fig_cmc(data, out)
    fig_sensitivity(data, out)
    fig_distance(data, out)
    fig_generalization(data, out)
    fig_convergence(Path(args.logs), out)
    fig_error_purity(data, out)
    print("figures written to", out)
    for p in sorted(out.glob("*.pdf")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
