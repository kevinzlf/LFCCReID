#!/usr/bin/env python3
"""Figures for the paper from cached evaluation dumps (matplotlib, no seaborn).

fig_calibration.pdf : calibration curve (nominal vs empirical coverage)
fig_risk_coverage.pdf : risk-coverage curve for learned vs random reliability

The TikZ teaser and the identifiability schematic are drawn in LaTeX and need no
data; this script only produces the data-driven figures.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="dump with keys sigma, error, reliability")
    ap.add_argument("--out", default="paper/figs")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(args.npz)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sigma, error = d["sigma"].ravel(), d["error"].ravel()
    z = np.abs(error) / (sigma + 1e-9)
    levels = np.linspace(0.05, 0.95, 19)
    empirical = [(z <= np.quantile(z, q)).mean() for q in levels]

    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    ax.plot(levels, levels, "--", color="0.5", label="ideal")
    ax.plot(levels, empirical, "o-", ms=2.5, color="C0", label="IASG posterior")
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_calibration.pdf")

    if "reliability" in d:
        from iareid.calibration import risk_coverage_curve

        rng = np.random.default_rng(0)
        cov, risk = risk_coverage_curve(d["reliability"], error)
        _, risk_rand = risk_coverage_curve(rng.permutation(d["reliability"]), error)
        fig, ax = plt.subplots(figsize=(3.2, 2.6))
        ax.plot(cov, risk, color="C0", label="learned r(x)")
        ax.plot(cov, risk_rand, color="0.6", ls="--", label="shuffled r(x)")
        ax.set_xlabel("coverage")
        ax.set_ylabel("selective error")
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "fig_risk_coverage.pdf")

    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
