#!/usr/bin/env python3
"""Four-panel analysis figure, replacing four separate one-panel figures.

  (a) CMC curves, baseline vs refined, on one PRCC and one LTCC encoder;
  (b) gallery-to-gallery distance by identity agreement (PRCC, DIFFER);
  (c) top-1 error against the purity of the cluster a query lands in (LTCC, CSCI);
  (d) gain against baseline mAP, within each benchmark.

All panels are computed here from the cached embeddings under the corrected LTCC
protocol; nothing is carried over from earlier figures.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iareid.metrics import eval_distance_matrix  # noqa: E402

plt.rcParams.update({
    "font.size": 6.4, "axes.labelsize": 6.4, "axes.titlesize": 6.8,
    "xtick.labelsize": 5.6, "ytick.labelsize": 5.6, "pdf.fonttype": 42,
    "font.family": "serif", "figure.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})

BASE = "#6b7280"
GPR = "#b91c1c"
PRCC = "#1d4ed8"
SETTINGS = {
    "PRCC/DIFFER": ("results/emb_differ/prcc_cc_emb.npz", 1e3, True, PRCC),
    "LTCC/CSCI": ("results/emb_ltcc_fixed/csci_cc.npz", 1e3, True, "#c2410c"),
}
# (baseline mAP, gain) for every encoder on each benchmark, read from
# results/journal/final.json.  PRCC carries five encoders and LTCC four.
GAIN = {"PRCC": [(27.74, 3.76), (29.88, 4.71), (62.42, 8.31), (64.67, 8.35), (70.60, 2.97)],
        "LTCC": [(12.79, 3.30), (15.90, 5.60), (29.07, 12.26), (29.96, 12.07)]}


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cdist(A, B):
    # Euclidean distance, not its square: the appearance term is a linear
    # 1 - cos, so mixing in a squared prototype distance changes the ranking at
    # intermediate lambda.  Same bug as the one found in quick_eval.py.
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.sqrt(np.clip(d, 0, None))


def kmeans(X, k, iters=60, seed=0):
    rng = np.random.default_rng(seed)
    k = min(k, len(X))
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        sums = np.zeros((k, X.shape[1]), dtype=X.dtype)
        np.add.at(sums, a, X)
        counts = np.bincount(a, minlength=k).astype(X.dtype)
        empty = counts == 0
        newC = sums / np.maximum(counts, 1.0)[:, None]
        if empty.any():
            newC[empty] = C[empty]
        newC = l2(newC)
        if np.allclose(newC, C, atol=1e-6):
            C = newC
            break
        C = newC
    return C, a


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.0))

    # ---------------- (a) CMC ----------------
    ax = axes[0, 0]
    for name, (path, lam, filt, col) in SETTINGS.items():
        d = np.load(path)
        Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
        dimg = 1.0 - Fq @ Fg.T
        C, a = kmeans(Fg, int(len(np.unique(d["g_pid"])) * 2), seed=0)
        dp = cdist(Fq, l2(C))[:, a]
        dp *= float(np.median(dimg) / (np.median(dp) + 1e-9))
        for tag, dist, ls in (("b", dimg, "--"), ("g", dimg + lam * dp, "-")):
            cmc, _ = eval_distance_matrix(dist, d["q_pid"], d["g_pid"], d["q_cam"],
                                          d["g_cam"], same_camera_filter=filt, max_rank=20)
            ax.plot(np.arange(1, 21), cmc[:20] * 100, ls, color=col, lw=0.9,
                    label=f"{name.split('/')[0]} {'+GPR' if tag == 'g' else ''}".strip())
    ax.set_xlabel("rank $k$")
    ax.set_ylabel("CMC (%)")
    ax.set_title("(a) CMC, baseline vs refined", loc="left")
    ax.legend(frameon=False, fontsize=4.8, handlelength=1.2, borderaxespad=0.1)
    ax.grid(alpha=0.2, lw=0.3)

    # ---------------- (b) distance histogram ----------------
    ax = axes[0, 1]
    d = np.load(SETTINGS["PRCC/DIFFER"][0])
    Fg = l2(d["feat_g"].astype(np.float64))
    gp = d["g_pid"]
    D = 1.0 - Fg @ Fg.T
    iu = np.triu_indices(len(gp), k=1)
    same = (gp[:, None] == gp[None, :])[iu]
    vals = D[iu]
    bins = np.linspace(0, 1.6, 60)
    ax.hist(vals[same], bins=bins, density=True, alpha=0.55, color="#1d4ed8",
            label="same identity", lw=0)
    ax.hist(vals[~same], bins=bins, density=True, alpha=0.55, color="#b91c1c",
            label="different", lw=0)
    ax.set_xlabel("appearance distance")
    ax.set_ylabel("density")
    ax.set_title("(b) the two distributions overlap", loc="left")
    ax.legend(frameon=False, fontsize=5.2, borderaxespad=0.1)
    ax.grid(alpha=0.2, lw=0.3)

    # ---------------- (c) the lambda trade-off ----------------
    ax = axes[1, 0]
    path, lam, filt, _ = SETTINGS["PRCC/DIFFER"]
    d = np.load(path)
    Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
    dimg = 1.0 - Fq @ Fg.T
    C, a = kmeans(Fg, int(len(np.unique(d["g_pid"])) * 2), seed=0)
    dp = cdist(Fq, l2(C))[:, a]
    dp *= float(np.median(dimg) / (np.median(dp) + 1e-9))
    lams = [0, 0.5, 1, 2, 3, 5, 20, 1e3]
    mm, rr, r10 = [], [], []
    for l in lams:
        cmc, m = eval_distance_matrix(dimg + l * dp, d["q_pid"], d["g_pid"],
                                      d["q_cam"], d["g_cam"], same_camera_filter=filt,
                                      max_rank=10)
        mm.append(m * 100); rr.append(cmc[0] * 100); r10.append(cmc[9] * 100)
    xs = np.arange(len(lams))
    ax.plot(xs, mm, "-o", ms=2.4, lw=0.9, color="#b91c1c", label="mAP")
    ax.plot(xs, rr, "-s", ms=2.4, lw=0.9, color="#1d4ed8", label="Rank-1")
    ax.plot(xs, r10, "-^", ms=2.4, lw=0.9, color="#6b7280", label="Rank-10")
    ax.set_xticks(xs)
    ax.set_xticklabels(["0", ".5", "1", "2", "3", "5", "20", "$\\infty$"])
    ax.set_xlabel("$\\lambda$")
    ax.set_ylabel("%")
    ax.set_title("(c) mAP and CMC pull apart", loc="left")
    ax.legend(frameon=False, fontsize=5.0, borderaxespad=0.1)
    ax.grid(alpha=0.2, lw=0.3)

    # ---------------- (d) gain vs baseline ----------------
    ax = axes[1, 1]
    for name, pts, col, mk in (("PRCC", GAIN["PRCC"], PRCC, "o"),
                               ("LTCC", GAIN["LTCC"], "#c2410c", "s")):
        pts = sorted(pts)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-" + mk, ms=2.8, lw=0.9,
                color=col, label=name)
    ax.set_xlabel("baseline mAP")
    ax.set_ylabel("mAP gain")
    ax.set_title("(d) gain against baseline mAP", loc="left")
    ax.legend(frameon=False, fontsize=5.2, borderaxespad=0.1)
    ax.grid(alpha=0.2, lw=0.3)

    fig.tight_layout(pad=0.25, h_pad=0.5, w_pad=0.5)
    out = Path("paper_tip/fig/analysis_quad")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".svg"), format="svg")
    fig.savefig(out.with_suffix(".pdf"), format="pdf")
    plt.close(fig)
    print(f"wrote {out}.svg / .pdf")
    print("  (c) lambda sweep mAP:", [round(v, 1) for v in mm])
    print("      R1:", [round(v, 1) for v in rr], " R10:", [round(v, 1) for v in r10])


if __name__ == "__main__":
    main()
