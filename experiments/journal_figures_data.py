#!/usr/bin/env python3
"""Compute every quantity the journal figures and tables need, from cached features.

One script, one output directory, so that every plotted number has a single
traceable source.  Nothing here trains or re-extracts features; it reads the
embedding dumps produced by the experiments and writes:

  cmc_{label}.npz        CMC curves, baseline vs +GPR
  percam_{label}.json    per-camera mAP for both arms
  errdist_{label}.json   top-1 errors binned by cluster purity
  disthist_{label}.npz   intra/inter identity distance histograms, both arms

    python experiments/journal_figures_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.metrics import eval_distance_matrix  # noqa: E402


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cdist(A, B):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.clip(d, 0, None)


def kmeans(X, k, iters=60, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    assign = None
    for _ in range(iters):
        assign = (X @ C.T).argmax(1)
        newC = np.stack([X[assign == j].mean(0) if (assign == j).any() else C[j]
                         for j in range(k)])
        newC = l2(newC)
        if np.allclose(newC, C, atol=1e-6):
            C = newC
            break
        C = newC
    return C, assign


def purity(assign, pid):
    total = 0
    for j in np.unique(assign):
        m = assign == j
        if m.any():
            total += np.bincount(pid[m]).max()
    return total / len(pid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/journal")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--k-mult", type=float, default=2.0)
    args = ap.parse_args()

    # lambda is the value selected on the calibration half in honest_lambda.py;
    # figures and tables must use the same operating point or they contradict
    configs = {
        "prcc_resnet50": dict(emb="results/appearance/cc_emb_epoch60.npz", filt=True, lam=1e3),
        "prcc_dinov3b": dict(emb="results/dino_prcc/seed0/cc_emb_epoch20.npz", filt=True, lam=1e3),
        "prcc_csci": dict(emb="results/emb_csci/cc_emb_epoch0.npz", filt=True, lam=1e3),
        "ltcc_resnet50": dict(emb="results/appearance_ltcc/seed0/cc_emb_epoch60.npz", filt=False, lam=1.5),
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}

    for label, cfg in configs.items():
        p = Path(cfg["emb"])
        if not p.exists():
            print(f"[skip] {label}: {p} missing")
            continue
        d = np.load(p)
        Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
        q_pid, g_pid = d["q_pid"], d["g_pid"]
        q_cam, g_cam = d["q_cam"], d["g_cam"]
        filt = cfg["filt"]

        d_img = 1.0 - Fq @ Fg.T
        C, assign = kmeans(Fg, int(len(np.unique(g_pid)) * args.k_mult), seed=0)
        d_proto = cdist(Fq, C)[:, assign]
        d_proto *= float(np.median(d_img) / (np.median(d_proto) + 1e-9))
        d_gpr = d_img + cfg["lam"] * d_proto

        def curve(dist):
            cmc, mAP = eval_distance_matrix(dist, q_pid, g_pid, q_cam, g_cam,
                                            same_camera_filter=filt)
            return cmc, float(mAP) * 100

        cmc_b, mAP_b = curve(d_img)
        cmc_g, mAP_g = curve(d_gpr)
        np.savez(out / f"cmc_{label}.npz", cmc_base=cmc_b, cmc_gpr=cmc_g,
                 mAP_base=mAP_b, mAP_gpr=mAP_g)

        # ---- per camera ---------------------------------------------------
        percam = {}
        for cam in np.unique(g_cam):
            m = g_cam == cam
            if m.sum() < 50:
                continue
            _, b = eval_distance_matrix(d_img[:, m], q_pid, g_pid[m], q_cam, g_cam[m],
                                        same_camera_filter=filt)
            _, g = eval_distance_matrix(d_gpr[:, m], q_pid, g_pid[m], q_cam, g_cam[m],
                                        same_camera_filter=filt)
            percam[str(int(cam))] = {"base": float(b) * 100, "gpr": float(g) * 100,
                                     "n_gallery": int(m.sum())}
        (out / f"percam_{label}.json").write_text(json.dumps(percam, indent=2))

        # ---- error analysis: is the top-1 error concentrated where clusters
        # are impure?  For each gallery cluster we know its majority fraction;
        # a query inherits the purity of the cluster it lands closest to.
        top1 = d_gpr.argmin(1)
        correct = g_pid[top1] == q_pid
        cluster_of = assign[top1]
        cl_purity = {}
        for j in np.unique(assign):
            m = assign == j
            if m.any():
                cl_purity[j] = float(np.bincount(g_pid[m]).max() / m.sum())
        pur = np.array([cl_purity[c] for c in cluster_of])
        bins = np.linspace(0, 1, 6)
        errdist = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (pur >= lo) & (pur < hi) if hi < 1 else (pur >= lo) & (pur <= hi)
            if m.sum() == 0:
                continue
            errdist.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                            "base_err": float(1 - (g_pid[d_img.argmin(1)][m] == q_pid[m]).mean()),
                            "gpr_err": float(1 - correct[m].mean())})
        (out / f"errdist_{label}.json").write_text(json.dumps(errdist, indent=2))

        # ---- distance histograms ------------------------------------------
        # gallery-to-gallery appearance distances, split by identity agreement,
        # plus the prototype distance for each pair (the term GPR adds)
        d_gg = 1.0 - Fg @ Fg.T
        same_g = g_pid[:, None] == g_pid[None, :]
        iu = np.triu_indices(len(g_pid), k=1)
        np.savez(out / f"disthist_{label}.npz",
                 intra=d_gg[iu][same_g[iu]],
                 inter=d_gg[iu][~same_g[iu]],
                 proto_gallery=d_proto.mean(0))

        summary[label] = {"mAP_base": mAP_b, "mAP_gpr": mAP_g,
                          "delta": mAP_g - mAP_b,
                          "purity": purity(assign, g_pid)}
        print(f"[{label:14s}] base {mAP_b:6.2f}  +GPR {mAP_g:6.2f}  "
              f"({mAP_g - mAP_b:+.2f})  purity {summary[label]['purity']:.3f}")

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {len(summary)} settings to {out}")


if __name__ == "__main__":
    main()
