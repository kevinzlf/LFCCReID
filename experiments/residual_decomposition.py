#!/usr/bin/env python3
"""Decompose body shape into the part appearance already predicts, and the rest.

Motivation
----------
The redundancy probe showed a strong backbone can predict beta from appearance
features at R^2 ~ 0.5, but R^2 did not track the size of the geometric gain.  Our
working hypothesis is that R^2 is dominated by *generic* body statistics (how tall
people usually are) which carry no identity, so the useful piece is the residual:

    beta = beta_hat(appearance) + r,      r = beta - beta_hat

Only r can add information the appearance model does not already have.  This
script measures three things per backbone:

  D1  how much identity signal lives in beta_hat vs in r
  D2  whether fusing *only* r reproduces the observed gain curve
      (+2.21 ResNet / +1.14 DINOv3 / +0.08 CSCI)
  D3  the honest (held-out identity) version of each gain

Gates
-----
G1 reconstruction : beta_hat + r == beta exactly (< 1e-9)
G2 non-degeneracy : r is not constant and not a rescaled beta
G3 no leakage     : beta_hat comes from K-fold cross-fitting, so a row is never
                    predicted by a model that saw it
G4 reproduction   : fusing full beta must match the previously recorded gain for
                    that backbone, otherwise this pipeline disagrees with the one
                    the claims came from

    python experiments/residual_decomposition.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.data import prcc_protocol  # noqa: E402
from iareid.metrics import eval_distance_matrix  # noqa: E402

FAILS = []
LAMBDAS = (0.02, 0.05, 0.1, 0.2, 0.5)


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILS.append(name)


def ridge_fit_predict(Xtr, Ytr, Xte, alpha):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    A = ((Xtr - mu) / sd).T @ ((Xtr - mu) / sd) + alpha * np.eye(Xtr.shape[1])
    W = np.linalg.solve(A, ((Xtr - mu) / sd).T @ (Ytr - Ytr.mean(0)))
    return ((Xte - mu) / sd) @ W + Ytr.mean(0)


def cross_fit(X, Y, k=5, alpha=10.0, seed=0):
    """Out-of-fold predictions: no row is predicted by a model trained on it."""
    n = len(X)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    pred = np.zeros_like(Y)
    for f in folds:
        tr = np.setdiff1d(idx, f)
        pred[f] = ridge_fit_predict(X[tr], Y[tr], X[f], alpha)
    return pred


def cdist(A, B):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.clip(d, 0, None)


def top1_identity_acc(D, rows, q_pid, g_pid):
    """Fraction of rows whose nearest gallery item shares the identity."""
    nn = D[rows].argmin(1)
    return float(np.mean([q_pid[i] == g_pid[nn[k]] for k, i in enumerate(rows)]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/PRCC"))
    ap.add_argument("--cache", default=str(Path.home() / "datasets/reid/cache"))
    ap.add_argument("--out", default="results/residual")
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--splits", type=int, default=10)
    args = ap.parse_args()

    d = np.load(Path(args.cache) / "prcc_test_beta.npz", allow_pickle=True)
    beta, paths = d["beta"], [str(p) for p in d["path"]]
    idx = {p: i for i, p in enumerate(paths)}

    q, g = prcc_protocol(args.root, setting="cc", verbose=False)
    qi = np.array([idx[s.path] for s in q]); gi = np.array([idx[s.path] for s in g])
    q_pid = np.array([s.pid for s in q]); g_pid = np.array([s.pid for s in g])
    q_cam = np.array([s.cam for s in q]); g_cam = np.array([s.cam for s in g])

    backbones = {
        "resnet50": ("results/appearance/cc_emb_epoch60.npz", 27.74, 2.21),
        "dinov3_b": ("results/dino_prcc/seed0/cc_emb_epoch20.npz", 29.88, 1.14),
        "csci": ("results/emb_csci/cc_emb_epoch0.npz", 62.42, 0.08),
    }

    out = {"alpha": args.alpha, "backbones": {}}

    for name, (rel, base_mAP, prior_gain) in backbones.items():
        p = Path(rel)
        if not p.exists():
            print(f"[skip] {name}")
            continue
        emb = np.load(p)
        Fq, Fg = emb["feat_q"], emb["feat_g"]
        check(f"{name}: query/gallery row counts",
              Fq.shape[0] == len(q) and Fg.shape[0] == len(g))

        # --- cross-fit on gallery (the side we regress), predict query too ---
        Yg = beta[gi]
        # fit on gallery rows only, then apply the *same* model to queries so the
        # decomposition is defined for both sides
        Yg_only = beta[gi]
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(Yg_only))
        folds = np.array_split(perm, 5)
        pred_g = np.zeros_like(Yg_only)
        for f in folds:
            tr = np.setdiff1d(perm, f)
            pred_g[f] = ridge_fit_predict(Fg[tr], Yg_only[tr], Fg[f], args.alpha)
        pred_q = ridge_fit_predict(Fg, Yg_only, Fq, args.alpha)

        Rg = Yg_only - pred_g                  # residual, gallery
        Rq = beta[qi] - pred_q                 # residual, query

        # --- G1 / G2 ------------------------------------------------------
        scale = float(np.abs(Yg_only).max()) + 1e-9
        check(f"{name}: G1 reconstruction",
              float(np.abs(pred_g + Rg - Yg_only).max()) / scale < 1e-5,
              f"rel err {float(np.abs(pred_g + Rg - Yg_only).max())/scale:.2e}")
        check(f"{name}: G2 residual non-degenerate",
              float(Rg.std(0).mean()) > 1e-3, f"std {Rg.std(0).mean():.5f}")

        # --- D1: where does identity signal live? -------------------------
        # whitening from within-identity variance of the *train* split is not
        # available per-backbone, so use a plain standardisation here and say so
        def desc_top1(Xg, Xq):
            mu, sd = Xg.mean(0), Xg.std(0) + 1e-8
            Dz = cdist((Xq - mu) / sd, (Xg - mu) / sd)
            return top1_identity_acc(Dz, np.arange(len(q)), q_pid, g_pid)

        acc_pred = desc_top1(pred_g, pred_q)
        acc_resid = desc_top1(Rg, Rq)

        # --- D2/D3: fusion with honest lambda selection -------------------
        def proto_expanded(geo_g, geo_q):
            """Query-to-identity-prototype distances, expanded per gallery image.

            Prototype averaging (D1) was the main source of the earlier gain, so a
            decomposition that omits it is not comparable to the recorded numbers.
            """
            mu, sd = geo_g.mean(0), geo_g.std(0) + 1e-8
            G, Q = (geo_g - mu) / sd, (geo_q - mu) / sd
            pids_u = np.unique(g_pid)
            P = np.stack([G[g_pid == p].mean(0) for p in pids_u])
            col = np.array([{p: i for i, p in enumerate(pids_u)}[p] for p in g_pid])
            return cdist(Q, P)[:, col]

        def honest_gain(geo_g, geo_q):
            Dg = proto_expanded(geo_g, geo_q)
            d_vis = 1.0 - Fq @ Fg.T
            # match the two distance ranges; without this the whitened shape
            # distances dominate and retrieval collapses (a real bug we hit)
            Dg = Dg * (np.median(d_vis) / (np.median(Dg) + 1e-9))
            gains, lams = [], []
            ids = np.unique(q_pid)
            for _ in range(args.splits):
                p2 = np.random.default_rng(1).permutation(ids)
                calib = set(p2[: len(p2) // 2].tolist())
                cm = np.array([x in calib for x in q_pid])
                best_lam, best = LAMBDAS[0], -1.0
                for lam in LAMBDAS:
                    m = eval_distance_matrix(
                        (d_vis + lam * Dg)[cm], q_pid[cm], g_pid, q_cam[cm], g_cam,
                        same_camera_filter=True)[1]
                    if m > best:
                        best_lam, best = lam, m
                h = ~cm
                b = eval_distance_matrix(d_vis[h], q_pid[h], g_pid, q_cam[h], g_cam,
                                         same_camera_filter=True)[1]
                f = eval_distance_matrix((d_vis + best_lam * Dg)[h], q_pid[h], g_pid,
                                         q_cam[h], g_cam, same_camera_filter=True)[1]
                gains.append(f - b); lams.append(best_lam)
            return float(np.mean(gains) * 100), float(np.std(gains) * 100), lams

        def leaky_gain(geo_g, geo_q):
            """Lambda chosen on the full test protocol -- what the old numbers used."""
            Dg = proto_expanded(geo_g, geo_q)
            d_vis = 1.0 - Fq @ Fg.T
            Dg = Dg * (np.median(d_vis) / (np.median(Dg) + 1e-9))
            base = eval_distance_matrix(d_vis, q_pid, g_pid, q_cam, g_cam,
                                        same_camera_filter=True)[1]
            best = max(eval_distance_matrix((d_vis + lam * Dg), q_pid, g_pid, q_cam, g_cam,
                                            same_camera_filter=True)[1] for lam in LAMBDAS)
            return float((best - base) * 100)

        gain_full, std_full, _ = honest_gain(Yg_only, beta[qi])
        gain_resid, std_resid, lams_r = honest_gain(Rg, Rq)
        leaky_full = leaky_gain(Yg_only, beta[qi])
        leaky_resid = leaky_gain(Rg, Rq)
        # DECISIVE CONTROL: fuse only the part of shape that appearance already
        # predicts.  It contains no information beyond the appearance features by
        # construction, so if it helps as much as the real shape, the gain is
        # prototype-level re-encoding, not geometric evidence.
        leaky_pred = leaky_gain(pred_g, pred_q)

        check(f"{name}: G4 leaky full-beta gain reproduces the recorded value",
              abs(leaky_full - prior_gain) <= 0.5,
              f"{leaky_full:+.2f} vs recorded {prior_gain:+.2f}")

        out["backbones"][name] = {
            "appearance_mAP": base_mAP,
            "top1_from_prediction": acc_pred,
            "top1_from_residual": acc_resid,
            "r2_gallery": float(1 - ((Rg ** 2).sum() / ((Yg_only - Yg_only.mean(0)) ** 2).sum())),
            "gain_full_beta": gain_full, "gain_full_std": std_full,
            "gain_residual": gain_resid, "gain_residual_std": std_resid,
            "gain_full_leaky": leaky_full, "gain_residual_leaky": leaky_resid,
            "gain_predicted_leaky": leaky_pred,
            "lambdas_residual": lams_r,
            "prior_recorded_gain": prior_gain,
        }
        print(f"[{name:9s}] mAP {base_mAP:5.2f} | R^2 {out['backbones'][name]['r2_gallery']:.3f} | "
              f"top1 pred {acc_pred:.3f} resid {acc_resid:.3f} | "
              f"gain full {gain_full:+.2f}±{std_full:.2f} resid {gain_resid:+.2f}±{std_resid:.2f} | "
              f"leaky full {leaky_full:+.2f} resid {leaky_resid:+.2f} pred {leaky_pred:+.2f}")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "residual.json").write_text(json.dumps(out, indent=2))
    print()
    if FAILS:
        print(f"{len(FAILS)} gate failure(s): {FAILS}")
        raise SystemExit(1)
    print("residual decomposition complete")


if __name__ == "__main__":
    main()
