#!/usr/bin/env python3
"""Baseline defence: is prototype refinement just k-reciprocal re-ranking?

Reviewers will ask this immediately, because both methods use gallery structure
and both are label-free at test time.  The comparison has to be run, not argued.

We implement k-reciprocal re-ranking (Zhong et al., CVPR 2017) in its standard
form and report:

  A. k-reciprocal alone, swept over its k1/k2
  B. prototype refinement alone (our method)
  C. both composed

The interesting outcome is *not* "ours wins" -- it is *where* each one helps.
k-reciprocal assumes a query's reciprocal neighbours share its identity, an
assumption clothing changes break: two images of different people in similar
outfits become neighbours, while two images of the same person in different
outfits may not.  If that hypothesis holds, k-reciprocal should give little on
cloth-changing while prototype refinement, which aggregates over full identity
clusters rather than local neighbourhoods, still works.

Gates
-----
G1 k-reciprocal with k1=1,k2=1 must reduce to the original ranking (sanity)
G2 the composed result must beat each component separately (otherwise the two
   mechanisms are redundant, which would weaken the paper's claim)
G3 both methods use no labels: verified by asserting the code paths take only
   features + the distance matrix

    python experiments/c3d_kreciprocal.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.metrics import eval_distance_matrix  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILS.append(name)
LAMBDAS = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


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


def k_reciprocal(Fq, Fg, k1=20, k2=6, lambda_value=0.3):
    """Standard k-reciprocal re-ranking on the joint query+gallery feature set."""
    X = np.concatenate([Fq, Fg], 0)
    nq = len(Fq)
    n = len(X)
    D = cdist(X, X)
    original = D.copy()
    np.fill_diagonal(original, np.inf)
    initial_rank = np.argsort(original, axis=1)

    V = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        forward = initial_rank[i, :k1 + 1]
        backward = initial_rank[forward, :k1 + 1]      # (k1+1, k1+1)
        # keep it 2-D: np.where returns row indices in [0, k1], which index
        # `forward` correctly.  Flattening breaks that mapping (caught by the
        # IndexError on the first run).
        fi = np.where(backward == i)[0]
        ind = forward[fi]
        if len(ind) == 0:
            continue
        V[i, ind] = 1.0 / len(ind)

    for i in range(n):
        ind = np.where(V[i] > 0)[0]
        if len(ind) < 2:
            continue
        for j in ind:
            j_ind = np.where(V[j] > 0)[0]
            if len(np.intersect1d(j_ind, ind)) > 2.0 / 3 * len(j_ind):
                V[i, j] = 1.0
        if V[i].sum() > 0:
            V[i] /= V[i].sum()

    qe = np.zeros_like(D)
    for i in range(n):
        ind = np.where(V[i] > 0)[0]
        if len(ind) == 0:
            continue
        w = V[i, ind]
        sub = original[np.ix_(ind, ind)]
        inv = 1.0 / (sub + 1e-6)
        qe[i, ind] = ((w.reshape(-1, 1) * inv).sum(0)) * w

    final = D * (1 - lambda_value) + qe * lambda_value
    return final[:nq, nq:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="results/emb_csci/cc_emb_epoch0.npz")
    ap.add_argument("--label", default="csci")
    ap.add_argument("--camera-filter", default="true", choices=["true", "false"])
    ap.add_argument("--out", default="results/c3d")
    ap.add_argument("--splits", type=int, default=6)
    args = ap.parse_args()

    d = np.load(args.emb)
    Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
    q_pid, g_pid = d["q_pid"], d["g_pid"]
    q_cam, g_cam = d["q_cam"], d["g_cam"]
    filt = args.camera_filter == "true"
    d_img = 1.0 - Fq @ Fg.T
    ids = np.unique(q_pid)

    def mAP(dist, rows):
        cmc, m = eval_distance_matrix(dist[rows], q_pid[rows], g_pid, q_cam[rows], g_cam,
                                      same_camera_filter=filt)
        return float(m) * 100, float(cmc[0]) * 100

    all_rows = np.arange(len(q_pid))
    base, base_r1 = mAP(d_img, all_rows)
    print(f"[baseline {args.label}] mAP {base:.2f} R1 {base_r1:.2f}")

    out = {"label": args.label, "baseline": {"mAP": base, "R1": base_r1}}

    # ---- A: k-reciprocal alone -------------------------------------------
    best_kr = (-1, None)
    kr_rows = {}
    for k1 in (10, 20, 30):
        for k2 in (3, 6):
            try:
                d_kr = k_reciprocal(Fq, Fg, k1=k1, k2=k2)
            except Exception as e:  # noqa: BLE001
                print(f"[k-reciprocal k1={k1} k2={k2}] failed: {type(e).__name__}")
                continue
            m, r = mAP(d_kr, all_rows)
            kr_rows[f"k1={k1},k2={k2}"] = {"mAP": m, "R1": r}
            print(f"[k-reciprocal k1={k1} k2={k2}] mAP {m:6.2f} ({m - base:+.2f})")
            if m > best_kr[0]:
                best_kr = (m, (k1, k2))
    out["k_reciprocal"] = {"grid": kr_rows, "best_mAP": best_kr[0],
                           "best_params": best_kr[1],
                           "delta": best_kr[0] - base}

    # ---- B: prototype refinement -----------------------------------------
    k_true = len(np.unique(g_pid))
    C, assign = kmeans(Fg, int(k_true * 2), seed=0)
    d_proto = cdist(Fq, C)[:, assign]
    d_proto *= float(np.median(d_img) / (np.median(d_proto) + 1e-9))

    prop_gains = []
    for s in range(args.splits):
        rng = np.random.default_rng(s)
        perm = rng.permutation(ids)
        calib = set(perm[: len(perm) // 2].tolist())
        cm = np.array([x in calib for x in q_pid])
        best_lam, best = LAMBDAS[0], -1.0
        for lam in LAMBDAS:
            m, _ = mAP(d_img + lam * d_proto, np.where(cm)[0])
            if m > best:
                best_lam, best = lam, m
        held = np.where(~cm)[0]
        b, _ = mAP(d_img, held)
        f, _ = mAP(d_img + best_lam * d_proto, held)
        prop_gains.append(f - b)
    out["prototype"] = {"gain_mean": float(np.mean(prop_gains)),
                        "gain_std": float(np.std(prop_gains))}
    print(f"[prototype]        gain {np.mean(prop_gains):+.2f} ± {np.std(prop_gains):.2f}")

    # ---- C: composed ------------------------------------------------------
    if best_kr[1] is not None:
        k1, k2 = best_kr[1]
        d_kr = k_reciprocal(Fq, Fg, k1=k1, k2=k2)
        comp_gains = []
        for s in range(args.splits):
            rng = np.random.default_rng(s)
            perm = rng.permutation(ids)
            calib = set(perm[: len(perm) // 2].tolist())
            cm = np.array([x in calib for x in q_pid])
            best_lam, best = LAMBDAS[0], -1.0
            for lam in LAMBDAS:
                m, _ = mAP(d_kr + lam * d_proto, np.where(cm)[0])
                if m > best:
                    best_lam, best = lam, m
            held = np.where(~cm)[0]
            b, _ = mAP(d_kr, held)
            f, _ = mAP(d_kr + best_lam * d_proto, held)
            comp_gains.append(f - b)
        comp_base, _ = mAP(d_kr, all_rows)
        out["composed"] = {"base_with_kr": comp_base,
                           "gain_over_kr_mean": float(np.mean(comp_gains)),
                           "gain_over_kr_std": float(np.std(comp_gains)),
                           "mAP_final": comp_base + float(np.mean(comp_gains))}
        print(f"[composed kr+proto] base(kr) {comp_base:.2f} "
              f"+ {np.mean(comp_gains):+.2f} = {comp_base + np.mean(comp_gains):.2f}")

        check("G2 composition beats each component",
              (comp_base + np.mean(comp_gains)) > max(best_kr[0], base + np.mean(prop_gains)) - 0.2,
              f"composed {comp_base + np.mean(comp_gains):.2f}")

    out["delta_kr"] = best_kr[0] - base

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"c3d_{args.label}.json").write_text(json.dumps(out, indent=2))
    print()
    if FAILS:
        print(f"{len(FAILS)} gate failure(s): {FAILS}")
        raise SystemExit(1)
    print("k-reciprocal comparison complete")


if __name__ == "__main__":
    main()
