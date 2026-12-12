#!/usr/bin/env python3
"""C3b: inject gallery-prototype evidence into the *standard* protocol.

C3 showed that averaging gallery features per identity beats a single
representative by +3.4 mAP, but it did so under a 71-item gallery, which is not
the benchmark protocol.  To keep the comparison honest we stay in the standard
3384-item protocol and add the prototype as an extra term instead of collapsing:

    d(i, j) = d_img(i, j) + lambda * d_proto(i, id(j))

Every gallery item keeps its own image distance, so mAP is directly comparable to
the published 62.42.  The prototype distance is computed from *gallery* features
only -- no query labels, no training.

Gates
-----
G1 lambda = 0 reproduces the baseline exactly
G2 the prototype term is not constant across identities (it carries information)
G3 prototypes built from shuffled identities must not help (control)
G4 honest lambda selection: choose lambda on one half of the query identities and
   report on the other, averaged over repeats

    python experiments/c3b_prototype_fusion.py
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
LAMBDAS = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILS.append(name)


def _kmeans(X, k, iters=50, seed=0):
    """Plain spherical k-means; returns (centroids, assignment)."""
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    assign = None
    for _ in range(iters):
        assign = (X @ C.T).argmax(1)
        newC = np.stack([X[assign == j].mean(0) if (assign == j).any() else C[j]
                         for j in range(k)])
        newC = newC / (np.linalg.norm(newC, axis=1, keepdims=True) + 1e-12)
        if np.allclose(newC, C, atol=1e-6):
            C = newC
            break
        C = newC
    return C, assign


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cdist(A, B):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.clip(d, 0, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="results/emb_csci/cc_emb_epoch0.npz")
    ap.add_argument("--label", default="csci")
    ap.add_argument("--out", default="results/c3b")
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--k-mult", type=float, default=2.0)
    ap.add_argument("--camera-filter", default="true", choices=["true", "false"],
                    help="LTCC query/gallery share cameras; the filter must be off")
    ap.add_argument("--mode", default="oracle", choices=["oracle", "cluster"],
                    help="oracle = gallery labels (NOT standard protocol); cluster = label-free")
    args = ap.parse_args()

    d = np.load(args.emb)
    Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
    q_pid, g_pid = d["q_pid"], d["g_pid"]
    q_cam, g_cam = d["q_cam"], d["g_cam"]

    d_img = 1.0 - Fq @ Fg.T

    if args.mode == "oracle":
        # uses gallery identity labels -- reported only to bound what the idea can
        # give, never as a protocol-legal number
        pids = np.unique(g_pid)
        C = l2(np.stack([Fg[g_pid == p].mean(0) for p in pids]))
        col = np.array([{p: i for i, p in enumerate(pids)}[p] for p in g_pid])
    else:
        # label-free: k-means on gallery features, prototypes = cluster centroids
        k = int(len(np.unique(g_pid)) * args.k_mult)
        C, col = _kmeans(Fg, k, seed=0)
        C = l2(C)
    d_proto = cdist(Fq, C)[:, col]
    scale = float(np.median(d_img) / (np.median(d_proto) + 1e-9))
    d_proto = d_proto * scale

    def mAP(dist, rows=None):
        if rows is None:
            rows = np.arange(len(q_pid))
        cmc, m = eval_distance_matrix(dist[rows], q_pid[rows], g_pid, q_cam[rows], g_cam,
                                      same_camera_filter=(args.camera_filter == "true"))
        return float(m) * 100, float(cmc[0]) * 100

    base_mAP, base_r1 = mAP(d_img)
    print(f"[baseline] mAP {base_mAP:.2f} R1 {base_r1:.2f}")

    # ---- G1 / G2 ----------------------------------------------------------
    zero = d_img + 0.0 * d_proto
    check("G1 lambda=0 reproduces the baseline", float(np.abs(zero - d_img).max()) < 1e-12)
    check("G2 prototype term varies across identities",
          float(d_proto[:, col].std(0).mean()) > 1e-6,
          f"std {float(d_proto.std(0).mean()):.2e}")

    # ---- G4 honest lambda selection ---------------------------------------
    ids = np.unique(q_pid)
    gains, lams = [], []
    for k in range(args.splits):
        rng = np.random.default_rng(k)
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
        gains.append(f - b); lams.append(best_lam)

    out = {"label": args.label, "baseline": {"mAP": base_mAP, "R1": base_r1},
           "honest_gain_mean": float(np.mean(gains)), "honest_gain_std": float(np.std(gains)),
           "chosen_lambdas": lams}

    # ---- G3 shuffled-prototype control ------------------------------------
    rng = np.random.default_rng(99)
    sh = rng.permutation(len(C))   # works for both oracle and cluster mode
    C_sh = C[sh]
    d_sh = cdist(Fq, C_sh)[:, col] * scale
    sh_gains = []
    for k in range(args.splits):
        rng2 = np.random.default_rng(k)
        perm = rng2.permutation(ids)
        calib = set(perm[: len(perm) // 2].tolist())
        cm = np.array([x in calib for x in q_pid])
        best_lam, best = LAMBDAS[0], -1.0
        for lam in LAMBDAS:
            m, _ = mAP(d_img + lam * d_sh, np.where(cm)[0])
            if m > best:
                best_lam, best = lam, m
        held = np.where(~cm)[0]
        b, _ = mAP(d_img, held)
        f, _ = mAP(d_img + best_lam * d_sh, held)
        sh_gains.append(f - b)

    out["control_shuffled_gain_mean"] = float(np.mean(sh_gains))
    check("G3 shuffled prototypes do not help", np.mean(sh_gains) < max(0.5, np.mean(gains) * 0.5),
          f"shuffled {np.mean(sh_gains):+.2f} vs real {np.mean(gains):+.2f}")

    # ---- leaky number for continuity with earlier tables ------------------
    leaky = max(mAP(d_img + lam * d_proto)[0] for lam in LAMBDAS)
    out["leaky_best_mAP"] = leaky
    out["leaky_delta"] = leaky - base_mAP

    print(f"[honest]  gain {np.mean(gains):+.2f} ± {np.std(gains):.2f}  lambdas {lams}")
    print(f"[leaky]   best mAP {leaky:.2f} ({leaky - base_mAP:+.2f})")
    print(f"[control] shuffled gain {np.mean(sh_gains):+.2f}")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"c3b_{args.label}.json").write_text(json.dumps(out, indent=2))
    print()
    if FAILS:
        print(f"{len(FAILS)} gate failure(s): {FAILS}")
        raise SystemExit(1)
    print("prototype fusion study complete")


if __name__ == "__main__":
    main()
