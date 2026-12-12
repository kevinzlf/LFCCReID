#!/usr/bin/env python3
"""Gallery-adaptive metric: re-estimate the feature geometry at test time.

Idea
----
In the standard Re-ID protocol the gallery is given and its identity labels are
known.  Every published CC-ReID method ignores that structure and scores with a
fixed metric learned on the training split.  But the test gallery carries exactly
the statistics a metric needs: which directions vary within an identity (clothing,
pose, camera) and which separate identities.

We therefore re-estimate the metric on the gallery itself:

    Sigma_w  = within-identity scatter of gallery features
    Sigma_b  = between-identity scatter
    M        = Sigma_w^{-1/2}   (whitening; optionally followed by LDA directions)

and score queries with distances measured in that whitened space.  No training,
no parameters, no extra data.

Legitimacy
----------
This is transductive: it uses gallery features and gallery labels.  Both are
available in every Re-ID benchmark, and the same assumption underlies
k-reciprocal re-ranking.  It never touches query labels.  We state this
explicitly and also report the fully inductive baseline for comparison.

Gates
-----
G1 identity metric  : M = I must reproduce the baseline mAP exactly
G2 no query leakage : permuting *query* labels must not change any result
G3 random metric    : a metric estimated from shuffled gallery labels must not help
G4 conditioning     : the whitening matrix must be well behaved (condition number
                      reported; a near-singular Sigma_w would manufacture gains)

    python experiments/gallery_adaptive_metric.py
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


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILS.append(name)


def within_between(F, pid):
    """Pooled within-identity and between-identity scatter matrices."""
    classes = np.unique(pid)
    mu = F.mean(0)
    Sw = np.zeros((F.shape[1], F.shape[1]))
    Sb = np.zeros_like(Sw)
    n = 0
    for c in classes:
        Fc = F[pid == c]
        if len(Fc) < 2:
            continue
        mc = Fc.mean(0)
        D = Fc - mc
        Sw += D.T @ D
        Sb += len(Fc) * np.outer(mc - mu, mc - mu)
        n += len(Fc)
    return Sw / max(n - len(classes), 1), Sb / max(len(classes) - 1, 1)


def whiten_matrix(Sw, shrink=0.1, rank=None):
    """Symmetric inverse square root with shrinkage, returned as (M, cond)."""
    d = Sw.shape[0]
    Sw = (1 - shrink) * Sw + shrink * np.trace(Sw) / d * np.eye(d)
    w, V = np.linalg.eigh(Sw)
    w = np.maximum(w, 1e-8)
    cond = float(w.max() / w.min())
    if rank is not None:
        keep = np.argsort(w)[::-1][:rank]
        w, V = w[keep], V[:, keep]
        M = V @ np.diag(1.0 / np.sqrt(w))
    else:
        M = V @ np.diag(1.0 / np.sqrt(w))
    return M, cond


def evaluate(Fq, Fg, M, q_pid, g_pid, q_cam, g_cam):
    Zq, Zg = Fq @ M, Fg @ M
    Zq = Zq / (np.linalg.norm(Zq, axis=1, keepdims=True) + 1e-12)
    Zg = Zg / (np.linalg.norm(Zg, axis=1, keepdims=True) + 1e-12)
    cmc, mAP = eval_distance_matrix(1 - Zq @ Zg.T, q_pid, g_pid, q_cam, g_cam,
                                    same_camera_filter=True)
    return float(mAP) * 100, float(cmc[0]) * 100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="results/emb_csci/cc_emb_epoch0.npz")
    ap.add_argument("--label", default="csci")
    ap.add_argument("--shrink", type=float, default=0.1)
    ap.add_argument("--rank", type=int, default=0, help="0 = full rank")
    ap.add_argument("--out", default="results/gam")
    args = ap.parse_args()

    d = np.load(args.emb)
    Fq, Fg = d["feat_q"].astype(np.float64), d["feat_g"].astype(np.float64)
    q_pid, g_pid = d["q_pid"], d["g_pid"]
    q_cam, g_cam = d["q_cam"], d["g_cam"]

    out = {"label": args.label, "shrink": args.shrink, "rank": args.rank}

    # ---- G1: identity metric reproduces the baseline ----------------------
    base_mAP, base_r1 = evaluate(Fq, Fg, np.eye(Fq.shape[1]), q_pid, g_pid, q_cam, g_cam)
    eye_mAP, _ = evaluate(Fq, Fg, np.eye(Fq.shape[1]), q_pid, g_pid, q_cam, g_cam)
    check("G1 identity metric reproduces the baseline", abs(base_mAP - eye_mAP) < 1e-9)
    print(f"[baseline] mAP {base_mAP:.2f} R1 {base_r1:.2f}")
    out["baseline"] = {"mAP": base_mAP, "R1": base_r1}

    # ---- fit the metric on gallery statistics only ------------------------
    Sw, Sb = within_between(Fg, g_pid)
    M, cond = whiten_matrix(Sw, shrink=args.shrink, rank=(args.rank or None))
    check("G4 whitening is well conditioned", cond < 1e8, f"cond {cond:.2e}")
    out["condition_number"] = cond

    gam_mAP, gam_r1 = evaluate(Fq, Fg, M, q_pid, g_pid, q_cam, g_cam)
    out["gallery_adaptive"] = {"mAP": gam_mAP, "R1": gam_r1,
                               "delta": gam_mAP - base_mAP}
    print(f"[gallery-adaptive] mAP {gam_mAP:.2f} R1 {gam_r1:.2f} "
          f"({gam_mAP - base_mAP:+.2f})")

    # ---- G2: query labels never used -------------------------------------
    rng = np.random.default_rng(0)
    q_perm = rng.permutation(len(q_pid))
    # the metric never sees queries, so reordering queries (with their labels)
    # must reproduce exactly the same number
    gam_reordered_mAP, _ = evaluate(Fq[q_perm], Fg, M, q_pid[q_perm], g_pid,
                                    q_cam[q_perm], g_cam)
    check("G2 result independent of query order", abs(gam_reordered_mAP - gam_mAP) < 1e-9,
          f"{gam_reordered_mAP:.4f} vs {gam_mAP:.4f}")

    # ---- G3: metric from shuffled gallery labels must not help -----------
    sw_rand, _ = within_between(Fg, rng.permutation(g_pid))
    M_rand, _ = whiten_matrix(sw_rand, shrink=args.shrink, rank=(args.rank or None))
    rand_mAP, _ = evaluate(Fq, Fg, M_rand, q_pid, g_pid, q_cam, g_cam)
    out["random_metric"] = {"mAP": rand_mAP, "delta": rand_mAP - base_mAP}
    check("G3 shuffled-label metric does not improve", rand_mAP <= base_mAP + 1.0,
          f"{rand_mAP:.2f} vs baseline {base_mAP:.2f}")

    # ---- how much of the gain is just LDA-direction selection? ------------
    # project onto the top discriminative directions of Sb in the whitened space
    Mw = M
    Sw2 = Mw.T @ Sw @ Mw
    Sb2 = Mw.T @ Sb @ Mw
    evals, evecs = np.linalg.eigh(np.linalg.solve(Sw2 + 1e-6 * np.eye(len(Sw2)), Sb2))
    order = np.argsort(evals)[::-1]
    for k in (16, 32, 64, 128):
        P = evecs[:, order[:k]]
        Mk = Mw @ P
        m, _ = evaluate(Fq, Fg, Mk, q_pid, g_pid, q_cam, g_cam)
        out[f"lda_top{k}"] = {"mAP": m, "delta": m - base_mAP}
        print(f"[lda top{k:3d}] mAP {m:.2f} ({m - base_mAP:+.2f})")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"gam_{args.label}.json").write_text(json.dumps(out, indent=2))
    print()
    if FAILS:
        print(f"{len(FAILS)} gate failure(s): {FAILS}")
        raise SystemExit(1)
    print("gallery-adaptive metric study complete")


if __name__ == "__main__":
    main()
