#!/usr/bin/env python3
"""Counterexample suite for the shape-fusion claim.

Motivation (self-audit)
-----------------------
The original fusion code picked lambda by maximising mAP on the *full test
protocol* and then reported that same mAP.  That is hyper-parameter selection on
test data, so every reported gain is optimistically biased.  This script rebuilds
the evaluation so that the only numbers we keep are ones a reviewer would accept,
and it adds two counterexamples that can kill the claim outright:

CE1  honest lambda selection
     Split query identities in half.  Choose lambda on half A, report on half B.
     If the gain disappears, the original result was tuning, not evidence.

CE2  random descriptor with the *real* gallery grouping
     The previous control shuffled identity labels, which destroys the grouping
     itself.  The right control keeps the grouping and randomises the *cue*: if
     averaging an arbitrary 10-d vector helps as much as averaging body shape,
     then the effect is gallery enrichment, not geometry.

CE3  camera shortcut
     If beta predicts the camera better than it predicts the identity, the
     descriptor is partly encoding viewpoint, and any gain can come from
     camera-correlated statistics rather than body shape.

    python experiments/ce_shape_fusion.py --setting cc
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.data import prcc_protocol  # noqa: E402
from iareid.metrics import eval_distance_matrix, paired_bootstrap  # noqa: E402
from iareid.protocol import load_embedding, same_camera_filter  # noqa: E402

LAMBDAS = (0.02, 0.05, 0.1, 0.2, 0.5)


def cdist(A, B):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.clip(d, 0, None)


def ap_vector(dist, q_pid, g_pid, q_cam, g_cam, filt):
    order = np.argsort(dist, axis=1)
    aps = np.zeros(len(q_pid))
    for i in range(len(q_pid)):
        idx = order[i]
        pid, cam = g_pid[idx], g_cam[idx]
        if filt:
            keep = ~((cam == q_cam[i]) & (pid == q_pid[i]))
            pid = pid[keep]
        hit = pid == q_pid[i]
        if hit.any():
            aps[i] = (np.cumsum(hit)[hit] / (np.where(hit)[0] + 1.0)).mean()
    return aps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(Path.home() / "datasets/reid/cache"))
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/PRCC"))
    ap.add_argument("--emb", default="results/appearance")
    ap.add_argument("--setting", default="cc")
    ap.add_argument("--out", default="results/ce")
    ap.add_argument("--splits", type=int, default=10)
    args = ap.parse_args()

    dataset = "prcc"
    filt = same_camera_filter(dataset)

    d_tr = np.load(Path(args.cache) / f"{dataset}_train_beta.npz", allow_pickle=True)
    d_te = np.load(Path(args.cache) / f"{dataset}_test_beta.npz", allow_pickle=True)
    beta_tr, pid_tr, cam_tr = d_tr["beta"], d_tr["pid"], d_tr["cam"]
    beta_te, paths = d_te["beta"], [str(p) for p in d_te["path"]]
    idx = {p: i for i, p in enumerate(paths)}

    q, g = prcc_protocol(args.root, setting=args.setting, verbose=False)
    qi = np.array([idx[s.path] for s in q]); gi = np.array([idx[s.path] for s in g])
    q_pid = np.array([s.pid for s in q]); g_pid = np.array([s.pid for s in g])
    q_cam = np.array([s.cam for s in q]); g_cam = np.array([s.cam for s in g])

    emb, _ = load_embedding(Path(args.emb), args.setting)
    d_vis = 1.0 - emb["feat_q"] @ emb["feat_g"].T

    mu, sd = beta_tr.mean(0), beta_tr.std(0) + 1e-8
    Z = (beta_te - mu) / sd

    # real identity prototypes (gallery side)
    pids = np.unique(g_pid)
    proto = np.stack([Z[gi[g_pid == p]].mean(0) for p in pids])
    col = np.array([{p: i for i, p in enumerate(pids)}[p] for p in g_pid])
    d_shape = cdist(Z[qi], proto)[:, col]

    def mAP_on(d, rows):
        return eval_distance_matrix(d[rows], q_pid[rows], g_pid, q_cam[rows], g_cam,
                                    same_camera_filter=filt)[1]

    base_full = mAP_on(d_vis, np.arange(len(q_pid)))

    out = {"dataset": dataset, "setting": args.setting,
           "appearance_full": float(base_full)}

    # ---------- CE1: honest lambda selection on held-out identities ----------
    rng = np.random.default_rng(0)
    ids = np.unique(q_pid)
    deltas, chosen = [], []
    for _ in range(args.splits):
        perm = rng.permutation(ids)
        calib_ids = set(perm[: len(perm) // 2].tolist())
        calib = np.array([p in calib_ids for p in q_pid])
        held = ~calib
        best_lam, best_m = LAMBDAS[0], -1.0
        for lam in LAMBDAS:
            m = mAP_on(d_vis + lam * d_shape, np.where(calib)[0])
            if m > best_m:
                best_lam, best_m = lam, m
        base_h = mAP_on(d_vis, np.where(held)[0])
        fused_h = mAP_on(d_vis + best_lam * d_shape, np.where(held)[0])
        deltas.append(float(fused_h - base_h))
        chosen.append(float(best_lam))

    out["CE1_honest_gain_mean"] = float(np.mean(deltas))
    out["CE1_honest_gain_std"] = float(np.std(deltas))
    out["CE1_chosen_lambdas"] = chosen

    # what the old (leaky) procedure reported, for comparison
    best_leak = max(mAP_on(d_vis + lam * d_shape, np.arange(len(q_pid))) for lam in LAMBDAS)
    out["CE1_leaky_best"] = float(best_leak)
    out["CE1_leak_inflation"] = float(best_leak - base_full - np.mean(deltas))

    # ---------- CE2: random cue, real grouping ----------
    rng2 = np.random.default_rng(1)
    rand_desc = rng2.normal(size=Z.shape)
    rproto = np.stack([rand_desc[gi[g_pid == p]].mean(0) for p in pids])
    d_rand = cdist(rand_desc[qi], rproto)[:, col]
    rand_gains = []
    for _ in range(args.splits):
        perm = rng2.permutation(ids)
        calib_ids = set(perm[: len(perm) // 2].tolist())
        calib = np.array([p in calib_ids for p in q_pid])
        held = np.where(~calib)[0]
        best_lam, best_m = LAMBDAS[0], -1.0
        for lam in LAMBDAS:
            m = mAP_on(d_vis + lam * d_rand, np.where(calib)[0])
            if m > best_m:
                best_lam, best_m = lam, m
        rand_gains.append(float(mAP_on(d_vis + best_lam * d_rand, held) - mAP_on(d_vis, held)))
    out["CE2_random_cue_gain_mean"] = float(np.mean(rand_gains))
    out["CE2_random_cue_gain_std"] = float(np.std(rand_gains))

    # ---------- CE3: camera shortcut ----------
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    def probe(X, y):
        clf = LogisticRegression(max_iter=500)  # multinomial is the default for lbfgs
        return float(cross_val_score(clf, X, y, cv=5).mean())

    # subsample for speed, keeping both tasks on the same rows
    keep = rng2.choice(len(beta_tr), size=min(4000, len(beta_tr)), replace=False)
    cam_acc = probe(beta_tr[keep], cam_tr[keep])
    pid_acc = probe(beta_tr[keep], pid_tr[keep])
    cam_chance = float(np.bincount(cam_tr[keep]).max() / len(keep))
    pid_chance = float(np.bincount(pid_tr[keep]).max() / len(keep))
    out["CE3_beta_to_camera_acc"] = cam_acc
    out["CE3_beta_to_camera_chance"] = cam_chance
    out["CE3_beta_to_identity_acc"] = pid_acc
    out["CE3_beta_to_identity_chance"] = pid_chance

    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in out.items() if not isinstance(v, list)}, indent=1))
    print("chosen lambdas:", chosen)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"ce_{args.setting}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
