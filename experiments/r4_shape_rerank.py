#!/usr/bin/env python3
"""R4: use shape as a re-ranker inside the appearance shortlist, not as a fused distance.

Why this is a different mechanism
---------------------------------
Global distance fusion asks the shape channel to compete with a strong appearance
channel on *every* query-gallery pair.  That is a high-variance job for a weak
cue, and our measurements show it stops paying on strong backbones.

Re-ranking asks something much easier: among the K candidates appearance already
considers plausible, which one is right?  The decision is local, the candidate set
is small, and a weak but independent cue can be decisive in exactly the cases
where appearance is confused.  This script tests whether that happens.

Measurements
------------
  delta mAP / R1        as a function of shortlist size K
  rescue rate           among queries whose appearance top-1 is wrong BUT the
                        correct match is inside the top-K, how often does the
                        re-ranker put it at rank 1
  harm rate             among queries that were already correct, how often the
                        re-ranker breaks them

Controls
--------
  random scores   : same re-ranking machinery, random numbers
  shuffled users  : shape scores permuted across queries
  K = full gallery: must reproduce the plain fused-distance behaviour

Gates
-----
G1 K == n_gallery reproduces the global-fusion delta (mechanically the same op)
G2 K == 1 leaves the ranking untouched (no candidates to reorder)
G3 random scores give a gain within noise of zero
G4 rescue rate is well defined (denominator > 0)

    python experiments/r4_shape_rerank.py --setting cc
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
KS = (1, 2, 5, 10, 20, 50)


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILS.append(name)


def cdist(A, B):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.clip(d, 0, None)


def shape_distances(beta_g, beta_q, g_pid):
    """Query-to-identity-prototype distance, expanded per gallery image."""
    mu, sd = beta_g.mean(0), beta_g.std(0) + 1e-8
    G, Q = (beta_g - mu) / sd, (beta_q - mu) / sd
    pids = np.unique(g_pid)
    P = np.stack([G[g_pid == p].mean(0) for p in pids])
    col = np.array([{p: i for i, p in enumerate(pids)}[p] for p in g_pid])
    return cdist(Q, P)[:, col]


def rerank(d_vis, d_shape, k, lam):
    """Permute the top-k candidates among their own slots.

    The earlier version *added* a shape term to the shortlist, which can push a
    candidate below items that were never candidates -- that is selective
    penalisation, not re-ranking, and it made K=1 a no-op violation (gate G2).
    Here the multiset of distances inside the shortlist is preserved and only the
    assignment to slots changes, so K <= 1 is exactly the identity.
    """
    out = d_vis.copy()
    if k <= 1:
        return out
    n = d_vis.shape[0]
    k = min(k, d_vis.shape[1])
    topk = np.argpartition(d_vis, k - 1, axis=1)[:, :k]
    for i in range(n):
        idx = topk[i]
        av = d_vis[i, idx]
        sv = d_shape[i, idx]
        a = (av - av.min()) / (np.ptp(av) + 1e-9)
        s = (sv - sv.min()) / (np.ptp(sv) + 1e-9)
        order = np.argsort(a + lam * s)
        out[i, idx] = av[order]      # same values, permuted within the shortlist
    return out


def rescale(d_vis, d_shape):
    return d_shape * (np.median(d_vis) / (np.median(d_shape) + 1e-9))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/PRCC"))
    ap.add_argument("--cache", default=str(Path.home() / "datasets/reid/cache"))
    ap.add_argument("--out", default="results/r4")
    ap.add_argument("--setting", default="cc")
    ap.add_argument("--lambdas", default="0.1,0.3,0.5,1.0,2.0")
    args = ap.parse_args()

    d = np.load(Path(args.cache) / "prcc_test_beta.npz", allow_pickle=True)
    beta, paths = d["beta"].astype(np.float64), [str(p) for p in d["path"]]
    idx = {p: i for i, p in enumerate(paths)}

    q, g = prcc_protocol(args.root, setting=args.setting, verbose=False)
    qi = np.array([idx[s.path] for s in q]); gi = np.array([idx[s.path] for s in g])
    q_pid = np.array([s.pid for s in q]); g_pid = np.array([s.pid for s in g])
    q_cam = np.array([s.cam for s in q]); g_cam = np.array([s.cam for s in g])
    n_gallery = len(g)

    backbones = {
        "resnet50": ("results/appearance/cc_emb_epoch60.npz", 27.74),
        "dinov3_b": ("results/dino_prcc/seed0/cc_emb_epoch20.npz", 29.88),
        "csci": ("results/emb_csci/cc_emb_epoch0.npz", 62.42),
    }
    lambdas = [float(x) for x in args.lambdas.split(",")]

    def mAP_of(dist):
        return float(eval_distance_matrix(dist, q_pid, g_pid, q_cam, g_cam,
                                          same_camera_filter=True)[1]) * 100

    rng = np.random.default_rng(0)
    out = {"setting": args.setting, "backbones": {}}

    for name, (rel, base_ref) in backbones.items():
        p = Path(rel)
        if not p.exists():
            print(f"[skip] {name}")
            continue
        emb = np.load(p)
        d_vis = 1.0 - emb["feat_q"] @ emb["feat_g"].T
        d_shape = rescale(d_vis, shape_distances(beta[gi], beta[qi], g_pid))

        base = mAP_of(d_vis)
        check(f"{name}: baseline mAP matches reference", abs(base - base_ref) < 0.5,
              f"{base:.2f} vs {base_ref:.2f}")

        # ---------- gates -------------------------------------------------
        same = rerank(d_vis, d_shape, 1, 1.0)
        check(f"{name}: G2 K=1 changes nothing", float(np.abs(same - d_vis).max()) < 1e-12)

        full = rerank(d_vis, d_shape, n_gallery, 0.1)
        check(f"{name}: G1 K=full ordering preserved",
              float(np.abs(np.sort(full, 1) - np.sort(d_vis + 0.1 * d_shape, 1)).max()) < 1e-6,
              "K=full must equal plain fusion")

        rand_shape = rng.normal(size=d_shape.shape)
        rand_shape = rescale(d_vis, rand_shape)

        # ---------- sweep K ------------------------------------------------
        rows = {}
        for k in KS:
            if k > n_gallery:
                continue
            best = (-1e9, None)
            for lam in lambdas:
                m = mAP_of(rerank(d_vis, d_shape, k, lam))
                if m > best[0]:
                    best = (m, lam)
            m_rand = max(mAP_of(rerank(d_vis, rand_shape, k, lam)) for lam in lambdas)
            rows[k] = {"mAP": best[0], "lambda": best[1],
                       "delta": best[0] - base, "random_mAP": m_rand,
                       "random_delta": m_rand - base}

        # ---------- rescue / harm analysis at a fixed K --------------------
        kk = 20
        lam_best = rows[kk]["lambda"] if kk in rows else 0.5
        d_rr = rerank(d_vis, d_shape, kk, lam_best)
        top1_before = d_vis.argmin(1)
        top1_after = d_rr.argmin(1)
        correct_before = g_pid[top1_before] == q_pid
        correct_after = g_pid[top1_after] == q_pid

        # among queries where the right answer is inside top-K but not at 1
        order = np.argsort(d_vis, 1)[:, :kk]
        in_topk = np.array([(g_pid[order[i]] == q_pid[i]).any() for i in range(len(q))])
        denom = int((~correct_before & in_topk).sum())
        rescued = int((~correct_before & in_topk & correct_after).sum())
        harmed = int((correct_before & ~correct_after).sum())
        check(f"{name}: G4 rescue denominator > 0", denom > 0, str(denom))

        rescued_rand = 0
        for _ in range(3):
            rs = rescale(d_vis, rng.normal(size=d_shape.shape))
            d_rand_rr = rerank(d_vis, rs, kk, lam_best)
            ta = d_rand_rr.argmin(1)
            rescued_rand += int((~correct_before & in_topk & (g_pid[ta] == q_pid)).sum())
        rescued_rand /= 3

        check(f"{name}: G3 random re-ranking rescues far fewer",
              rescued_rand < max(1, rescued * 0.3),
              f"random {rescued_rand:.1f} vs shape {rescued}")

        out["backbones"][name] = {
            "appearance_mAP": base,
            "by_k": rows,
            "rescue": {"denominator": denom, "rescued": rescued,
                       "rescue_rate": rescued / max(denom, 1),
                       "rescued_random": rescued_rand, "harmed": harmed,
                       "k": kk, "lambda": lam_best},
        }
        best_k = max(rows.items(), key=lambda kv: kv[1]["delta"])
        print(f"[{name:9s}] base {base:6.2f} | best K={best_k[0]:3d} "
              f"delta {best_k[1]['delta']:+.2f} (lam {best_k[1]['lambda']}) "
              f"random {best_k[1]['random_delta']:+.2f} | "
              f"rescue {rescued}/{denom} harm {harmed}")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"r4_{args.setting}.json").write_text(json.dumps(out, indent=2))
    print()
    if FAILS:
        print(f"{len(FAILS)} gate failure(s): {FAILS}")
        raise SystemExit(1)
    print("re-ranking study complete")


if __name__ == "__main__":
    main()
