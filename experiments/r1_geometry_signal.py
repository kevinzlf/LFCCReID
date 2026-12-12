#!/usr/bin/env python3
"""R1: does identity geometry carry usable signal on PRCC's different-clothes protocol?

Gate 0 (criterion, written before the run)
------------------------------------------
The pipeline is *functional* only if all four hold:
  E1  equivalence : lambda=0 reproduces the appearance mAP to 1e-9 (fused == baseline)
  E2  sensitivity : lambda>0 changes the distance matrix (max |diff| > 0)
  E3  oracle      : geometry replaced by identity labels must IMPROVE mAP
                    (otherwise the fusion code is broken and any negative result is fake)
  E4  null        : random geometry must not improve mAP
Only if E1-E4 pass is the measured geometry-only / fused number interpretable.

Controls implemented here
-------------------------
  oracle_geo : distance = 0 for same pid, 1 otherwise (upper bound through the
               exact same fusion path)
  random_geo : distances from shuffled betas (same marginal distribution)
  shape_geo  : distances from the real cached teacher betas

    python experiments/r1_geometry_signal.py --cache ~/datasets/reid/cache \
        --emb results/appearance/seed0 --setting cc
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.data import index_prcc, prcc_protocol  # noqa: E402
from iareid.measure import FUNCTIONAL_NAMES, measure  # noqa: E402
from iareid.metrics import eval_distance_matrix  # noqa: E402
from iareid.smpl_shape import SMPLShape  # noqa: E402
from iareid.wasserstein import w2_pairwise  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILS.append(name)


def load_geometry(cache: Path, smpl: SMPLShape) -> tuple:
    d = np.load(cache, allow_pickle=True)
    beta = d["beta"]
    paths = [str(p) for p in d["path"]]
    verts = smpl.vertices_batch(beta)                     # [V, 3, N]
    func = np.stack([measure(verts[:, :, i], weights=smpl.weights) for i in range(beta.shape[0])])
    G = np.array([[f[k] for k in FUNCTIONAL_NAMES] for f in func], dtype=np.float64)
    return G, paths, np.asarray(d["pid"])


def within_identity_cov(G: np.ndarray, pid: np.ndarray) -> np.ndarray:
    """Diagonal covariance from within-identity residuals (train split only)."""
    resid = []
    for p in np.unique(pid):
        m = pid == p
        if m.sum() > 1:
            resid.append(G[m] - G[m].mean(0))
    R = np.concatenate(resid)
    return np.maximum(R.var(0), 1e-4)


def w2_from_means(mu_q, mu_g, var):
    """Distance between Gaussians that share a diagonal covariance.

    W2^2(N1, N2) with Sigma_1 = Sigma_2 reduces exactly to ||mu1 - mu2||^2 in the
    whitened space -- which is why this is a cheap matrix product rather than a
    pairwise matrix square root.  The full W2 with *per-image* covariance enters
    only when the posterior head is trained (R2); using the general routine here
    would cost 3.5k x 3.4k eigendecompositions for no benefit.
    """
    sd = np.sqrt(var)
    Zq = mu_q / sd
    Zg = mu_g / sd
    d = (Zq ** 2).sum(1)[:, None] + (Zg ** 2).sum(1)[None, :] - 2.0 * Zq @ Zg.T
    return np.clip(d, 0.0, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(Path.home() / "datasets/reid/cache"))
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/PRCC"))
    ap.add_argument("--emb", required=True, help="dir with {sc,cc}_emb_epoch*.npz")
    ap.add_argument("--smpl", default=str(Path.home() / "assets/smpl/SMPL_NEUTRAL.pkl"))
    ap.add_argument("--setting", default="cc", choices=["cc", "sc"])
    ap.add_argument("--out", default="results/r1")
    ap.add_argument("--lambdas", default="0,0.05,0.1,0.2,0.5")
    args = ap.parse_args()

    smpl = SMPLShape(args.smpl)
    cache_root = Path(args.cache)

    G_tr, paths_tr, pid_tr = load_geometry(cache_root / "prcc_train_beta.npz", smpl)
    var = within_identity_cov(G_tr, pid_tr)
    print(f"train functionals {G_tr.shape}, within-id var {np.round(var, 4)}")

    G_te, paths_te, pid_te = load_geometry(cache_root / "prcc_test_beta.npz", smpl)
    idx_by_path = {p: i for i, p in enumerate(paths_te)}

    q, g = prcc_protocol(args.root, setting=args.setting, verbose=False)
    qi = np.array([idx_by_path[s.path] for s in q])
    gi = np.array([idx_by_path[s.path] for s in g])
    q_pid = np.array([s.pid for s in q]); g_pid = np.array([s.pid for s in g])
    q_cam = np.array([s.cam for s in q]); g_cam = np.array([s.cam for s in g])
    print(f"protocol {args.setting}: {len(q)} query / {len(g)} gallery")

    emb_files = sorted(Path(args.emb).glob(f"{args.setting}_emb_epoch*.npz"))
    if not emb_files:
        raise SystemExit(f"no embedding dump in {args.emb}")
    emb = np.load(emb_files[-1])
    d_vis = 1.0 - emb["feat_q"] @ emb["feat_g"].T
    print(f"appearance dump: {emb_files[-1].name}")

    def score(dist):
        cmc, mAP = eval_distance_matrix(dist, q_pid, g_pid, q_cam, g_cam)
        return float(mAP), float(cmc[0])

    results = {}
    base_mAP, base_r1 = score(d_vis)
    results["appearance"] = {"mAP": base_mAP, "R1": base_r1}

    # ---- geometry distances -------------------------------------------------
    d_shape = w2_from_means(G_te[qi], G_te[gi], var)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(G_te))
    d_rand = w2_from_means(G_te[qi], G_te[perm][: len(gi)], var)
    d_oracle = (q_pid[:, None] != g_pid[None, :]).astype(np.float64)

    for name, d in (("shape", d_shape), ("random", d_rand), ("oracle", d_oracle)):
        m, r = score(d)
        results[f"geo_only_{name}"] = {"mAP": m, "R1": r}

    # ---- gates --------------------------------------------------------------
    scale = float(np.median(d_vis) / (np.median(d_shape) + 1e-9))
    lambdas = [float(x) for x in args.lambdas.split(",")]

    fused0 = d_vis + 0.0 * (scale * d_shape)
    check("E1 equivalence (lambda=0 == appearance)", float(np.abs(fused0 - d_vis).max()) < 1e-9)
    fused_eps = d_vis + 0.05 * (scale * d_shape)
    check("E2 sensitivity (lambda>0 changes distances)", float(np.abs(fused_eps - d_vis).max()) > 0)

    for name, d in (("oracle", d_oracle), ("random", d_rand), ("shape", d_shape)):
        s = float(np.median(d_vis) / (np.median(d) + 1e-9))
        best = max(score(d_vis + lam * s * d)[0] for lam in (0.05, 0.1, 0.2, 0.5))
        results[f"fused_{name}_best_mAP"] = best
        if name == "oracle":
            check("E3 oracle improves mAP", best > base_mAP + 1e-6,
                  f"{best:.4f} vs base {base_mAP:.4f}")
        if name == "random":
            check("E4 random geometry does not improve", best <= base_mAP + 2e-3,
                  f"{best:.4f} vs base {base_mAP:.4f}")

    # per-lambda table for the real geometry
    for lam in lambdas:
        m, r = score(d_vis + lam * scale * d_shape)
        results[f"fused_shape_lambda{lam}"] = {"mAP": m, "R1": r}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"r1_{args.setting}.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=1))

    print()
    if FAILS:
        print(f"{len(FAILS)} gate failure(s): {FAILS} -- numbers above are NOT interpretable")
        raise SystemExit(1)
    print("all gates passed")


if __name__ == "__main__":
    main()
