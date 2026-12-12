"""Offline retrieval + calibration evaluation from cached descriptors.

Everything here is CPU/numpy, so results are reproducible from a ``.npz`` dump
without a GPU.  That is deliberate: the calibration claims must be auditable.

Expected npz keys
-----------------
feat_q  [Nq, D]   feat_g  [Ng, D]
mu_q    [Nq, G]   mu_g    [Ng, G]
sig_q   [Nq, G, G] sig_g  [Ng, G, G]
r_q     [Nq]      r_g     [Ng]
q_pid, g_pid, q_cam, g_cam : int arrays

Usage
-----
python -m iareid.eval --dump results/prcc_cc.npz --out results/prcc_cc.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np

from .metrics import eval_distance_matrix


def _vis_distance(feat_q: np.ndarray, feat_g: np.ndarray) -> np.ndarray:
    fq = feat_q / (np.linalg.norm(feat_q, axis=1, keepdims=True) + 1e-12)
    fg = feat_g / (np.linalg.norm(feat_g, axis=1, keepdims=True) + 1e-12)
    return 1.0 - fq @ fg.T


def _geo_distance(mu_q, sig_q, mu_g, sig_g, lam=1e-3) -> np.ndarray:
    """Vectorised Mahalanobis distance, numpy version of iareid.fusion.mahalanobis."""
    G = mu_q.shape[1]
    S = sig_q[:, None] + sig_g[None, :] + lam * np.eye(G)
    diff = mu_q[:, None, :] - mu_g[None, :, :]
    S = 0.5 * (S + np.swapaxes(S, -1, -2))
    L = np.linalg.cholesky(S)
    y = np.linalg.solve(L, diff[..., None])
    return np.clip((y ** 2).sum(axis=(-2, -1)), 0.0, None)


def evaluate(dump: str, geo_scale: float = 1.0, lam_g: float = 0.5,
             taus=(0.0, 0.2, 0.4, 0.6, 0.8)) -> Dict[str, float]:
    from .fusion import fuse_distances, selective_mask  # torch is needed only here

    d = np.load(dump)
    d_vis = _vis_distance(d["feat_q"], d["feat_g"])
    d_geo = _geo_distance(d["mu_q"], d["sig_q"], d["mu_g"], d["sig_g"])

    out: Dict[str, float] = {}
    cmc, mAP = eval_distance_matrix(d_vis, d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"])
    out["vis_mAP"], out["vis_R1"] = mAP, float(cmc[0])

    cmc, mAP = eval_distance_matrix(d_geo, d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"])
    out["geo_mAP"], out["geo_R1"] = mAP, float(cmc[0])

    for tau in taus:
        fused = fuse_distances(
            _to_torch(d_vis), _to_torch(d_geo), _to_torch(d["r_q"]), _to_torch(d["r_g"]),
            lam_g=lam_g, tau=None if tau == 0.0 else tau, geo_scale=geo_scale,
        ).numpy()
        cmc, mAP = eval_distance_matrix(fused, d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"])
        out[f"fused_mAP_tau{tau:.1f}"] = mAP
        out[f"fused_R1_tau{tau:.1f}"] = float(cmc[0])
        out[f"geometry_coverage_tau{tau:.1f}"] = float(
            selective_mask(_to_torch(d["r_q"]), _to_torch(d["r_g"]), tau).float().mean()
        ) if tau > 0 else 1.0
    return out


def _to_torch(x):
    import torch

    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--geo-scale", type=float, default=1.0)
    ap.add_argument("--lam-g", type=float, default=0.5)
    args = ap.parse_args()

    res = evaluate(args.dump, geo_scale=args.geo_scale, lam_g=args.lam_g)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, sort_keys=True))
    for k, v in sorted(res.items()):
        print(f"{k:32s} {v:.4f}")


if __name__ == "__main__":
    main()
