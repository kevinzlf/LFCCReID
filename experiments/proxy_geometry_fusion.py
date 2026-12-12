#!/usr/bin/env python3
"""Proxy-geometry fusion experiment on PRCC.

The full IASG branch needs a frozen SMPL/HMR teacher, which requires a licensed
body model.  Until that is in place, this script tests the *mechanism* -- does a
latent shape channel, fused with appearance under a reliability gate, help on
the different-clothes protocol? -- using a stand-in geometry source that needs
no licence: anthropometric functionals measured directly on the segmentation
masks that ship with PRCC.

It is explicitly a proxy study:
  * the channel is 2D silhouette geometry, not 3D body shape;
  * its "covariance" is estimated from within-identity residuals on the train
    split rather than predicted per image;
  * reliability is a heuristic function of mask completeness.

What it can settle: whether selective fusion of an unreliable shape channel
improves CC retrieval at all, and whether the risk--coverage curve behaves.
What it cannot settle: any claim about monocular 3D shape.

Usage
-----
python experiments/proxy_geometry_fusion.py --root ~/datasets/reid/raws/PRCC \
    --emb results/appearance/cc_emb_epoch60.npz --setting cc --out results/proxy_cc.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.calibration import aurc, spearman_sigma_error  # noqa: E402
from iareid.data import Sample, index_prcc, prcc_protocol  # noqa: E402
from iareid.metrics import eval_distance_matrix  # noqa: E402

N_FUNC = 8


def to_mask_path(path: str) -> str:
    return path.replace("/rgb/test/", "/rgb/test-mask/").replace("/rgb/train/", "/rgb/train-mask/").rsplit(".", 1)[0] + ".png"


def mask_features(path: str):
    """Eight width/length ratios plus a completeness score from one mask."""
    with Image.open(path) as im:
        m = (np.asarray(im.convert("L").resize((32, 64), Image.NEAREST), dtype=np.float32) > 127)
    rows = np.where(m.any(1))[0]
    if len(rows) < 4:
        return np.zeros(N_FUNC), 0.0
    top, bot = rows[0], rows[-1]
    m = m[top:bot + 1]
    h = m.shape[0]

    width = m.sum(1).astype(np.float32)
    # sample the width profile at 12 equally spaced relative heights; interpolation
    # avoids empty bands when the subject is very short in the crop
    bands = np.interp(np.linspace(0, h - 1, 12), np.arange(h), width)
    bands = bands / (bands.max() + 1e-6)  # scale-invariant

    shoulder = bands[1:3].mean()
    chest = bands[3:5].mean()
    waist = bands[5:7].mean()
    hip = bands[7:9].mean()
    head = bands[0]
    leg = bands[9:].mean() / (hip + 1e-6)
    torso = (bands[5:8].mean() + 1e-6) / (shoulder + 1e-6)
    aspect = width.max() / (h + 1e-6)

    feats = np.array([shoulder, chest, waist, hip, head, leg, torso, aspect], dtype=np.float32)
    completeness = float((bot - top + 1) / h * min(1.0, width.max() / 32.0))
    return feats, completeness


def describe(samples):
    feats, comp = [], []
    for s in samples:
        try:
            f, c = mask_features(to_mask_path(s.path))
        except FileNotFoundError:
            f, c = np.zeros(N_FUNC, dtype=np.float32), 0.0
        feats.append(f)
        comp.append(c)
    return np.stack(feats), np.array(comp)


def zscore(train_feats, x):
    mu = train_feats.mean(0)
    sd = train_feats.std(0) + 1e-6
    return (x - mu) / sd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--emb", required=True, help="npz with feat_q/feat_g/q_pid/g_pid/q_cam/g_cam")
    ap.add_argument("--setting", default="cc", choices=["sc", "cc"])
    ap.add_argument("--out", default="results/proxy.json")
    args = ap.parse_args()

    d = np.load(args.emb)
    q, g = prcc_protocol(args.root, setting=args.setting, verbose=False)
    if len(q) != d["feat_q"].shape[0] or len(g) != d["feat_g"].shape[0]:
        raise SystemExit("embedding dump does not match the protocol order")

    train, _ = index_prcc(args.root, "train", verbose=False)
    Ftr, _ = describe(train)

    Fq, Cq = describe(q)
    Fg, Cg = describe(g)
    Fq, Fg = zscore(Ftr, Fq), zscore(Ftr, Fg)

    # within-identity residual variance on train -> diagonal covariance proxy
    pid = np.array([s.pid for s in train])
    resid = []
    for p in np.unique(pid):
        m = pid == p
        if m.sum() > 1:
            resid.append(Ftr[m] - Ftr[m].mean(0))
    # floor the per-dimension variance: a near-constant functional would otherwise
    # dominate the Mahalanobis distance with an enormous outlier
    var = np.maximum(np.concatenate(resid).var(0), 0.05)

    def geo_dist(A, B):
        diff = A[:, None, :] - B[None, :, :]
        return (diff ** 2 / (2.0 * var)).sum(-1)

    d_geo = geo_dist(Fq, Fg)
    # clip the upper tail once, before any evaluation: a handful of degenerate
    # masks otherwise dominate every ranking that touches geometry
    d_geo = np.clip(d_geo, 0.0, np.quantile(d_geo, 0.99))
    d_vis = 1.0 - d["feat_q"] @ d["feat_g"].T

    # reliability: masks that are complete carry more shape evidence
    r_q = np.clip(Cq, 0.0, 1.0)
    r_g = np.clip(Cg, 0.0, 1.0)

    results = {}
    cmc, mAP = eval_distance_matrix(d_vis, d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"])
    results["appearance"] = {"mAP": float(mAP), "R1": float(cmc[0])}
    cmc, mAP = eval_distance_matrix(d_geo, d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"])
    results["geometry_only"] = {"mAP": float(mAP), "R1": float(cmc[0])}

    # scale geometry to the appearance distance range before fusing
    # robust scaling: match the medians, then clip the upper tail so a handful of
    # degenerate masks cannot take over the fused ranking
    scale = float(np.median(d_vis) / (np.median(d_geo) + 1e-9))
    for lam in (0.05, 0.1, 0.2, 0.5):
        for tau in (0.0, 0.5, 0.8):
            gate = r_q[:, None] * r_g[None, :]
            geo = scale * d_geo * gate if tau == 0.0 else np.where(gate >= tau, scale * d_geo * gate, 0.0)
            fused = d_vis + lam * geo
            cmc, mAP = eval_distance_matrix(fused, d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"])
            results[f"fused_lam{lam}_tau{tau}"] = {"mAP": float(mAP), "R1": float(cmc[0]),
                                                   "coverage": float((gate >= max(tau, 1e-9)).mean())}

    # selective risk: does reliability predict geometric error?
    # pseudo-error = distance from the sample to the mean shape of its identity
    mean_by_pid = {}
    for p in np.unique(d["q_pid"]):
        mean_by_pid[p] = Fq[d["q_pid"] == p].mean(0)
    err = np.array([np.abs(Fq[i] - mean_by_pid[p]).mean() for i, p in enumerate(d["q_pid"])])
    results["selective"] = {
        "aurc_completeness": float(aurc(r_q, err)),
        "aurc_random": float(aurc(np.random.default_rng(0).permutation(r_q), err)),
        "spearman": float(spearman_sigma_error(r_q, err)),
    }

    results["meta"] = {"setting": args.setting, "n_query": len(q), "n_gallery": len(g),
                       "note": "proxy 2D silhouette geometry, not 3D body shape"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
