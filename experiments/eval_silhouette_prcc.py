#!/usr/bin/env python3
"""Silhouette-only baseline on PRCC (no 3D, no appearance).

The paper claims the 3D branch contributes something beyond cheap shape cues.
The cheapest possible shape cue is the binary silhouette the archive already
ships as masks, so this is the baseline that the claim has to beat.  If a
downsampled silhouette matches the geometric posterior, the 3D interpretation
is unnecessary -- exactly the falsification Sec. 4.6 promises.

Descriptor: thresholded mask -> resize 64x128 (nearest) -> optional PCA -> L2
normalise -> cosine distance.  PCA is fit on the *train* split only.

Usage
-----
python experiments/eval_silhouette_prcc.py --root ~/datasets/reid/raws/PRCC \
    --out results/silhouette.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.data import Sample, index_prcc, prcc_protocol  # noqa: E402
from iareid.metrics import eval_distance_matrix  # noqa: E402

SIZE = (64, 32)  # (H, W) -> 2048-d descriptor


def load_mask(path: str) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("L").resize((SIZE[1], SIZE[0]), Image.NEAREST)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr > 0.5).astype(np.float32)
    # horizontal-flip average makes the descriptor view-asymmetric but shape-fair
    return arr.reshape(-1)


def to_mask_path(path: str) -> str:
    """rgb/test/A/001/x.jpg -> rgb/test-mask/A/001/x.png (masks ship as PNG)."""
    p = path.replace("/rgb/test/", "/rgb/test-mask/")
    return p.rsplit(".", 1)[0] + ".png"


def describe(samples) -> np.ndarray:
    feats = np.stack([load_mask(s.path) for s in samples])
    return feats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--pca", type=int, default=128)
    ap.add_argument("--out", default="results/silhouette.json")
    args = ap.parse_args()

    root = args.root
    # the mask split names are `test-mask` / `train-mask`, same camera layout
    train, rep = index_prcc(root, "train-mask", verbose=True)
    print(f"train masks: {rep}")

    Xtr = describe(train)
    mu = Xtr.mean(0, keepdims=True)
    try:
        from sklearn.decomposition import PCA  # randomized SVD, fast on 18k x 2048

        k = min(args.pca, Xtr.shape[1])
        pca = PCA(n_components=k, svd_solver="randomized", random_state=0)
        pca.fit(Xtr)
        components = pca.components_
        print(f"PCA: {k} components, explained variance "
              f"{pca.explained_variance_ratio_.sum():.3f}")
    except ImportError:
        # fall back to the raw silhouette: cosine on binary masks is an overlap
        # coefficient, weaker but still a legitimate silhouette-only baseline
        k, components = Xtr.shape[1], np.eye(Xtr.shape[1], dtype=np.float32)
        print("sklearn unavailable: using the raw silhouette descriptor")

    def project(samples):
        X = describe(samples) - mu
        Z = X @ components.T
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)

    results = {"pca_components": int(k)}
    for setting in ("sc", "cc"):
        q, g = prcc_protocol(root, setting=setting, verbose=False)
        # same samples, but pointing at the mask tree (rgb/test-mask/...)
        q = [Sample(to_mask_path(s.path), s.pid, s.cam, s.cloth) for s in q]
        g = [Sample(to_mask_path(s.path), s.pid, s.cam, s.cloth) for s in g]
        Zq, Zg = project(q), project(g)
        d = 1.0 - Zq @ Zg.T
        cmc, mAP = eval_distance_matrix(
            d, np.array([s.pid for s in q]), np.array([s.pid for s in g]),
            np.array([s.cam for s in q]), np.array([s.cam for s in g]))
        results[f"{setting}_mAP"] = float(mAP)
        results[f"{setting}_R1"] = float(cmc[0])
        print(f"{setting}: mAP {mAP:.4f}  R1 {cmc[0]:.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
