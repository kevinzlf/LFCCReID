#!/usr/bin/env python3
"""R1b: before concluding "shape carries no identity signal", rule out that the
representation destroyed it.

Three alternative descriptors on the same cached betas and the same protocol:
  raw_beta      : the 10 SMPL shape coefficients, whitened by within-identity var
  absolute_func : the 12 measurements in metres (no height normalisation), so
                  stature is available -- monocularly dubious but it is the
                  strongest possible version of the cue
  normed_func   : the paper's scale-normalised measurements (the previous run)

If raw betas or absolute measurements are much stronger, the problem is the
representation.  If all three are near chance, the problem is the teacher.

    python experiments/r1b_descriptor_diagnostics.py --setting cc
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.data import prcc_protocol  # noqa: E402
from iareid.measure import FUNCTIONAL_NAMES, measure  # noqa: E402
from iareid.metrics import eval_distance_matrix  # noqa: E402
from iareid.smpl_shape import SMPLShape  # noqa: E402


def whitened_cdist(A, B, var):
    sd = np.sqrt(var)
    Za, Zb = A / sd, B / sd
    d = (Za ** 2).sum(1)[:, None] + (Zb ** 2).sum(1)[None, :] - 2 * Za @ Zb.T
    return np.clip(d, 0, None)


def within_var(X, pid):
    resid = [X[pid == p] - X[pid == p].mean(0) for p in np.unique(pid) if (pid == p).sum() > 1]
    return np.maximum(np.concatenate(resid).var(0), 1e-6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(Path.home() / "datasets/reid/cache"))
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/PRCC"))
    ap.add_argument("--smpl", default=str(Path.home() / "assets/smpl/SMPL_NEUTRAL.pkl"))
    ap.add_argument("--setting", default="cc")
    ap.add_argument("--out", default="results/r1")
    args = ap.parse_args()

    smpl = SMPLShape(args.smpl)
    cache = Path(args.cache)

    def load(split):
        d = np.load(cache / f"prcc_{split}_beta.npz", allow_pickle=True)
        beta = d["beta"]
        v = smpl.vertices_batch(beta)                      # [V,3,N]
        height = (v[:, 1, :].max(0) - v[:, 1, :].min(0))   # [N]
        absf = np.stack([[measure(v[:, :, i], weights=smpl.weights)[k]
                          for k in FUNCTIONAL_NAMES] for i in range(beta.shape[0])])
        norm = absf / height[:, None]
        return beta, absf, norm, height, [str(p) for p in d["path"]], np.asarray(d["pid"])

    btr, atr, ntr, htr, _, ptr = load("train")
    bte, ate, nte, hte, paths, pte = load("test")
    idx = {p: i for i, p in enumerate(paths)}

    q, g = prcc_protocol(args.root, setting=args.setting, verbose=False)
    qi = np.array([idx[s.path] for s in q]); gi = np.array([idx[s.path] for s in g])
    q_pid = np.array([s.pid for s in q]); g_pid = np.array([s.pid for s in g])
    q_cam = np.array([s.cam for s in q]); g_cam = np.array([s.cam for s in g])

    def evaluate(Xtr, Xte):
        var = within_var(Xtr, ptr)
        d = whitened_cdist(Xte[qi], Xte[gi], var)
        cmc, mAP = eval_distance_matrix(d, q_pid, g_pid, q_cam, g_cam)
        return float(mAP), float(cmc[0]), d

    out = {}
    for name, (Xtr, Xte) in {
        "raw_beta": (btr, bte),
        "absolute_func": (atr, ate),
        "normed_func": (ntr, nte),
        "height_only": (htr[:, None], hte[:, None]),
    }.items():
        m, r, d = evaluate(Xtr, Xte)
        out[name] = {"mAP": m, "R1": r}
        print(f"{name:15s} mAP {m:.4f}  R1 {r:.4f}")

    # where does the shape signal live?  stratify the normed descriptor by gallery camera
    _, _, _, _, d = None, None, None, None, None
    var = within_var(ntr, ptr)
    d = whitened_cdist(nte[qi], nte[gi], var)
    out["by_gallery_camera"] = {}
    for cam in np.unique(g_cam):
        mask = g_cam == cam
        if mask.sum() < 50:
            continue
        cmc, mAP = eval_distance_matrix(d[:, mask], q_pid, g_pid[mask], q_cam, g_cam[mask])
        out["by_gallery_camera"][str(cam)] = {"mAP": float(mAP), "R1": float(cmc[0]),
                                              "n_gallery": int(mask.sum())}
        print(f"  gallery cam {cam}: mAP {mAP:.4f}  (n={mask.sum()})")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"r1b_{args.setting}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
