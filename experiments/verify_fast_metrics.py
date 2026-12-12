#!/usr/bin/env python3
"""Assert `fast_metrics.eval_fast` equals the external reference implementation.

Same discipline as verify_against_reference.py: a faster evaluator is only
trustworthy once it reproduces the slow one exactly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path.home() / "assets/CSCI"))
np.in1d = lambda a, b, **k: np.isin(a, b, **k)

from iareid.fast_metrics import eval_fast        # noqa: E402
from iareid.metrics import eval_distance_matrix  # noqa: E402
from tools.eval_metrics import evaluate as official  # noqa: E402

CASES = [("PRCC/DIFFER", "results/emb_differ/prcc_cc_emb.npz"),
         ("LTCC/ResNet", "results/emb_ltcc_fixed/resnet50_cc.npz")]


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def main() -> int:
    bad = 0
    for name, path in CASES:
        if not Path(path).exists():
            print(f"[skip] {name}")
            continue
        d = np.load(path)
        Fq = l2(d["feat_q"].astype(np.float32))
        Fg = l2(d["feat_g"].astype(np.float32))
        qp, gp, qc, gc = d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"]
        dist = 1.0 - Fq @ Fg.T

        c1, m1 = eval_distance_matrix(dist, qp, gp, qc, gc,
                                      same_camera_filter=True, max_rank=50)
        c2, m2 = eval_fast(dist, qp, gp, qc, gc,
                           same_camera_filter=True, max_rank=50)
        ref = official(dist.astype(np.float64), qp, gp, qc, gc)
        d_map = abs(m2 * 100 - ref[1] * 100)
        d_r1 = abs(c2[0] * 100 - ref[0][0] * 100)
        d_map_slow = abs(m1 * 100 - ref[1] * 100)
        ok = d_map < 1e-6 and d_r1 < 1e-6
        print(f"{name:14s} fast {m2*100:8.4f}/{c2[0]*100:7.4f} | "
              f"slow {m1*100:8.4f}/{c1[0]*100:7.4f} | "
              f"ref {ref[1]*100:8.4f}/{ref[0][0]*100:7.4f} | "
              f"{'OK' if ok else 'MISMATCH'}")
        bad += 0 if ok else 1
    print(f"\n{'all match' if not bad else str(bad)+' mismatch(es)'}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
