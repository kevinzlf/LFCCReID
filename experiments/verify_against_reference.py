#!/usr/bin/env python3
"""Assert our metric code equals an independent, external reference.

The metric was never the problem: every bug so far was in the *protocol* (which
images form the gallery, which pairs count as junk).  This script pins that down
by comparing `iareid.metrics.eval_distance_matrix` against the evaluator shipped
with the CSCI release (`tools/eval_metrics.py`) on cached features.

It exits non-zero on any disagreement above 1e-6, so it can gate a commit.

    python experiments/verify_against_reference.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path.home() / "assets/CSCI"))
np.in1d = lambda a, b, **k: np.isin(a, b, **k)   # numpy 2 removed in1d

from iareid.metrics import eval_distance_matrix  # noqa: E402
from tools.eval_metrics import evaluate as official  # noqa: E402


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


CASES = [
    ("PRCC / DIFFER", "results/emb_differ/prcc_cc_emb.npz"),
    ("LTCC / ResNet-50", "results/emb_ltcc_fixed/resnet50_cc.npz"),
]


def main() -> int:
    bad = 0
    for name, path in CASES:
        p = Path(path)
        if not p.exists():
            print(f"[skip] {name}: {path} missing")
            continue
        d = np.load(p)
        Fq = l2(d["feat_q"].astype(np.float64))
        Fg = l2(d["feat_g"].astype(np.float64))
        qp, gp, qc, gc = d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"]
        dist = 1.0 - Fq @ Fg.T

        cmc, m = eval_distance_matrix(dist, qp, gp, qc, gc,
                                      same_camera_filter=True, max_rank=50)
        r = official(dist, qp, gp, qc, gc)
        d_map = abs(m * 100 - r[1] * 100)
        d_r1 = abs(cmc[0] * 100 - r[0][0] * 100)
        ok = d_map < 1e-6 and d_r1 < 1e-6
        print(f"{name:20s} ours mAP {m*100:.4f} R1 {cmc[0]*100:.4f} | "
              f"official mAP {r[1]*100:.4f} R1 {r[0][0]*100:.4f} | "
              f"{'OK' if ok else 'MISMATCH'}")
        bad += 0 if ok else 1
    if bad:
        print(f"\n{bad} case(s) disagree with the reference implementation")
        return 1
    print("\nall cases match the reference implementation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
