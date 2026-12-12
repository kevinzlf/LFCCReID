#!/usr/bin/env python3
"""Why does the gain differ between encoders that all have near-perfect clusters?

Purity saturates around 0.99 on PRCC for CSCI, DIFFER and C2R-ReID, yet the gain
ranges from +2.97 to +8.35.  Purity therefore cannot be the predictor at that end.

The mechanism \method{} is supposed to act through is a change of ranking: it adds a
term that favours gallery items belonging to the query's nearest cluster.  If the
image-level ranking already agrees with the cluster-level one, that term has nothing
to correct and the gain must be small.  So we measure the agreement directly:

    agree@1  fraction of queries where the nearest gallery image and the nearest
             prototype point to the same cluster
    margin   how much closer that cluster is than the runner-up, in units of the
             appearance distance scale

Both are computed from exactly the artefacts the refinement uses, so the comparison
is between encoders rather than between methods.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

from compose_aqe_gpr import kmeans                     # noqa: E402
from postproc_compare import l2, sqdist_to_sim         # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--clusters", type=float, default=2.0)
    ap.add_argument("--out", default="results/journal/agreement.json")
    args = ap.parse_args()

    d = np.load(args.emb)
    Fq, Fg = l2(d["feat_q"].astype(np.float32)), l2(d["feat_g"].astype(np.float32))
    K = int(len(np.unique(d["g_pid"])) * args.clusters)

    C, assign = kmeans(Fg, K, seed=0)
    cos = sqdist_to_sim(Fq, l2(C))
    d_pro = np.sqrt(np.maximum(2.0 - 2.0 * cos, 0.0))          # (nq, K)
    d_app = 1.0 - sqdist_to_sim(Fq, Fg)                         # (nq, N)

    img_top = d_app.argmin(1)                                   # nearest image
    proto_top = d_pro.argmin(1)                                 # nearest prototype
    agree = float((assign[img_top] == proto_top).mean())

    srt = np.sort(d_pro, axis=1)
    margin = float(np.median((srt[:, 1] - srt[:, 0]) / (np.median(d_app) + 1e-12)))

    pur = float(sum(np.bincount(d["g_pid"][assign == j]).max()
                    for j in np.unique(assign) if (assign == j).any()) / len(assign))

    r = {"label": args.label, "K": K, "purity": round(pur, 3),
         "agree_at_1": round(agree, 4), "margin": round(margin, 4),
         "n_query": int(len(Fq))}
    print(f"[{args.label}] purity {r['purity']:.3f}  agree@1 {r['agree_at_1']:.3f}  "
          f"margin {r['margin']:.4f}", flush=True)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev[args.label] = r
    out.write_text(json.dumps(prev, indent=2))
    print(f"[dump] {out}", flush=True)


if __name__ == "__main__":
    main()
