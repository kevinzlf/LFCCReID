#!/usr/bin/env python3
"""Session-balanced prototypes on DeepChange.

A cluster holds ~60 frames drawn from only ~4.4 recording sessions, so whichever
session contributed the most frames dominates the centroid. Weighting every frame by
1/(frames in its session) makes each session contribute equally, so the prototype
represents the range of appearances rather than the run-length of the video.

Measured on a stride-4 query subsample against the uniform weighting used everywhere
else, so the two rows are directly comparable.
"""
from __future__ import annotations
import argparse, collections, re, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "experiments"))
from postproc_compare import l2                       # noqa: E402
from compose_aqe_gpr import kmeans                    # noqa: E402
from iareid.fast_metrics import eval_fast             # noqa: E402

PAT = re.compile(r'^p(\d+)_c(\d+)_(\d{8})_(\d{6})_\d+_bbox')
LAMS = (0.0, 1.0, 3.0, 20.0, 1000.0)

def weighted_kmeans(X, k, w, iters=40, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        sums = np.zeros((k, X.shape[1]), dtype=np.float64)
        np.add.at(sums, a, X * w[:, None])
        mass = np.bincount(a, weights=w, minlength=k)
        empty = mass <= 0
        newC = sums / np.maximum(mass, 1e-12)[:, None]
        if empty.any(): newC[empty] = C[empty]
        newC = l2(newC)
        if np.allclose(newC, C, atol=1e-6): C = newC; break
        C = newC
    return C, a

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', default='results/emb_deepchange/test_zeroshot.npz')
    ap.add_argument('--root', default=str(Path.home() / 'datasets/reid/raws/DeepChange'))
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--out', default='results/journal/session_balanced.json')
    a = ap.parse_args()
    d = np.load(a.emb)
    Fq = l2(d['feat_q'].astype(np.float32))[::a.stride]
    qp, qc = d['q_pid'][::a.stride], d['q_cam'][::a.stride]
    Fg = l2(d['feat_g'].astype(np.float32)); gp, gc = d['g_pid'], d['g_cam']

    names = [l.split(',')[0] for l in (Path(a.root)/'test-set-gallery-bbox.txt').read_text().splitlines()]
    sess = np.array(['%s_%s' % (m.group(3), m.group(2)) if (m := PAT.match(n)) else n for n in names])
    cnt = collections.Counter(sess)
    w_sess = np.array([1.0/cnt[s] for s in sess])

    K = int(len(np.unique(gp)) * 2)
    import json
    res = {}
    for tag, w in (('uniform', np.ones(len(Fg))), ('session-balanced', w_sess)):
        C, assign = weighted_kmeans(Fg, K, w)
        pur = float(sum(np.bincount(gp[assign == j]).max()
                        for j in np.unique(assign) if (assign == j).any()) / len(gp))
        d_app = 1.0 - Fq @ Fg.T
        proto = np.sqrt(np.maximum(2.0 - 2.0 * (Fq @ l2(C).T), 0.0))
        scale = float(np.median(d_app) / (np.median(proto[:, assign]) + 1e-9))
        d_pro = proto[:, assign] * scale
        sweep = {}
        for lam in LAMS:
            _, m = eval_fast(d_app + lam*d_pro, qp, gp, qc, gc,
                             same_camera_filter=True, max_rank=10)
            sweep[str(lam)] = round(float(m)*100, 2)
        best = max(sweep.items(), key=lambda kv: kv[1])
        res[tag] = {'purity': round(pur,3), 'sweep': sweep,
                    'best_lambda': best[0], 'best': best[1],
                    'gain': round(best[1]-sweep['0.0'], 2)}
        print("%-18s purity %.3f | " % (tag, pur) +
              "  ".join("l%-5g%6.2f" % (float(k), v) for k, v in sweep.items()) +
              " | gain %+.2f @%s" % (res[tag]['gain'], best[0]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))

if __name__ == '__main__':
    main()
