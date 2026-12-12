#!/usr/bin/env python3
"""Try to improve DeepChange: cluster count and shrunk prototypes.

Diagnosis: DeepChange clusters hold 60 images but purity is only 0.62, so a
prototype averages over more than one person.  Two remedies:

  (a) more clusters  -> smaller, purer clusters, less averaging;
  (b) shrunk prototype, mu(g) = a*mu_c + (1-a)*f_g, which blends the cluster
      centroid back towards the individual image in *feature* space rather than
      blending two distances.  Expansion keeps it cheap:

        ||f_q - mu(g)||^2 = 2 - 2*(a*Fq.M_c(g) + (1-a)*Fq.Fg) + ||mu(g)||^2
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iareid.fast_metrics import eval_fast  # noqa: E402


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def kmeans(X, k, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    k = min(k, len(X))
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        nC = np.stack([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
        nC = l2(nC)
        if np.allclose(nC, C, atol=1e-6):
            C = nC
            break
        C = nC
    return C, a


def main() -> None:
    import os
    SPLIT = os.environ.get("DC_SPLIT", "val")
    d = np.load(f"results/emb_deepchange/{SPLIT}_zeroshot.npz")
    Fq = l2(d["feat_q"].astype(np.float32))
    Fg = l2(d["feat_g"].astype(np.float32))
    qp, gp, qc, gc = d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"]
    n_id = len(np.unique(gp))
    B = Fq @ Fg.T                       # cosine similarity query-gallery
    dimg = (1.0 - B).astype(np.float32)

    out = {}
    for rho in (2, 4):
        t0 = time.time()
        C, a = kmeans(Fg, int(rho * n_id), seed=0)
        C = l2(C).astype(np.float32)
        A = Fq @ C.T                    # (Q, K)
        pur = float(sum(np.bincount(gp[a == j]).max() for j in np.unique(a)
                        if (a == j).any()) / len(gp))
        sizes = np.bincount(a)
        memb = float(sizes[sizes > 0].mean())
        print(f"[rho={rho}] K={len(C)} purity {pur:.3f} members {memb:.1f} "
              f"({time.time()-t0:.0f}s)", flush=True)

        Ac = A[:, a]                    # (Q, G) similarity to the item's centroid
        for alpha in (1.0, 0.8):
            # mu(g) = alpha*mean_c + (1-alpha)*f_g, then normalised
            MU = alpha * C[a] + (1 - alpha) * Fg
            MU = l2(MU)
            sq = (MU ** 2).sum(1)                     # ||mu(g)||^2
            blend = alpha * Ac + (1 - alpha) * B      # f_q . mu(g)
            d2 = (2.0 - 2.0 * blend + sq[None, :]).astype(np.float32)
            d2 *= float(np.median(dimg) / (np.median(d2) + 1e-9))
            best = None
            for lam in (3.0, 20.0):
                cmc, m = eval_fast(dimg + lam * d2, qp, gp, qc, gc,
                                   same_camera_filter=True, max_rank=10)
                key = f"rho{rho}_a{alpha}_l{lam:g}"
                out[key] = {"mAP": round(float(m) * 100, 2),
                            "R1": round(float(cmc[0]) * 100, 2),
                            "R5": round(float(cmc[4]) * 100, 2),
                            "R10": round(float(cmc[9]) * 100, 2),
                            "purity": round(pur, 3), "members": round(memb, 1)}
                print(f"   a={alpha} lam={lam:<5g} mAP {m*100:6.2f} R1 {cmc[0]*100:6.2f}",
                      flush=True)
        del A, Ac
        
    Path(f"results/journal/dc_improve_{SPLIT}.json").write_text(json.dumps(out, indent=2))
    best = max(out.items(), key=lambda kv: kv[1]["mAP"])
    print(f"\nBEST {best[0]}: {best[1]}")


if __name__ == "__main__":
    main()
