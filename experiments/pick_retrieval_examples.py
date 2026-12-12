#!/usr/bin/env python3
"""Pick one query per (dataset, encoder) where every baseline result in the top-5
is wrong and the refined top-5 is almost entirely right.

Shows several encoders on several datasets, which is what the qualitative figure
needs: the failure is not specific to one backbone.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cdist(A, B):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.clip(d, 0, None)


def kmeans(X, k, iters=60, seed=0):
    rng = np.random.default_rng(seed)
    k = min(k, len(X))
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        newC = np.stack([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
        newC = l2(newC)
        if np.allclose(newC, C, atol=1e-6):
            C = newC
            break
        C = newC
    return C, a


CASES = {
    ("PRCC", "CSCI"):   ("results/emb_csci/cc_emb_epoch0.npz", 1e3),
    ("PRCC", "DIFFER"): ("results/emb_differ/prcc_cc_emb.npz", 1e3),
    ("LTCC", "CSCI"):   ("results/emb_ltcc_fixed/csci_cc.npz", 1e3),
    ("LTCC", "ResNet-50"): ("results/emb_ltcc_fixed/resnet50_cc.npz", 1e3),
}


def main() -> None:
    out = {}
    for (ds, enc), (path, lam) in CASES.items():
        p = Path(path)
        if not p.exists():
            print(f"[skip] {ds}/{enc}")
            continue
        d = np.load(p)
        Fq = l2(d["feat_q"].astype(np.float64))
        Fg = l2(d["feat_g"].astype(np.float64))
        qp, gp, qc, gc = d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"]
        dimg = 1.0 - Fq @ Fg.T
        C, a = kmeans(Fg, int(len(np.unique(gp)) * 2), seed=0)
        dp = cdist(Fq, l2(C))[:, a]
        dp *= float(np.median(dimg) / (np.median(dp) + 1e-9))
        score = dimg + lam * dp

        best = None
        for i in range(len(qp)):
            legal = ~((gc == qc[i]) & (gp == qp[i]))
            db = np.where(legal, dimg[i], np.inf)
            dsv = np.where(legal, score[i], np.inf)
            b5 = np.argsort(db, kind="stable")[:5]
            s5 = np.argsort(dsv, kind="stable")[:5]
            bh = int((gp[b5] == qp[i]).sum())
            gh = int((gp[s5] == qp[i]).sum())
            if bh == 0 and gh >= 4:
                cand = (gh, -len(np.flatnonzero(examples_seen)) if False else 0, i,
                        b5.tolist(), s5.tolist())
                if best is None or gh > best[0]:
                    best = cand
        if best is None:
            print(f"[{ds}/{enc}] no query qualifies")
            continue
        out[f"{ds}|{enc}"] = {"query": int(best[2]),
                              "baseline_top5": best[3], "gpr_top5": best[4],
                              "gpr_correct": int(best[0])}
        print(f"[{ds}/{enc}] query {best[2]}  baseline 0/5 correct, "
              f"+GPR {best[0]}/5 correct")

    Path("results/journal/retrieval_examples.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote results/journal/retrieval_examples.json ({len(out)} cases)")


if __name__ == "__main__":
    main()
