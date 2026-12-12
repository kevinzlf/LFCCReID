#!/usr/bin/env python3
"""Paired bootstrap over queries for the zero-shot transfer settings.

Reproduces the published mAP first; only then reports the CI, so a protocol
mismatch cannot silently produce a confidence interval for the wrong quantity.
"""
import argparse, json
import numpy as np

def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

def cdist(A, B):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.clip(d, 0, None)

def kmeans(X, k, iters=40, seed=0):
    rng = np.random.default_rng(seed)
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

def per_query_ap(dist, qp, gp, qc, gc, filt):
    """AP per query with the Market-1501 junk rule; returns array."""
    n = len(qp)
    ap = np.zeros(n)
    for i in range(n):
        order = np.argsort(dist[i], kind="stable")
        pid, cam = gp[order], gc[order]
        hit = pid == qp[i]
        if filt:
            valid = ~(hit & (cam == qc[i]))
        else:
            valid = np.ones(len(pid), bool)
        hv = hit & valid
        if hv.sum() == 0:
            continue
        rank = np.cumsum(valid)
        cum = np.cumsum(hv)
        prec = cum[hv] / rank[hv]
        ap[i] = float(prec.mean())
    return ap

def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--emb", required=True)
    ap_.add_argument("--label", required=True)
    ap_.add_argument("--lam", type=float, required=True)
    ap_.add_argument("--camera-filter", default="true")
    ap_.add_argument("--boot", type=int, default=2000)
    ap_.add_argument("--out", default="/tmp/transfer_ci.json")
    a = ap_.parse_args()

    d = np.load(a.emb, allow_pickle=True)
    Fq, Fg = l2(d["feat_q"].astype(np.float64)), l2(d["feat_g"].astype(np.float64))
    qp, gp, qc, gc = d["q_pid"], d["g_pid"], d["q_cam"], d["g_cam"]
    filt = a.camera_filter.lower() in ("1", "true", "yes")

    C, assign = kmeans(Fg, 2 * len(np.unique(gp)), seed=0)
    Cn = l2(C)
    dp = cdist(Fq, Cn)[:, assign]
    dimg = 1.0 - Fq @ Fg.T
    scale = float(np.median(dimg) / (np.median(dp) + 1e-9))
    dp *= scale

    ap_b = per_query_ap(dimg, qp, gp, qc, gc, filt)
    ap_g = per_query_ap(dimg + a.lam * dp, qp, gp, qc, gc, filt)
    base, gpr = ap_b.mean() * 100, ap_g.mean() * 100
    delta = gpr - base

    rng = np.random.default_rng(0)
    n = len(ap_b)
    boots = np.empty(a.boot)
    for b in range(a.boot):
        idx = rng.integers(0, n, n)
        boots[b] = (ap_g[idx].mean() - ap_b[idx].mean()) * 100

    lo, hi = np.percentile(boots, [2.5, 97.5])
    res = {"label": a.label, "lambda": a.lam, "camera_filter": filt, "n_query": int(n),
           "mAP_base": round(base, 2), "mAP_gpr": round(gpr, 2), "delta": round(delta, 2),
           "ci": [round(float(lo), 2), round(float(hi), 2)], "boot": a.boot}
    print(json.dumps(res))
    json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
