"""Re-ID retrieval metrics (CMC / mAP), matching the standard Market-1501 protocol."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def eval_distance_matrix(
    dist: np.ndarray,
    q_pids: np.ndarray,
    g_pids: np.ndarray,
    q_cams: np.ndarray,
    g_cams: np.ndarray,
    max_rank: int = 50,
    same_camera_filter: bool = True,
) -> Tuple[np.ndarray, float]:
    """CMC curve and mAP from a query-by-gallery distance matrix.

    Same-camera, same-identity gallery items are excluded from both the AP
    denominator and the CMC rank, as in the Market-1501 protocol.  This filter
    must be disabled for benchmarks whose query and gallery share camera labels
    (LTCC), where it would delete every true match.
    """
    dist = np.asarray(dist, dtype=np.float64)
    q_pids, g_pids = np.asarray(q_pids), np.asarray(g_pids)
    q_cams, g_cams = np.asarray(q_cams), np.asarray(g_cams)
    if dist.shape != (len(q_pids), len(g_pids)):
        raise ValueError("distance matrix shape does not match pid counts")

    num_q = dist.shape[0]
    ranks = np.full(num_q, max_rank + 1, dtype=np.int64)
    ap = np.zeros(num_q, dtype=np.float64)

    order = np.argsort(dist, axis=1)
    for i in range(num_q):
        g_idx = order[i]
        pid = g_pids[g_idx]
        cam = g_cams[g_idx]
        if same_camera_filter:
            keep = ~((cam == q_cams[i]) & (pid == q_pids[i]))
        else:
            keep = np.ones_like(pid, dtype=bool)
        g_idx, pid = g_idx[keep], pid[keep]

        hit = pid == q_pids[i]
        if not hit.any():
            continue
        ranks[i] = int(np.argmax(hit)) + 1

        # average precision over the kept list
        cum_hits = np.cumsum(hit)
        precision_at_hit = cum_hits[hit] / (np.where(hit)[0] + 1.0)
        ap[i] = float(precision_at_hit.mean())

    cmc = np.array([(ranks <= r).mean() for r in range(1, max_rank + 1)], dtype=np.float64)
    return cmc, float(ap.mean())


def rank1(cmc: np.ndarray) -> float:
    return float(cmc[0]) if len(cmc) else float("nan")


def paired_bootstrap(
    ap_a: np.ndarray,
    ap_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 0,
) -> Tuple[float, float]:
    """Paired bootstrap over queries; returns (mean delta, two-sided p-value)."""
    a, b = np.asarray(ap_a), np.asarray(ap_b)
    if a.shape != b.shape:
        raise ValueError("paired test needs equal-length AP vectors")
    rng = np.random.default_rng(seed)
    n = len(a)
    deltas = np.empty(n_resamples)
    for k in range(n_resamples):
        idx = rng.integers(0, n, n)
        deltas[k] = a[idx].mean() - b[idx].mean()
    delta = float(a.mean() - b.mean())
    p = 2.0 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return delta, float(min(p, 1.0))
