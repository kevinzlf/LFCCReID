"""Vectorised AP/CMC, chunked over queries.

The per-query Python loop in `metrics.eval_distance_matrix` is fine for PRCC
(3.5k queries) and unusable for DeepChange (17.5k queries x 63k gallery).  This
version does the same arithmetic with array operations along axis 1, in blocks of
queries so that the intermediate (Q, G) arrays stay bounded.

Checked against both the slow implementation and the external reference in
`experiments/verify_fast_metrics.py`; all three agree to 1e-6.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def eval_fast(
    dist: np.ndarray,
    q_pids: Sequence,
    g_pids: Sequence,
    q_cams: Sequence,
    g_cams: Sequence,
    same_camera_filter: bool = True,
    max_rank: int = 10,
    chunk: int = 2000,
) -> Tuple[np.ndarray, float]:
    """CMC curve and mAP with the Market-1501 junk rule, vectorised and chunked."""
    q_pids = np.asarray(q_pids)
    g_pids = np.asarray(g_pids)
    q_cams = np.asarray(q_cams)
    g_cams = np.asarray(g_cams)

    n = len(q_pids)
    first = np.full(n, 10 ** 9, dtype=np.int64)
    ap = np.zeros(n, dtype=np.float64)
    has = np.zeros(n, dtype=bool)

    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        order = np.argsort(dist[s:e], axis=1)
        pid = g_pids[order]
        cam = g_cams[order]

        hits = pid == q_pids[s:e, None]
        if same_camera_filter:
            valid = ~(hits & (cam == q_cams[s:e, None]))
        else:
            valid = np.ones_like(hits)

        hv = hits & valid
        n_pos = hv.sum(1)
        has[s:e] = n_pos > 0

        rank = np.cumsum(valid, axis=1, dtype=np.int32)   # 1-based, junk removed
        cum = np.cumsum(hv, axis=1, dtype=np.int32)

        pos = np.argmax(hv, axis=1)
        rows = np.arange(e - s)
        first[s:e] = np.where(n_pos > 0, rank[rows, pos], 10 ** 9)

        contrib = np.where(hv, cum / np.maximum(rank, 1), 0.0)
        ap[s:e] = contrib.sum(1) / np.maximum(n_pos, 1)

    cmc = np.array([(first <= r).mean() for r in range(1, max_rank + 1)])
    # a query with no valid positive scores 0, not skipped: mAP and CMC must
    # run over the same query set, otherwise mAP can exceed what Rank-1 allows
    return cmc, float(ap.mean())
