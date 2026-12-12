"""Calibration and selective-prediction diagnostics.

Implemented with numpy only (plus an optional torch path) so that the paper's
metrics can be recomputed from dumped ``.npz`` files without a GPU.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))


# --------------------------------------------------------------------------- #
# interval calibration
# --------------------------------------------------------------------------- #
def picp(lower: np.ndarray, upper: np.ndarray, target: np.ndarray) -> float:
    """Prediction interval coverage probability (empirical coverage)."""
    lower, upper, target = map(np.asarray, (lower, upper, target))
    return float(((target >= lower) & (target <= upper)).mean())


def mean_interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float((np.asarray(upper) - np.asarray(lower)).mean())


def coverage_by_group(
    lower: np.ndarray,
    upper: np.ndarray,
    target: np.ndarray,
    groups: Sequence,
) -> Dict[str, Tuple[float, float]]:
    """Coverage and width per group (garment type, view, occlusion level, camera)."""
    lower, upper, target = map(np.asarray, (lower, upper, target))
    groups = np.asarray(groups)
    out: Dict[str, Tuple[float, float]] = {}
    for g in np.unique(groups):
        m = groups == g
        out[str(g)] = (picp(lower[m], upper[m], target[m]), mean_interval_width(lower[m], upper[m]))
    return out


def ece_quantile(predicted_cdf: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error from the probability integral transform.

    For a calibrated predictive distribution the PIT values F_i(y_i) are uniform
    on [0, 1].  We bin them and sum |empirical frequency - bin width|.

    The previous implementation mixed two different notions (CDF uniformity and
    interval coverage) and compared against ``1 - nominal``, which is not a
    calibration error at all; it had no callers, so it is replaced rather than
    kept for compatibility.
    """
    u = np.clip(np.asarray(predicted_cdf, dtype=np.float64).ravel(), 0.0, 1.0)
    if u.size == 0:
        return float("nan")
    counts, _ = np.histogram(u, bins=np.linspace(0.0, 1.0, n_bins + 1))
    freq = counts / u.size
    return float(np.abs(freq - 1.0 / n_bins).sum())


def spearman_sigma_error(sigma: np.ndarray, error: np.ndarray) -> float:
    """Rank correlation between predicted uncertainty and realised error."""
    a = np.asarray(sigma, dtype=np.float64).ravel()
    b = np.asarray(error, dtype=np.float64).ravel()
    if a.size < 2:
        return float("nan")

    def rank(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x)
        r = np.empty_like(order, dtype=np.float64)
        r[order] = np.arange(len(x), dtype=np.float64)
        return r

    ra, rb = rank(a) - rank(a).mean(), rank(b) - rank(b).mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


# --------------------------------------------------------------------------- #
# selective prediction
# --------------------------------------------------------------------------- #
def risk_coverage_curve(score: np.ndarray, error: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Sort by descending confidence (reliability), return (coverage, risk)."""
    score = np.asarray(score, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    order = np.argsort(-score)
    err_sorted = error[order]
    cum_risk = np.cumsum(err_sorted) / np.arange(1, len(err_sorted) + 1)
    coverage = np.arange(1, len(err_sorted) + 1) / len(err_sorted)
    return coverage, cum_risk


def aurc(score: np.ndarray, error: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    coverage, risk = risk_coverage_curve(score, error)
    return float(_trapz(risk, coverage))


def ause(score: np.ndarray, error: np.ndarray) -> float:
    """Excess AURC over the optimal (oracle) ordering, normalised to [0, 1]."""
    coverage, risk = risk_coverage_curve(score, error)
    area = float(_trapz(risk, coverage))
    _, oracle = risk_coverage_curve(-np.asarray(error), np.asarray(error))
    oracle_area = float(_trapz(oracle, coverage))
    worst = float(_trapz(np.full_like(risk, np.asarray(error).mean()), coverage))
    denom = worst - oracle_area
    return float((area - oracle_area) / denom) if denom > 0 else 0.0


def conformal_quantile(scores: np.ndarray, alpha: float = 0.1) -> float:
    """Split-conformal threshold with finite-sample correction.

    Returns the (1-alpha) quantile of the calibration nonconformity scores with
    the standard ceil((n+1)(1-alpha))/n adjustment.
    """
    s = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    n = len(s)
    if n == 0:
        raise ValueError("empty calibration set")
    k = int(np.ceil((n + 1) * (1.0 - alpha))) - 1
    k = min(max(k, 0), n - 1)
    return float(s[k])


def isotonic_calibrate(
    r_raw: np.ndarray,
    error: np.ndarray,
    tolerance: float,
    n_bins: int = 20,
) -> Dict[str, np.ndarray]:
    """Monotone binning of the reliability score against admissibility.

    Deliberately simple: the paper only needs a monotone map from raw score to
    P(error <= tolerance), and a monotone histogram is easier to audit than a
    fancier regressor.
    """
    r = np.asarray(r_raw, dtype=np.float64)
    y = (np.asarray(error) <= tolerance).astype(np.float64)
    edges = np.quantile(r, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9
    centres, probs = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r >= lo) & (r < hi)
        if m.sum() == 0:
            continue
        centres.append(r[m].mean())
        probs.append(y[m].mean())
    # enforce monotonicity by a running max (pool adjacent violators, simplified)
    probs = np.maximum.accumulate(np.asarray(probs))
    return {"centres": np.asarray(centres), "probs": probs}


def selective_mAP(
    distance_fn,
    reliable: np.ndarray,
    fractions: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
) -> Dict[str, float]:
    """mAP when geometry is applied only to the most reliable fraction of queries.

    ``distance_fn(keep_mask)`` must return the mAP of that restricted setting.
    """
    order = np.argsort(-np.asarray(reliable))
    out = {}
    for frac in fractions:
        k = max(1, int(round(frac * len(order))))
        keep = np.zeros_like(order, dtype=bool)
        keep[order[:k]] = True
        out[f"mAP@{int(frac * 100)}%"] = float(distance_fn(keep))
    return out


# --------------------------------------------------------------------------- #
# conformal false-discovery control for accepted geometric matches
# --------------------------------------------------------------------------- #
def fdr_threshold(
    scores: np.ndarray,
    is_correct: np.ndarray,
    alpha: float = 0.10,
    delta: float = 0.10,
) -> Dict[str, float]:
    """Pick an acceptance threshold that controls the false discovery rate.

    ``scores`` are distance-like (lower = more confident); a pair is accepted
    when its score is below the returned threshold.  We sweep the sorted list and
    keep the largest accepted set whose FDR plus a finite-sample correction term
    stays below ``alpha``:

        FDR_hat(k) + sqrt(log(1/delta) / (2k)) <= alpha

    The correction is the Hoeffding bound for a bounded empirical mean, so the
    guarantee is conservative rather than exact; it is the standard price of a
    distribution-free statement and it is what makes the gate auditable.

    Returns tau, achieved coverage, estimated FDR at tau, and the accepted set size.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    is_correct = np.asarray(is_correct).astype(bool).ravel()
    if scores.size != is_correct.size:
        raise ValueError("scores and labels must have the same length")
    if scores.size == 0:
        return {"tau": float("nan"), "coverage": 0.0, "fdr": float("nan"), "accepted": 0}

    order = np.argsort(scores)
    sorted_scores = scores[order]
    sorted_correct = is_correct[order]

    best_k, best_tau, best_fdr = 0, float(sorted_scores[0]), 0.0
    cumulative_wrong = np.cumsum(~sorted_correct)
    for k in range(1, scores.size + 1):
        fdr_hat = cumulative_wrong[k - 1] / k
        if fdr_hat + np.sqrt(np.log(1.0 / delta) / (2.0 * k)) <= alpha:
            best_k, best_tau, best_fdr = k, float(sorted_scores[k - 1]), float(fdr_hat)

    return {
        "tau": best_tau,
        "coverage": best_k / scores.size,
        "fdr": best_fdr,
        "accepted": int(best_k),
    }
