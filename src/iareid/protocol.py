"""Single entry point for evaluating a protocol.

Every experiment used to re-implement "load the embedding, build the distance,
call the evaluator" and each copy could silently forget a dataset-specific rule.
This module owns those rules in one place, so forgetting them is impossible
rather than merely discouraged.

Rules encoded here (each one has cost a wrong result at least once):
  * LTCC query and gallery share camera ids -> the Market-1501 same-camera filter
    must be OFF, otherwise every true match is deleted and mAP collapses;
  * PRCC uses disjoint cameras -> the filter must be ON;
  * embeddings are matched to the protocol by *path*, never by positional order.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .metrics import eval_distance_matrix

# dataset -> whether the same-camera filter applies
# LTCC uses the Market-1501 junk rule as well.  We previously disabled it on the
# grounds that "the exclusion deletes every true match" -- that was an artefact of
# a second bug, a gallery filtered down to the queried identities, where a query's
# identity really did have no cross-camera images left.  With the full test gallery
# (7050 images, 75 ids) every query keeps at least 4 true matches, and the
# reference implementation in the CSCI release (tools/eval_metrics.py) applies the
# exclusion.  Our evaluator now matches that reference to four decimal places on
# both PRCC and LTCC; see experiments/verify_against_reference.py.
SAME_CAMERA_FILTER = {"prcc": True, "ltcc": True, "ccvid": True, "ccda": True}


def same_camera_filter(dataset: str) -> bool:
    if dataset not in SAME_CAMERA_FILTER:
        raise KeyError(f"unknown dataset {dataset!r}: add its camera convention to "
                       f"SAME_CAMERA_FILTER deliberately, do not guess")
    return SAME_CAMERA_FILTER[dataset]


def epoch_of(path: Path) -> int:
    """Epoch number of an embedding dump, for ordering.

    ``sorted(glob(...))`` puts epoch5 after epoch20; this is the one and only
    place that decision is made.
    """
    m = re.search(r"epoch(\d+)", Path(path).name)
    if m is None:
        raise ValueError(f"no epoch number in {path!s}")
    return int(m.group(1))


def list_embeddings(directory: str | Path, setting: str) -> List[Path]:
    files = list(Path(directory).glob(f"{setting}_emb_epoch*.npz"))
    return sorted(files, key=epoch_of)


def load_embedding(directory: str | Path, setting: str, epoch: int | None = None) -> Tuple[dict, Path]:
    """Load an embedding dump and *assert* which epoch it is."""
    files = list_embeddings(directory, setting)
    if not files:
        raise FileNotFoundError(f"no {setting} embedding dump in {directory}")
    if epoch is None:
        chosen = files[-1]
    else:
        matches = [f for f in files if epoch_of(f) == epoch]
        if not matches:
            raise FileNotFoundError(f"no {setting} dump for epoch {epoch} in {directory}; "
                                    f"available {[epoch_of(f) for f in files]}")
        chosen = matches[0]
    data = np.load(chosen)
    data = {k: data[k] for k in data.files}
    data["_epoch"] = epoch_of(chosen)
    print(f"[embedding] {chosen.name} (epoch {data['_epoch']})")
    return data, chosen


def align_by_path(
    samples: Sequence, paths: Sequence[str], index: Dict[str, int], what: str = "samples"
) -> np.ndarray:
    """Map protocol samples onto rows of a cached array by path, with checks."""
    missing = [s.path for s in samples if s.path not in index]
    if missing:
        raise KeyError(f"{len(missing)} {what} have no cached row, e.g. {missing[:3]}")
    idx = np.array([index[s.path] for s in samples])
    if idx.max() >= len(paths):
        raise IndexError(f"{what}: index {int(idx.max())} out of range for {len(paths)} rows")
    return idx


def score(
    dist: np.ndarray,
    query: Sequence,
    gallery: Sequence,
    dataset: str,
    note: str = "",
) -> Tuple[float, float]:
    """mAP and Rank-1 under the correct convention for ``dataset``."""
    q_pid = np.array([s.pid for s in query]); g_pid = np.array([s.pid for s in gallery])
    q_cam = np.array([s.cam for s in query]); g_cam = np.array([s.cam for s in gallery])

    if dist.shape != (len(query), len(gallery)):
        raise ValueError(f"distance matrix {dist.shape} does not match "
                         f"{len(query)} queries x {len(gallery)} gallery")

    filt = same_camera_filter(dataset)
    # A protocol whose query/gallery share every camera cannot survive the filter;
    # catch it here instead of reporting mAP = 0 as if it were a result.
    if filt and len(set(q_cam.tolist()) & set(g_cam.tolist())) == len(set(q_cam.tolist())):
        shared = set(q_cam.tolist()) & set(g_cam.tolist())
        if shared:
            raise ValueError(
                f"{dataset}: query and gallery share cameras {sorted(shared)} while the "
                f"same-camera filter is on -- this deletes true matches. "
                f"Add the dataset to SAME_CAMERA_FILTER with the correct value."
            )

    cmc, mAP = eval_distance_matrix(dist, q_pid, g_pid, q_cam, g_cam, same_camera_filter=filt)
    if note:
        print(f"[score] {note}: mAP {mAP:.4f} R1 {cmc[0]:.4f}")
    return float(mAP), float(cmc[0])


def ap_vector(dist: np.ndarray, query: Sequence, gallery: Sequence, dataset: str) -> np.ndarray:
    """Per-query average precision, for paired tests."""
    q_pid = np.array([s.pid for s in query]); g_pid = np.array([s.pid for s in gallery])
    q_cam = np.array([s.cam for s in query]); g_cam = np.array([s.cam for s in gallery])
    filt = same_camera_filter(dataset)
    order = np.argsort(dist, axis=1)
    aps = np.zeros(len(query))
    for i in range(len(query)):
        idx = order[i]
        pid, cam = g_pid[idx], g_cam[idx]
        if filt:
            keep = ~((cam == q_cam[i]) & (pid == q_pid[i]))
            pid = pid[keep]
        hit = pid == q_pid[i]
        if hit.any():
            aps[i] = (np.cumsum(hit)[hit] / (np.where(hit)[0] + 1.0)).mean()
    return aps
