"""Anthropometric measurements computed directly from a rest-pose SMPL mesh.

Landmark-index based regressors are brittle (the indices differ between SMPL
versions and are easy to get silently wrong).  Instead we measure what the paper
actually talks about -- breadths and girths at anatomically meaningful heights --
by slicing the mesh along the vertical axis:

    width(y)  = max x - min x of the slice
    girth(y)  = convex-hull perimeter of the slice

and then convert every length into a fraction of body height, so the descriptor
is invariant to the arbitrary monocular scale (Sec. 3.4 of the paper).

The twelve functionals are the ones the paper names: shoulder breadth, chest /
waist / hip measurements, torso and limb lengths, and four dimensionless ratios.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

FUNCTIONAL_NAMES = (
    "shoulder_breadth",
    "chest_girth",
    "waist_girth",
    "hip_breadth",
    "torso_length",
    "thigh_girth",
    "calf_girth",
    "leg_length",
    "head_height",
    "arm_span_ratio",
    "chest_waist_ratio",
    "shoulder_hip_ratio",
)

# Fractions of body height measured from the *lowest* point (feet) upward.
LEVELS = {
    "ankle": 0.06,
    "calf": 0.22,
    "thigh": 0.42,
    "hip": 0.52,
    "waist": 0.62,
    "chest": 0.74,
    "shoulder": 0.83,
    "neck": 0.88,
}


def _slice(vertices: np.ndarray, y_low: float, y_high: float) -> np.ndarray:
    y = vertices[:, 1]
    return vertices[(y >= y_low) & (y <= y_high)][:, [0, 2]]


# Counts slices that fell back to the bounding-box approximation.  A silent
# fallback would turn "girth" into a box perimeter and every downstream number
# would stay plausible while meaning something else.
DEGENERATE_SLICES = {"count": 0, "total": 0}


def _hull_perimeter(points_2d: np.ndarray) -> float:
    if len(points_2d) < 3:
        DEGENERATE_SLICES["count"] += 1
        DEGENERATE_SLICES["total"] += 1
        return 0.0
    from scipy.spatial import ConvexHull, QhullError

    DEGENERATE_SLICES["total"] += 1
    try:
        hull = ConvexHull(points_2d)
    except QhullError:
        # genuinely collinear slice (e.g. a single row of vertices)
        DEGENERATE_SLICES["count"] += 1
        span = points_2d.max(0) - points_2d.min(0)
        return float(2.0 * (span[0] + span[1]))
    pts = points_2d[hull.vertices]
    return float(np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1).sum())


ARM_JOINTS = set(range(16, 24))  # shoulder joints and distal arm in the SMPL joint order


def torso_mask(weights: np.ndarray) -> np.ndarray:
    """Vertices whose dominant joint is not an elbow/wrist/hand.

    SMPL's rest pose is a T-pose, so at shoulder height the mesh spans the arms
    as well as the torso; without this mask "shoulder breadth" comes out at 90%
    of body height.
    """
    dominant = np.argmax(weights, axis=1)
    return ~np.isin(dominant, list(ARM_JOINTS))


def _has_gap(points_x: np.ndarray, gap: float) -> bool:
    """True when the x-projection splits into two clusters (two legs).

    The comparison is purely relative: rounding to a fixed decimal (the previous
    implementation) made the result depend on the absolute scale of the mesh, so
    a mesh measured in different units could report a different crotch height.
    """
    if points_x.size < 8:
        return False
    xs = np.sort(points_x)
    return bool(xs.size > 1 and np.diff(xs).max() > gap)


def _crotch_level(vertices: np.ndarray, y_min: float, height: float,
                  gap_frac: float = 0.015) -> float:
    """Highest height at which the slice still splits into two legs."""
    best = y_min + 0.45 * height
    for frac in np.linspace(0.25, 0.60, 36):
        y = y_min + frac * height
        band = vertices[(vertices[:, 1] >= y - 0.01 * height) & (vertices[:, 1] <= y + 0.01 * height)]
        if _has_gap(band[:, 0], gap_frac * height):
            best = y
        else:
            break
    return best


def _neck_level(vertices: np.ndarray, y_min: float, height: float) -> float:
    """Neck constriction: narrowest slice between the shoulders and the head."""
    best_y, best_w = y_min + 0.9 * height, np.inf
    for frac in np.linspace(0.85, 0.95, 21):
        y = y_min + frac * height
        band = vertices[(vertices[:, 1] >= y - 0.01 * height) & (vertices[:, 1] <= y + 0.01 * height)]
        if len(band) < 4:
            continue
        w = float(band[:, 0].max() - band[:, 0].min())
        if w < best_w:
            best_y, best_w = y, w
    return best_y


def measure(vertices: np.ndarray, band: float = 0.02,
            weights: np.ndarray | None = None) -> Dict[str, float]:
    """Return the twelve functionals for one rest-pose mesh, in metres or ratios."""
    if weights is not None:
        keep = torso_mask(weights)
        # keep arms for the span measurement, drop them for every band measure
        torso_vertices = vertices[keep]
    else:
        torso_vertices = vertices

    y = vertices[:, 1]
    y_min, y_max = float(y.min()), float(y.max())
    height = max(y_max - y_min, 1e-6)

    slices: Dict[str, np.ndarray] = {}
    for name, frac in LEVELS.items():
        centre = y_min + frac * height
        slices[name] = _slice(torso_vertices, centre - band * height, centre + band * height)

    def width(name: str) -> float:
        pts = slices[name]
        return float(pts[:, 0].max() - pts[:, 0].min()) if len(pts) else 0.0

    def girth(name: str) -> float:
        return _hull_perimeter(slices[name])

    shoulder = width("shoulder")
    hip = width("hip")
    chest_g = girth("chest")
    waist_g = girth("waist")

    # --- geometry-derived lengths (not fractions of height, or they would carry
    #     no shape information and every identity would look the same) ---
    crotch_y = _crotch_level(torso_vertices, y_min, height)
    # the shoulder band is defined at a fixed fraction of height, so its level is
    # known by construction; only the crotch and neck levels need detection
    shoulder_y = y_min + LEVELS["shoulder"] * height
    torso = max(shoulder_y - crotch_y, 0.0)
    legs = max(crotch_y - y_min, 0.0)
    head = max(y_max - _neck_level(torso_vertices, y_min, height), 0.0)

    # arm span proxy: the widest horizontal extent anywhere on the mesh
    arm_span = float(vertices[:, 0].max() - vertices[:, 0].min())

    return {
        "shoulder_breadth": shoulder / height,
        "chest_girth": chest_g / height,
        "waist_girth": waist_g / height,
        "hip_breadth": hip / height,
        "torso_length": torso / height,
        "thigh_girth": girth("thigh") / height,
        "calf_girth": girth("calf") / height,
        "leg_length": legs / height,
        "head_height": head / height,
        "arm_span_ratio": arm_span / height,
        "chest_waist_ratio": chest_g / (waist_g + 1e-6),
        "shoulder_hip_ratio": shoulder / (hip + 1e-6),
    }


def measure_vector(vertices: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Twelve functionals as a fixed-order vector."""
    m = measure(vertices, weights=weights)
    return np.array([m[k] for k in FUNCTIONAL_NAMES], dtype=np.float64)


def measure_batch(vertices: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """vertices: [V, 3, N] -> [N, 12]."""
    if vertices.ndim != 3 or vertices.shape[1] != 3:
        raise ValueError("expected [V, 3, N]")
    return np.stack([measure_vector(vertices[:, :, i], weights) for i in range(vertices.shape[2])])


def describe() -> List[str]:
    return list(FUNCTIONAL_NAMES)
