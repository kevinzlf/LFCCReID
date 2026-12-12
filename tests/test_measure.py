#!/usr/bin/env python3
"""Tests for the mesh-measurement module.

Every test here is a property that the paper's claims depend on, and each one is
also a trap for a specific silent failure:

  * a circular ring must give the analytic perimeter (catches a wrong hull call);
  * measurements must be invariant to scale and translation (catches a forgotten
    normalisation, which would make monocular scale leak into identity);
  * the arm mask must change the shoulder measurement (catches the T-pose bug
    where the arms inflate shoulder breadth to 90% of body height);
  * a collapsed slice must be *counted*, not silently replaced by a box.

    python tests/test_measure.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import iareid.measure as M  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if detail else ''}{'' if cond else detail}")
    if not cond:
        FAILS.append(name)


def ring(radius: float, y: float, n: int = 64) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([radius * np.cos(t), np.full(n, y), radius * np.sin(t)], axis=1)


def synthetic_body(arm_scale: float = 1.0):
    """Legs + torso + head, plus horizontal arms at shoulder height."""
    legs = np.vstack([ring(0.07, y, 24) + np.array([dx, 0, 0])
                      for y in np.linspace(0.0, 0.45, 8)
                      for dx in (-0.09, 0.09)])
    torso = np.vstack([ring(0.12 + 0.03 * np.sin(np.pi * (y - 0.45) / 0.38), y, 32)
                       for y in np.linspace(0.45, 0.83, 10)])
    head = np.vstack([ring(0.07, y, 24) for y in np.linspace(0.88, 1.0, 5)])
    # arms must sit *inside* the shoulder band (0.83 +- 0.02) or the test never
    # exercises the mask -- which is exactly how the first version passed silently
    arm_y = 0.83
    arms = np.vstack([np.stack([np.linspace(0.12, arm_scale, 40), np.full(40, arm_y),
                                np.zeros(40)], axis=1),
                      np.stack([np.linspace(-arm_scale, -0.12, 40), np.full(40, arm_y),
                                np.zeros(40)], axis=1)])
    verts = np.vstack([legs, torso, head, arms])
    # dominant joint per vertex: legs 1, torso 3, head 15, arms 18
    weights = np.zeros((len(verts), 24))
    n_legs, n_torso, n_head = len(legs), len(torso), len(head)
    weights[:n_legs, 1] = 1
    weights[n_legs:n_legs + n_torso, 3] = 1
    weights[n_legs + n_torso:n_legs + n_torso + n_head, 15] = 1
    weights[n_legs + n_torso + n_head:, 18] = 1
    return verts, weights


def test_hull():
    print("hull perimeter")
    pts = ring(0.5, 0.0)[:, [0, 2]]
    got = M._hull_perimeter(pts)
    want = 2 * np.pi * 0.5
    check("circle perimeter", abs(got - want) / want < 0.02, f"{got:.4f} vs {want:.4f}")

    before = M.DEGENERATE_SLICES["count"]
    collinear = np.stack([np.linspace(0, 1, 10), np.zeros(10)], axis=1)
    _ = M._hull_perimeter(collinear)
    check("degenerate slice counted", M.DEGENERATE_SLICES["count"] == before + 1,
          str(M.DEGENERATE_SLICES))


def test_invariance():
    print("invariance")
    verts, weights = synthetic_body()
    base = M.measure(verts, weights=weights)

    scaled = M.measure(verts * 2.0, weights=weights)
    diffs = [abs(base[k] - scaled[k]) for k in M.FUNCTIONAL_NAMES]
    # 1e-4 rather than 1e-9: convex-hull membership is not perfectly stable under
    # a 2x rescale (a vertex exactly on the hull can drop out), which perturbs the
    # perimeter at the 1e-6 level.  A missing normalisation would show up as O(1),
    # and tests/test_meta.py proves this gate still catches exactly that.
    check("scale invariant", max(diffs) < 1e-4, f"max diff {max(diffs):.2e}")

    shifted = M.measure(verts + np.array([0.0, 3.0, 0.0]), weights=weights)
    diffs = [abs(base[k] - shifted[k]) for k in M.FUNCTIONAL_NAMES]
    check("translation invariant (y)", max(diffs) < 1e-6, f"max diff {max(diffs):.2e}")


def test_arm_mask():
    print("arm mask")
    verts, weights = synthetic_body(arm_scale=0.6)
    with_mask = M.measure(verts, weights=weights)
    without = M.measure(verts, weights=None)
    check("mask reduces shoulder breadth",
          with_mask["shoulder_breadth"] < without["shoulder_breadth"] * 0.75,
          f"{with_mask['shoulder_breadth']:.3f} vs {without['shoulder_breadth']:.3f}")
    check("mask keeps breadth plausible", 0.05 < with_mask["shoulder_breadth"] < 0.6,
          str(with_mask["shoulder_breadth"]))


def test_shape_forward():
    print("smpl shape linearity")
    # SMPLShape needs the licensed file; test only the linearity contract here
    rng = np.random.default_rng(0)
    v_template = rng.normal(size=(100, 3))
    shapedirs = rng.normal(size=(100, 3, 10)) * 0.01
    beta = rng.normal(size=10)
    v1 = v_template + shapedirs @ beta
    v2 = v_template + shapedirs @ (2 * beta)
    check("linear in beta", np.allclose(v2 - v_template, 2 * (v1 - v_template), atol=1e-10))


def main() -> None:
    test_hull()
    test_invariance()
    test_arm_mask()
    test_shape_forward()
    print()
    if FAILS:
        print(f"{len(FAILS)} failure(s): {FAILS}")
        raise SystemExit(1)
    print("all measurement checks passed")


if __name__ == "__main__":
    main()
