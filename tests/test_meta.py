#!/usr/bin/env python3
"""Meta-verification: prove the checks can fail.

A test that has never failed is not evidence.  This script loads *mutated* copies
of the modules (one deliberate bug each) and asserts that the corresponding
property check now fails; then it loads the pristine module and asserts the check
passes again.  A mutation that goes undetected means the gate is fake.

    python tests/test_meta.py
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src" / "iareid"


def load_mutated(module: str, old: str, new: str, tag: str):
    """Import `<module>.py` after replacing `old` with `new`."""
    text = (SRC / f"{module}.py").read_text()
    if old not in text:
        raise AssertionError(f"mutation anchor not found in {module}: {old[:60]!r}")
    mutated = text.replace(old, new, 1)
    tmp = Path(tempfile.mkdtemp()) / f"{module}_{tag}.py"
    tmp.write_text(mutated)
    spec = importlib.util.spec_from_file_location(f"{module}_{tag}", tmp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_pristine(module: str):
    text = (SRC / f"{module}.py").read_text()
    tmp = Path(tempfile.mkdtemp()) / f"{module}_pristine.py"
    tmp.write_text(text)
    spec = importlib.util.spec_from_file_location(f"{module}_pristine", tmp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# properties, each written so that a specific bug makes it fail
# --------------------------------------------------------------------------- #
def prop_fdr_controls_false_discovery(cal):
    rng = np.random.default_rng(0)
    n = 2000
    correct = rng.random(n) < 0.3
    scores = np.where(correct, rng.normal(0.2, 0.06, n), rng.normal(0.6, 0.1, n))
    res = cal.fdr_threshold(scores, correct, alpha=0.10, delta=0.20)
    accepted = scores <= res["tau"]
    return bool(accepted.any()) and res["fdr"] <= 0.10 + 1e-9


def prop_same_camera_excluded(met):
    dist = np.array([[0.1, 2.0], [2.0, 0.2]])
    cmc, _ = met.eval_distance_matrix(dist, np.array([0, 1]), np.array([0, 1]),
                                      np.array([1, 1]), np.array([1, 1]))
    return float(cmc[0]) == 0.0


def prop_aurc_orders_by_confidence(cal):
    rng = np.random.default_rng(1)
    err = np.abs(rng.normal(0, 1, 400))
    good = -err + rng.normal(0, 0.01, 400)
    bad = rng.normal(0, 1, 400)
    return cal.aurc(good, err) < cal.aurc(bad, err)


def prop_w2_zero_at_identity(was):
    """W2^2(x, x) must be exactly zero; a sign flip on the trace term breaks it."""
    import torch

    torch.manual_seed(0)
    B, G = 4, 3
    mu = torch.randn(B, G)
    A = torch.randn(B, G, G) * 0.2
    S = A @ A.transpose(-1, -2) + torch.eye(G)
    return float(was.w2_squared(mu, S, mu, S).max()) < 1e-4


def prop_tobit_penalises_exceeding_bound(cen):
    import torch

    mu = torch.zeros(1, 2)
    sigma = torch.ones(1, 2)
    target = torch.zeros(1, 2)
    upper = torch.ones(1, 2)
    cen_mask = torch.zeros(1, 2)
    ll_ok = cen.tobit_loglik(mu, sigma, target, upper, cen_mask)
    ll_bad = cen.tobit_loglik(mu + 3.0, sigma, target, upper, cen_mask)
    return bool(ll_bad.mean() < ll_ok.mean())


def _synthetic_body(scale: float = 1.0, arm_scale: float = 0.6):
    """Small leg/torso/head/arm mesh; enough to exercise the normalisation."""
    def ring(radius, y, n=24):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.stack([radius * np.cos(t), np.full(n, y), radius * np.sin(t)], axis=1)

    legs = np.vstack([ring(0.07, y) + np.array([dx, 0, 0])
                      for y in np.linspace(0, 0.45, 6) for dx in (-0.09, 0.09)])
    torso = np.vstack([ring(0.12, y, 32) for y in np.linspace(0.45, 0.83, 8)])
    head = np.vstack([ring(0.07, y) for y in np.linspace(0.88, 1.0, 4)])
    arms = np.vstack([np.stack([np.linspace(0.12, arm_scale, 30), np.full(30, 0.83),
                                np.zeros(30)], axis=1),
                      np.stack([np.linspace(-arm_scale, -0.12, 30), np.full(30, 0.83),
                                np.zeros(30)], axis=1)])
    verts = np.vstack([legs, torso, head, arms]) * scale
    weights = np.zeros((len(verts), 24))
    n1, n2, n3 = len(legs), len(torso), len(head)
    weights[:n1, 1] = 1
    weights[n1:n1 + n2, 3] = 1
    weights[n1 + n2:n1 + n2 + n3, 15] = 1
    weights[n1 + n2 + n3:, 18] = 1
    return verts, weights


def prop_measure_scale_invariant(meas):
    v1, w = _synthetic_body()
    v2, _ = _synthetic_body(scale=2.0)
    a = meas.measure(v1, weights=w)
    b = meas.measure(v2, weights=w)
    return max(abs(a[k] - b[k]) for k in meas.FUNCTIONAL_NAMES) < 1e-4


# (module, anchor, replacement, property, description)
MUTATIONS = [
    ("calibration", "if fdr_hat + np.sqrt(np.log(1.0 / delta) / (2.0 * k)) <= alpha:",
     "if True:", prop_fdr_controls_false_discovery, "FDR gate accepts everything"),
    ("metrics", "keep = ~((cam == q_cams[i]) & (pid == q_pids[i]))",
     "keep = np.ones_like(pid, dtype=bool)", prop_same_camera_excluded,
     "same-camera matches no longer excluded"),
    ("calibration",
     "    coverage, risk = risk_coverage_curve(score, error)\n    return float(_trapz(risk, coverage))",
     "    return 0.0", prop_aurc_orders_by_confidence, "AURC constant"),
    ("wasserstein", "- 2.0 * trace_term)", "+ 2.0 * trace_term)",
     prop_w2_zero_at_identity, "W2 trace term sign flipped"),
    ("measure", "        \"shoulder_breadth\": shoulder / height,",
     "        \"shoulder_breadth\": shoulder,", prop_measure_scale_invariant,
     "shoulder breadth not normalised by height"),
    ("censored", "log_sf = torch.special.log_ndtr(z_cen)",
     "log_sf = torch.special.log_ndtr(-z_cen)", prop_tobit_penalises_exceeding_bound,
     "Tobit survival term sign flipped"),
]


def main() -> None:
    failures = []
    has_torch = importlib.util.find_spec("torch") is not None

    for module, anchor, replacement, prop, desc in MUTATIONS:
        needs_torch = module in ("wasserstein", "censored")
        if needs_torch and not has_torch:
            print(f"  skip {desc} (no torch)")
            continue

        pristine = load_pristine(module)
        try:
            ok_clean = prop(pristine)
        except Exception as exc:  # noqa: BLE001
            ok_clean = f"raised {type(exc).__name__}"

        mutated = load_mutated(module, anchor, replacement, "mut")
        try:
            ok_mut = prop(mutated)
        except Exception as exc:  # noqa: BLE001
            ok_mut = False

        detected = (ok_clean is True) and (ok_mut is False)
        print(f"  {'ok  ' if detected else 'FAIL'} {desc}: clean={ok_clean} mutated={ok_mut}")
        if not detected:
            failures.append(desc)

    print()
    if failures:
        print(f"{len(failures)} undetected mutation(s): {failures}")
        raise SystemExit(1)
    print("all mutations were detected: the gates are real")


if __name__ == "__main__":
    main()
