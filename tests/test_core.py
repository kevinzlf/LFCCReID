#!/usr/bin/env python3
"""Fast, dependency-light checks for the parts of IASG that are numpy-only.

Run with:  python3 tests/test_core.py
Torch-dependent checks are skipped automatically when torch is absent, so the
suite also runs on a laptop that only has numpy.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.calibration import (  # noqa: E402
    aurc,
    ause,
    conformal_quantile,
    isotonic_calibrate,
    picp,
    spearman_sigma_error,
)
from iareid.data import (  # noqa: E402
    discover_layout,
    index_ltcc,
    index_split,
    ltcc_protocol,
    split_same_different_clothes,
)
from iareid.eval import _geo_distance  # noqa: E402
from iareid.metrics import eval_distance_matrix, paired_bootstrap  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILS.append(name)


def test_calibration():
    print("calibration")
    check("picp full", abs(picp(np.array([0.0]), np.array([1.0]), np.array([0.5])) - 1.0) < 1e-9)
    check("picp miss", picp(np.array([0.0]), np.array([1.0]), np.array([2.0])) == 0.0)

    q = conformal_quantile(np.arange(1.0, 11.0), alpha=0.1)
    check("conformal quantile", abs(q - 10.0) < 1e-9, f"got {q}")

    sigma = np.arange(1.0, 11.0)
    err = 2.0 * sigma + np.random.default_rng(0).normal(0, 0.1, 10)
    rho = spearman_sigma_error(sigma, err)
    check("spearman monotone", rho > 0.95, f"rho={rho:.3f}")

    rng = np.random.default_rng(1)
    good_score = -np.abs(rng.normal(0, 1, 500))
    err = np.abs(rng.normal(0, 1, 500)) - good_score  # anti-correlated
    bad_score = rng.normal(0, 1, 500)
    a_good, a_bad = aurc(good_score, err), aurc(bad_score, err)
    check("aurc ordering", a_good < a_bad, f"{a_good:.3f} vs {a_bad:.3f}")
    check("ause bounded", 0.0 <= ause(good_score, err) <= 1.5)

    iso = isotonic_calibrate(np.linspace(0, 1, 200), np.linspace(1, 0, 200), tolerance=0.5)
    check("isotonic monotone", np.all(np.diff(iso["probs"]) >= -1e-9))


def test_metrics():
    print("metrics")
    # q0 -> g0 (dist 0.1), q1 -> g1, q2 -> g2
    dist = np.array(
        [
            [0.1, 2.0, 3.0],
            [2.0, 0.2, 3.0],
            [3.0, 2.0, 0.3],
        ]
    )
    q_pid = np.array([0, 1, 2])
    g_pid = np.array([0, 1, 2])
    q_cam = np.array([1, 1, 1])
    g_cam = np.array([2, 2, 2])
    cmc, mAP = eval_distance_matrix(dist, q_pid, g_pid, q_cam, g_cam)
    check("perfect rank-1", abs(cmc[0] - 1.0) < 1e-9, f"r1={cmc[0]}")
    check("perfect mAP", abs(mAP - 1.0) < 1e-9, f"mAP={mAP}")

    junk = np.array([[0.1, 2.0], [2.0, 0.2]])
    cmc2, mAP2 = eval_distance_matrix(
        junk, np.array([0, 1]), np.array([0, 1]), np.array([1, 1]), np.array([1, 1])
    )
    check("same-camera junk excluded", abs(cmc2[0] - 0.0) < 1e-9, f"r1={cmc2[0]}")

    delta, p = paired_bootstrap(np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.0]), 200)
    check("bootstrap delta", abs(delta - 1.0) < 1e-9 and p < 0.02, f"delta={delta}, p={p}")


def test_geometry_distance():
    print("geometry")
    mu_q = np.array([[0.0, 0.0]])
    mu_g = np.array([[1.0, 0.0], [0.0, 2.0]])
    I = np.eye(2)[None]
    d = _geo_distance(mu_q, I, mu_g, I, lam=0.0)
    # The pair covariance is Sigma_q + Sigma_g = 2I, so d = ||diff||^2 / 2.
    check("mahalanobis with summed covariance", np.allclose(d, [[0.5, 2.0]]), str(d))

    S = np.stack([np.eye(2) * 4.0])
    d2 = _geo_distance(mu_q, S, mu_g, S, lam=0.0)
    check("covariance shrinks distance", np.allclose(d2, [[1.0 / 8.0, 4.0 / 8.0]]), str(d2))


def test_data_indexing():
    print("data")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for split, n in (("train", 3), ("test", 2)):
            d = root / split / "001"
            d.mkdir(parents=True)
            for i in range(n):
                (d / f"001_0{1 + (i % 2)}_0{1 + i % 3}_{i:03d}_01.jpg").write_bytes(b"")
        samples, report = index_split(str(root), "test", preset="prcc", verbose=False)
        check("parsed test images", report["parsed"] == 2 and report["unparsed"] == 0, str(report))
        check("identity count", report["identities"] == 1)
        sc, cc = split_same_different_clothes(samples)
        check("sc/cc split covers all", len(sc) + len(cc) == len(samples))


def test_ltcc_indexing():
    print("ltcc")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # layout A: identity as a directory level
        for pid in ("001", "002"):
            d = root / "test" / pid
            d.mkdir(parents=True)
            for i in range(3):
                (d / f"{pid}_{1 + i % 2}_0{1 + i % 3}_0001.jpg").write_bytes(b"")
        samples, report = index_ltcc(str(root), "test", verbose=False)
        check("pid-dir layout parses", report["images"] == 6 and report["identities"] == 2, str(report))
        proto = ltcc_protocol(samples)
        check("ltcc protocol partitions", len(proto["all"]) == 6)

        # layout B: flat directory, pid in the filename
        flat = Path(tmp) / "flat"
        (flat / "test").mkdir(parents=True)
        for pid in ("001", "002", "003"):
            for i in range(2):
                (flat / "test" / f"{pid}_01_0{1 + i}_0001.jpg").write_bytes(b"")
        samples2, report2 = index_ltcc(str(flat), "test", field_order="pid_cam_cloth",
                                       verbose=False)
        check("flat layout parses", report2["images"] == 6 and report2["identities"] == 3, str(report2))

        layout = discover_layout(str(flat))
        check("discovery counts files", layout["files"] == 6, str(layout["files"]))


def test_torch_heads():
    print("torch heads")
    try:
        import torch
    except ImportError:
        print("  skip (torch not installed)")
        return
    from iareid.intervals import IntervalHead
    from iareid.posterior import LowRankGaussianHead

    torch.manual_seed(0)
    head = LowRankGaussianHead(in_dim=16, num_functionals=5, rank=2)
    out = head(torch.randn(4, 16))
    target = torch.randn(4, 5)
    nll = head.nll_loss(out, target)
    pin = head.pinball_loss(out, target)
    check("nll finite", torch.isfinite(nll).item(), str(nll))
    check("pinball finite", torch.isfinite(pin).item(), str(pin))

    iv = IntervalHead(16, 5)
    b = iv(torch.randn(4, 16), out["mu"])
    check("bounds ordered", bool((b["lower"] <= b["upper"]).all()))
    check("interval loss finite", torch.isfinite(iv.interval_loss(b, target)).item())


if __name__ == "__main__":
    test_calibration()
    test_metrics()
    test_geometry_distance()
    test_data_indexing()
    test_ltcc_indexing()
    test_torch_heads()
    print()
    if FAILS:
        print(f"{len(FAILS)} failure(s): {FAILS}")
        raise SystemExit(1)
    print("all checks passed")
