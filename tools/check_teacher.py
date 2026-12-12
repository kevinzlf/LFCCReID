#!/usr/bin/env python3
"""Verify that the assets the geometry branch needs are actually present.

Run this before a long training job: a missing SMPL file otherwise surfaces as a
cryptic pickle or shape error twenty minutes into the run.

    python tools/check_teacher.py --smpl ~/assets/smpl/SMPL_NEUTRAL.pkl \
        --hmr ~/assets/ckpt/4d_humans.pt
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path


def check_smpl(path: Path) -> bool:
    if not path.exists():
        print(f"[FAIL] SMPL model not found: {path}")
        print("       Download from https://smpl.is.tue.mpg.de/ (registration required).")
        return False
    try:
        with open(path, "rb") as f:
            data = pickle.load(f, encoding="latin1")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] cannot unpickle {path}: {exc}")
        return False

    keys = set(data) if isinstance(data, dict) else set()
    expected = {"v_template", "shapedirs", "J_regressor", "weights", "posedirs"}
    missing = expected - keys
    if missing:
        print(f"[FAIL] SMPL dict missing keys: {sorted(missing)}")
        return False
    shapedirs = data["shapedirs"]
    print(f"[OK]   SMPL: v_template {data['v_template'].shape}, shapedirs {shapedirs.shape}")
    if getattr(shapedirs, "shape", (0, 0, 0))[2] < 10:
        print("[WARN] fewer than 10 shape components; the paper assumes 10.")
    return True


def check_hmr(path: Path) -> bool:
    if not path.exists():
        print(f"[FAIL] HMR checkpoint not found: {path}")
        print("       Any checkpoint exposing SMPL betas works; see docs/teacher_setup.md.")
        return False
    size_mb = path.stat().st_size / 1e6
    print(f"[OK]   HMR checkpoint: {path} ({size_mb:.0f} MB)")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smpl", required=True)
    ap.add_argument("--hmr", default=None)
    args = ap.parse_args()

    ok = check_smpl(Path(args.smpl).expanduser())
    if args.hmr:
        ok = check_hmr(Path(args.hmr).expanduser()) and ok

    try:
        import torch  # noqa: F401
        print("[OK]   torch importable")
    except ImportError:
        print("[WARN] torch not importable in this interpreter")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
