"""Cache frozen-teacher outputs (SMPL beta + visibility/azimuth meta) for a split.

The teacher is intentionally outside this repository: any SMPL-based HMR model
that exposes shape parameters works, and the paper reports results for three
teachers (HMR, implicit-surface reconstruction, 3DInvarReID encoder).  What we
standardise here is the *cache format*, so that switching teacher is a config
change rather than a code change.

Output npz, one row per image, aligned with the index built by build_index.py:
    beta  [N, 10]   SMPL shape
    meta  [N, 4]    visible-area ratio, azimuth (sin), garment-tightness score, occlusion score
    pid, cam, cloth [N]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_teacher(name: str, checkpoint: str | None = None, device: str = "cuda:0"):
    """Return a callable image-path -> (beta[10], meta[4]).

    The adapter is explicit on purpose: the frozen teacher is part of the
    experimental protocol, not of the contribution.
    """
    if name in ("hmr2_4dh", "4dh", "smpl_hmr_frozen"):
        from teacher_4dh import build

        if checkpoint is None:
            raise SystemExit("--checkpoint is required for the 4D-Humans teacher")
        return build(name, checkpoint=checkpoint, device=device)

    raise NotImplementedError(f"teacher {name!r} not wired")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="json produced by tools/build_index.py")
    ap.add_argument("--teacher", default="smpl_hmr_frozen")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    samples = json.loads(Path(args.index).read_text())
    teacher = load_teacher(args.teacher, checkpoint=args.checkpoint, device=args.device)

    betas, metas = [], []
    for s in samples:
        beta, meta = teacher(s["path"])
        betas.append(np.asarray(beta, dtype=np.float32).reshape(10))
        metas.append(np.asarray(meta, dtype=np.float32).reshape(4))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        beta=np.stack(betas),
        meta=np.stack(metas),
        pid=np.array([s["pid"] for s in samples]),
        cam=np.array([s["cam"] for s in samples]),
        cloth=np.array([s["cloth"] for s in samples]),
    )
    print(f"wrote {out} ({len(samples)} images)")


if __name__ == "__main__":
    main()
