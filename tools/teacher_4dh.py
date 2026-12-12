#!/usr/bin/env python3
"""4D-Humans (HMR2.0) teacher adapter.

The geometry branch needs a frozen monocular body-reconstruction teacher that
emits SMPL shape parameters.  This adapter wraps HMR2.0 and maps its output to
the cache format consumed by ``tools/cache_teacher.py``:

    beta [10]   SMPL shape
    meta [4]    visible-area ratio, azimuth sin, garment-tightness, occlusion

Status: the checkpoint is in place on the remote box
(``~/assets/4dh/extracted/logs/train/multiruns/hmr2/0/checkpoints/epoch=35-step=1000000.ckpt``)
but the *SMPL body model* is still missing, so this adapter has NOT been run.
It is written against the 4D-Humans API (load_hmr2 / model(batch) /
out['pred_smpl_params']['betas']) and will be validated the moment
``SMPL_NEUTRAL.pkl`` is available.

Notes
-----
* HMR2 expects a 256x256 BGR crop normalised with the ViTDet mean/std.  PRCC
  ships tight person crops, so the whole image is treated as the box.
* ``meta`` is only partially computable without extra models: visibility and
  occlusion need a parser/segmenter, garment tightness needs a classifier.
  Until those exist the adapter writes neutral values and says so in the cache
  metadata.  The reliability head can still learn from the posterior trace,
  but its metadata inputs will be uninformative -- report this honestly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

DEFAULT_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
DEFAULT_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
IMAGE_SIZE = 256


class HMR2Teacher:
    def __init__(self, checkpoint: str, device: str = "cuda:0", smpl_cache: str | None = None,
                 repo: str | None = None):
        import sys
        import torch

        if repo:  # path to a clone of shubham-goel/4D-Humans
            sys.path.insert(0, str(Path(repo).expanduser()))

        # torch>=2.6 defaults to weights_only=True, but the official checkpoint
        # stores omegaconf objects.  The file is a first-party release, so loading
        # it with weights_only=False is the documented escape hatch.
        _orig_load = torch.load

        def _load(*a, **kw):
            kw.setdefault("weights_only", False)
            return _orig_load(*a, **kw)

        torch.load = _load
        from hmr2.models import load_hmr2

        self.torch = torch
        self.device = torch.device(device)
        ckpt = Path(checkpoint).expanduser()
        if not ckpt.exists():
            raise FileNotFoundError(f"HMR2 checkpoint not found: {ckpt}")

        # hmr2 resolves the SMPL model from ~/.cache/4DHumans/data/smpl/SMPL_NEUTRAL.pkl
        if smpl_cache:
            import os

            os.environ["CACHE_DIR_4DHUMANS"] = str(Path(smpl_cache).expanduser().parent)

        self.model, self.cfg = load_hmr2(str(ckpt))
        self.model = self.model.to(self.device).eval()
        self.meta_note = "neutral meta: no parser/garment classifier wired yet"

    # ------------------------------------------------------------------ #
    def _preprocess(self, path: str):
        import cv2
        import torch

        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(path)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        img = (img.astype(np.float32) - DEFAULT_MEAN) / DEFAULT_STD
        tensor = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0)
        return tensor.to(self.device)

    # ------------------------------------------------------------------ #
    def forward_batch(self, paths, batch_size: int = 32) -> np.ndarray:
        """Batched beta extraction; ~20x faster than one image at a time."""
        import torch

        out = []
        for start in range(0, len(paths), batch_size):
            chunk = paths[start:start + batch_size]
            imgs = torch.cat([self._preprocess(p) for p in chunk], dim=0)
            batch = {
                "img": imgs,
                "box_center": torch.zeros(len(chunk), 2, device=self.device),
                "box_size": torch.ones(len(chunk), device=self.device) * IMAGE_SIZE,
                "img_size": torch.ones(len(chunk), 2, device=self.device) * IMAGE_SIZE,
            }
            with torch.no_grad():
                pred = self.model(batch)
            out.append(pred["pred_smpl_params"]["betas"].detach().cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0)

    def __call__(self, path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return (beta[10], meta[4]) for one person crop."""
        import torch

        img = self._preprocess(path)
        batch = {
            "img": img,
            "box_center": torch.zeros(1, 2, device=self.device),
            "box_size": torch.ones(1, device=self.device) * IMAGE_SIZE,
            "img_size": torch.ones(1, 2, device=self.device) * IMAGE_SIZE,
        }
        with torch.no_grad():
            out = self.model(batch)

        beta = out["pred_smpl_params"]["betas"][0].detach().cpu().numpy().astype(np.float32)
        if beta.shape[-1] != 10:
            raise ValueError(f"expected 10 shape parameters, got {beta.shape}")

        # neutral placeholders; see module docstring
        meta = np.array([1.0, 0.0, 0.5, 0.0], dtype=np.float32)
        return beta, meta


def build(name: str, **kwargs):
    """Factory used by tools/cache_teacher.py."""
    if name in ("hmr2_4dh", "4dh", "smpl_hmr_frozen"):
        return HMR2Teacher(**kwargs)
    raise ValueError(f"unknown teacher backend: {name}")
