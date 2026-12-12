"""SMPL shape forward pass without a rendering stack.

The paper's geometric evidence is a function of the *rest-pose* body, so we never
need linear blend skinning or a renderer: the shape displacement alone gives

    V(beta) = v_template + sum_i beta_i * shapedirs[:, :, i]

which is what the anthropometric functionals are defined on.  Keeping this
minimal matters for two reasons: it removes the dependency on the full HMR
runtime when only shape is needed, and it makes the mapping from a teacher's
beta to the geometry we match on auditable in one screen of code.

The official SMPL pickles store chumpy objects; ``_to_numpy`` converts them
lazily so the module works whether or not chumpy is importable.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np

NUM_VERTS = 6890
NUM_BETAS = 10


def _to_numpy(value):
    """chumpy arrays expose ``.r``; plain arrays/objects pass through."""
    if hasattr(value, "r"):
        return np.asarray(value.r, dtype=np.float64)
    return np.asarray(value, dtype=np.float64)


class SMPLShape:
    def __init__(self, model_path: str, num_betas: int = NUM_BETAS):
        path = Path(model_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"SMPL model not found: {path}")
        with open(path, "rb") as f:
            model = pickle.load(f, encoding="latin1")

        self.v_template = _to_numpy(model["v_template"])          # [V, 3]
        shapedirs = _to_numpy(model["shapedirs"])                 # [V, 3, 300]
        self.faces = _to_numpy(model.get("f", np.zeros((0, 3)))).astype(np.int64)
        # skinning weights give a cheap body-part labelling: the dominant joint
        # of a vertex tells us whether it belongs to an arm, the torso or a leg
        self.weights = _to_numpy(model["weights"]) if "weights" in model else None

        if self.v_template.shape[0] != NUM_VERTS:
            raise ValueError(f"expected {NUM_VERTS} vertices, got {self.v_template.shape[0]}")
        if shapedirs.ndim != 3 or shapedirs.shape[0] != NUM_VERTS:
            raise ValueError(f"unexpected shapedirs shape: {shapedirs.shape}")

        self.num_betas = int(min(num_betas, shapedirs.shape[2]))
        self.shapedirs = shapedirs[:, :, : self.num_betas]        # [V, 3, B]

    # ------------------------------------------------------------------ #
    def vertices(self, beta: np.ndarray) -> np.ndarray:
        """Rest-pose vertices for a shape vector of length <= num_betas."""
        beta = np.asarray(beta, dtype=np.float64).reshape(-1)
        if beta.size > self.num_betas:
            beta = beta[: self.num_betas]
        padded = np.zeros(self.num_betas)
        padded[: beta.size] = beta
        return self.v_template + self.shapedirs @ padded          # [V, 3]

    def vertices_batch(self, betas: np.ndarray) -> np.ndarray:
        betas = np.atleast_2d(np.asarray(betas, dtype=np.float64))[:, : self.num_betas]
        if betas.shape[1] < self.num_betas:
            pad = np.zeros((betas.shape[0], self.num_betas - betas.shape[1]))
            betas = np.concatenate([betas, pad], axis=1)
        # [V,3,B] x [B,N] -> [V,3,N]
        return self.v_template[..., None] + self.shapedirs @ betas.T

    # ------------------------------------------------------------------ #
    def height(self, beta: np.ndarray) -> float:
        """Scale-normalised stature proxy (y extent of the rest mesh)."""
        v = self.vertices(beta)
        return float(v[:, 1].max() - v[:, 1].min())

    def functionals(self, beta: np.ndarray, weight: np.ndarray, bias: np.ndarray,
                    scale: Optional[np.ndarray] = None) -> np.ndarray:
        """Apply a frozen linear functional regressor to the rest mesh.

        ``weight`` is [G, V*3] and ``bias`` is [G], matching
        ``iareid.functionals.AnthropometricFunctionals``.
        """
        v = self.vertices(beta).reshape(-1)
        g = weight @ v + bias
        if scale is not None:
            g = g / np.asarray(scale)
        return g
