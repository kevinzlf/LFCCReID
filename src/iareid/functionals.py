"""Anthropometric functionals of a SMPL(-X) mesh.

We do not match on SMPL shape coefficients.  Instead we regress a small set of
interpretable measurements from the mesh vertices with *fixed* linear maps, so
that the geometric branch carries no extra identity supervision and no extra
capacity.  The maps are fit once on a synthetic corpus (see
``scripts/fit_functionals.py``) and then frozen.

Functional j is defined as

    g_j(s) = a_j^T vec(V(s)) + b_j

with V the rest-pose vertices of the body, i.e. shape-dependent but
pose-independent.  Callers are responsible for passing rest-pose vertices.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

# 12 identity-relevant measurements.  Girth-type entries are the ones for which
# loose clothing produces a one-sided constraint (see ``intervals.py``).
FUNCTIONAL_NAMES = (
    "shoulder_breadth",
    "chest_girth",
    "waist_girth",
    "hip_breadth",
    "torso_length",
    "upper_arm_length",
    "forearm_length",
    "thigh_length",
    "shank_length",
    "arm_span_ratio",
    "head_to_height_ratio",
    "leg_to_torso_ratio",
)

GIRTH_INDICES = (1, 2)  # chest, waist: physically one-sided under clothing


class AnthropometricFunctionals(nn.Module):
    """Fixed linear map from mesh vertices to anthropometric functionals."""

    def __init__(self, num_vertices: int = 6890, num_functionals: int = 12):
        super().__init__()
        self.num_vertices = num_vertices
        self.num_functionals = num_functionals
        # Registered as buffers so they move with .to(device) but never train.
        self.register_buffer("weight", torch.zeros(num_functionals, num_vertices * 3))
        self.register_buffer("bias", torch.zeros(num_functionals))
        self.register_buffer("scale", torch.ones(num_functionals))
        self.register_buffer("fitted", torch.zeros(1, dtype=torch.bool))

    @classmethod
    def from_numpy(cls, weight, bias, scale=None, num_vertices: int = 6890):
        num_functionals = weight.shape[0]
        obj = cls(num_vertices=num_vertices, num_functionals=num_functionals)
        obj.weight.copy_(torch.as_tensor(weight, dtype=torch.float32))
        obj.bias.copy_(torch.as_tensor(bias, dtype=torch.float32))
        if scale is not None:
            obj.scale.copy_(torch.as_tensor(scale, dtype=torch.float32))
        obj.fitted.fill_(True)
        return obj

    def forward(self, vertices: torch.Tensor) -> torch.Tensor:
        """vertices: [B, V, 3] rest-pose mesh -> functionals [B, G] (normalised)."""
        if vertices.dim() != 3 or vertices.shape[-1] != 3:
            raise ValueError("expected vertices of shape [B, V, 3]")
        flat = vertices.reshape(vertices.shape[0], -1)
        if flat.shape[1] != self.weight.shape[1]:
            raise ValueError(
                f"vertex count mismatch: got {flat.shape[1] // 3} vertices, "
                f"regressor expects {self.num_vertices}"
            )
        raw = flat @ self.weight.t() + self.bias
        return raw / self.scale

    def denormalise(self, g: torch.Tensor) -> torch.Tensor:
        return g * self.scale

    def save(self, path: str) -> None:
        torch.save(
            {
                "weight": self.weight.cpu(),
                "bias": self.bias.cpu(),
                "scale": self.scale.cpu(),
                "num_vertices": self.num_vertices,
            },
            path,
        )
