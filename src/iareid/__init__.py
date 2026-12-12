"""IASG: Identifiability-Aware Selective Geometry for cloth-changing Re-ID.

The package is deliberately small: a frozen mesh teacher is provided externally,
and everything here is the uncertainty / admissibility machinery that is the
contribution of the paper.

Torch-dependent components are imported lazily so that the calibration and
metric code (numpy only) can be used on a machine without a GPU stack.
"""

from __future__ import annotations

import importlib
from typing import Dict, Tuple

_LAZY: Dict[str, Tuple[str, str]] = {
    # public name          (module, attribute)
    "AnthropometricFunctionals": ("functionals", "AnthropometricFunctionals"),
    "FUNCTIONAL_NAMES": ("functionals", "FUNCTIONAL_NAMES"),
    "LowRankGaussianHead": ("posterior", "LowRankGaussianHead"),
    "IntervalHead": ("intervals", "IntervalHead"),
    "ReliabilityHead": ("reliability", "ReliabilityHead"),
    "mahalanobis": ("fusion", "mahalanobis"),
    "fuse_distances": ("fusion", "fuse_distances"),
    "selective_mask": ("fusion", "selective_mask"),
    "picp": ("calibration", "picp"),
    "mean_interval_width": ("calibration", "mean_interval_width"),
    "ece_quantile": ("calibration", "ece_quantile"),
    "spearman_sigma_error": ("calibration", "spearman_sigma_error"),
    "aurc": ("calibration", "aurc"),
    "conformal_quantile": ("calibration", "conformal_quantile"),
}

__all__ = list(_LAZY) + ["__version__"]
__version__ = "0.1.0"


def __getattr__(name: str):
    if name in _LAZY:
        module_name, attr = _LAZY[name]
        module = importlib.import_module(f".{module_name}", __name__)
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))
