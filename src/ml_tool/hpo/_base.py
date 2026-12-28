"""Shared types, optional Numba/SciPy bindings, and constants for HPO."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar, cast

import numpy as np
from numpy.typing import NDArray

ScaleKind = Literal["linear", "log", "int"]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
_F = TypeVar("_F", bound=Callable[..., Any])

try:
    from numba import njit as _numba_njit  # type: ignore[import-untyped]

    HAS_NUMBA = True
except ImportError:  # pragma: no cover - optional in slim lab venvs
    _numba_njit = None
    HAS_NUMBA = False

try:
    from scipy import special as _scipy_special  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional in slim lab venvs
    _scipy_special = None


def _njit_opt(fn: _F) -> _F:
    if _numba_njit is not None:
        return cast(_F, _numba_njit(cache=True, fastmath=False)(fn))
    return fn


# ---------------------------------------------------------------------------
# Numba-compiled mathematical & MACE acquisition primitives
# ---------------------------------------------------------------------------

_SQRT2 = math.sqrt(2.0)
_SQRT_PI = math.sqrt(math.pi)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_HALF_LOG_PI_2 = 0.5 * math.log(math.pi / 2.0)

__all__ = [
    "Any",
    "Callable",
    "FloatArray",
    "HAS_NUMBA",
    "IntArray",
    "Literal",
    "Mapping",
    "NDArray",
    "ScaleKind",
    "Sequence",
    "TypeVar",
    "_F",
    "_HALF_LOG_2PI",
    "_HALF_LOG_PI_2",
    "_SQRT2",
    "_SQRT_PI",
    "_njit_opt",
    "_numba_njit",
    "_scipy_special",
    "cast",
    "dataclass",
    "math",
    "np",
]
