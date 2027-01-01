"""Vendored pure-NumPy Conformal Seasonal Pools (CSP, CSP+, CSP-Ultra).

Original project: csp-forecaster (MIT License, Copyright (c) 2026 Valery Manokhin).
The optional ``statsforecast`` adapter (``nixtla.py``) is intentionally omitted.
"""

from ._adapters import CSPAutoACF, PredictionInterval
from ._fast_quantiles import RollingQuantile
from .core import (
    DEFAULT_QUANTILE_LEVELS,
    ConformalSeasonalPool,
    PredictionResult,
    seasonal_candidates,
)
from .forecaster import CSP, CSPForecaster, CSPPlus, CSPUltra

__all__ = [
    "ConformalSeasonalPool",
    "PredictionResult",
    "PredictionInterval",
    "CSPAutoACF",
    "RollingQuantile",
    "DEFAULT_QUANTILE_LEVELS",
    "CSPForecaster",
    "CSP",
    "CSPPlus",
    "CSPUltra",
    "seasonal_candidates",
    "__version__",
]
__version__ = "1.2.0"
