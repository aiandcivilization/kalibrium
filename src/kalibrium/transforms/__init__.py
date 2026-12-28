"""Leak-free, Numba-accelerated feature & target transforms for tabular and time-series ML.

Covers classic scalers (``StandardScaler``, ``RobustScaler``, ``MinMaxScaler``),
non-linear variance/skew transforms (``Log1pScaler``, ``SignedLog1pScaler``,
``ArcsinhScaler``, ``PowerScaler``), causal streaming normalizers
(``CausalWindowNormalizer``, arXiv:2606.09954), and non-linear reversible
Johnson ``S_U`` normalization (``JohnsonSUScaler``, NoRIN arXiv:2605.10823).
"""

from kalibrium.transforms._base import BaseScaler, transform_backend
from kalibrium.transforms.causal import CausalNormState, CausalWindowNormalizer
from kalibrium.transforms.johnson import JohnsonSUScaler, fit_jsu_shape_slifker_shapiro
from kalibrium.transforms.nonlinear import (
    ArcsinhScaler,
    Log1pScaler,
    PowerScaler,
    SignedLog1pScaler,
)
from kalibrium.transforms.pipeline import TransformPipeline
from kalibrium.transforms.standard import MinMaxScaler, RobustScaler, StandardScaler

__all__ = [
    "ArcsinhScaler",
    "BaseScaler",
    "CausalNormState",
    "CausalWindowNormalizer",
    "JohnsonSUScaler",
    "Log1pScaler",
    "MinMaxScaler",
    "PowerScaler",
    "RobustScaler",
    "SignedLog1pScaler",
    "StandardScaler",
    "TransformPipeline",
    "fit_jsu_shape_slifker_shapiro",
    "transform_backend",
]
