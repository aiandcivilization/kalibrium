"""Non-linear reversible Johnson S_U normalizer (NoRIN, arXiv:2605.10823).

Implements ``Z = eps + delta * arcsinh((X - lambda) / xi)`` with robust
``(lambda=median, xi=MAD)`` location/scale and closed-form Slifker-Shapiro
(1980) quantile initialization of ``(delta, eps)``. Decoupling shape selection
from gradient training prevents the degeneration collapse back to linear RevIN.
"""

from __future__ import annotations

import math
from typing import override

import numpy as np

from kalibrium.transforms._base import (
    MAD_SCALE_NORMAL,
    BaseScaler,
    get_transform_kernels,
    safe_scale,
)


def fit_jsu_shape_slifker_shapiro(
    values: np.ndarray,
    *,
    z_quantile: float = 0.524,
    min_delta: float = 0.5,
    max_delta: float = 20.0,
) -> tuple[float, float]:
    """Estimate Johnson ``S_U`` shape ``(delta, eps)`` via Slifker-Shapiro quantiles.

    Args:
        values: 1D sample array (finite values only are used).
        z_quantile: Symmetric normal quantile spacing (default ``0.524``).
        min_delta: Lower safety clip on tail-compression parameter ``delta``.
        max_delta: Upper clip on ``delta`` (larger values approach linear Z-score).

    Returns:
        ``(delta, eps)`` where ``delta > 0`` controls tailedness and ``eps`` skewness.
    """
    finite = np.asarray(values, dtype=np.float64).ravel()
    finite = finite[np.isfinite(finite)]
    if finite.size < 16:
        return (max_delta, 0.0)

    from scipy.stats import norm

    probs = norm.cdf(np.array([-3.0 * z_quantile, -z_quantile, z_quantile, 3.0 * z_quantile])) * 100.0
    x_m3, x_m1, x_p1, x_p3 = np.percentile(finite, probs)
    m = x_p3 - x_p1
    n_val = x_m1 - x_m3
    p = x_p1 - x_m1
    if m <= 0.0 or n_val <= 0.0 or p <= 0.0:
        return (max_delta, 0.0)

    mn_over_p2 = (m * n_val) / (p * p)
    # JSU region requires m * n / p^2 > 1.
    if mn_over_p2 <= 1.0 + 1e-6:
        return (max_delta, 0.0)

    # Slifker-Shapiro (1980) closed-form formulas.
    ratio_mn = 0.5 * (m / p + n_val / p)
    delta = (2.0 * z_quantile) / math.acosh(max(ratio_mn, 1.0 + 1e-9))
    delta = float(np.clip(delta, min_delta, max_delta))

    skew_arg = (n_val / p - m / p) / (2.0 * math.sqrt(max(mn_over_p2 - 1.0, 1e-12)))
    eps = float(delta * math.asinh(skew_arg))
    return (delta, eps)


class JohnsonSUScaler(BaseScaler):
    """Backbone-adaptive non-linear reversible Johnson ``S_U`` scaler (NoRIN).

    Accepts an optional ``shape_override=(delta, eps)`` tuple so an outer HPO
    loop (e.g. ``kalibrium.training.hpo.HEBOOptimizer``) can tune shape parameters
    against validation loss without gradient degeneration.
    """

    def __init__(
        self,
        *,
        z_quantile: float = 0.524,
        robust: bool = True,
        min_delta: float = 0.5,
        max_delta: float = 20.0,
        shape_override: tuple[float, float] | None = None,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.z_quantile = float(z_quantile)
        self.robust = robust
        self.min_delta = float(min_delta)
        self.max_delta = float(max_delta)
        self.shape_override = shape_override
        self.eps_tol = float(eps)
        self.loc_: np.ndarray = np.empty(0, dtype=np.float64)
        self.scale_: np.ndarray = np.empty(0, dtype=np.float64)
        self.delta_: np.ndarray = np.empty(0, dtype=np.float64)
        self.eps_: np.ndarray = np.empty(0, dtype=np.float64)

    @override
    def _fit_matrix(self, mat: np.ndarray) -> None:
        d = mat.shape[1]
        locs = np.zeros(d, dtype=np.float64)
        scales = np.ones(d, dtype=np.float64)
        deltas = np.full(d, self.max_delta, dtype=np.float64)
        epsilons = np.zeros(d, dtype=np.float64)

        for j in range(d):
            col = mat[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                continue
            if self.robust:
                med = float(np.median(finite))
                locs[j] = med
                scales[j] = float(np.median(np.abs(finite - med))) * MAD_SCALE_NORMAL
            else:
                locs[j] = float(np.mean(finite))
                scales[j] = float(np.std(finite))

            if self.shape_override is not None:
                deltas[j] = max(float(self.shape_override[0]), self.min_delta)
                epsilons[j] = float(self.shape_override[1])
            else:
                delta_j, eps_j = fit_jsu_shape_slifker_shapiro(
                    finite,
                    z_quantile=self.z_quantile,
                    min_delta=self.min_delta,
                    max_delta=self.max_delta,
                )
                deltas[j] = delta_j
                epsilons[j] = eps_j

        self.loc_ = locs
        self.scale_ = safe_scale(scales, self.eps_tol)
        self.delta_ = deltas
        self.eps_ = epsilons

    @override
    def _transform_matrix(self, mat: np.ndarray) -> np.ndarray:
        kernels = get_transform_kernels()
        if kernels is not None:
            return np.asarray(
                kernels["jsu_forward_nb"](
                    np.ascontiguousarray(mat, dtype=np.float64),
                    self.loc_,
                    self.scale_,
                    self.delta_,
                    self.eps_,
                ),
                dtype=np.float64,
            )
        return np.where(
            np.isfinite(mat),
            self.eps_ + self.delta_ * np.arcsinh((mat - self.loc_) / self.scale_),
            np.nan,
        )

    @override
    def _inverse_matrix(self, mat: np.ndarray) -> np.ndarray:
        kernels = get_transform_kernels()
        if kernels is not None:
            return np.asarray(
                kernels["jsu_inverse_nb"](
                    np.ascontiguousarray(mat, dtype=np.float64),
                    self.loc_,
                    self.scale_,
                    self.delta_,
                    self.eps_,
                ),
                dtype=np.float64,
            )
        return np.where(
            np.isfinite(mat),
            self.loc_ + self.scale_ * np.sinh((mat - self.eps_) / self.delta_),
            np.nan,
        )
