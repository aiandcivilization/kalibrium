"""Standard affine scalers: Z-score, Robust (IQR/MAD), and Min-Max."""

from __future__ import annotations

from typing import Literal, override

import numpy as np

from kalibrium.transforms._base import (
    MAD_SCALE_NORMAL,
    BaseScaler,
    get_transform_kernels,
    safe_scale,
)


class _AffineScalerBase(BaseScaler):
    """Shared Numba-accelerated affine forward/inverse mechanics."""

    def __init__(self, *, eps: float = 1e-12) -> None:
        super().__init__()
        self.eps = float(eps)
        self.center_: np.ndarray = np.empty(0, dtype=np.float64)
        self.scale_: np.ndarray = np.empty(0, dtype=np.float64)

    @override
    def _transform_matrix(self, mat: np.ndarray) -> np.ndarray:
        kernels = get_transform_kernels()
        if kernels is not None:
            return np.asarray(
                kernels["affine_forward_nb"](
                    np.ascontiguousarray(mat, dtype=np.float64),
                    self.center_,
                    self.scale_,
                ),
                dtype=np.float64,
            )
        return (mat - self.center_) / self.scale_

    @override
    def _inverse_matrix(self, mat: np.ndarray) -> np.ndarray:
        kernels = get_transform_kernels()
        if kernels is not None:
            return np.asarray(
                kernels["affine_inverse_nb"](
                    np.ascontiguousarray(mat, dtype=np.float64),
                    self.center_,
                    self.scale_,
                ),
                dtype=np.float64,
            )
        return mat * self.scale_ + self.center_


class StandardScaler(_AffineScalerBase):
    """Zero-mean, unit-variance standardization fitted strictly on training rows."""

    def __init__(
        self,
        *,
        with_mean: bool = True,
        with_std: bool = True,
        ddof: int = 0,
        eps: float = 1e-12,
    ) -> None:
        super().__init__(eps=eps)
        self.with_mean = with_mean
        self.with_std = with_std
        self.ddof = int(ddof)

    @override
    def _fit_matrix(self, mat: np.ndarray) -> None:
        d = mat.shape[1]
        center = np.zeros(d, dtype=np.float64)
        scale = np.ones(d, dtype=np.float64)
        for j in range(d):
            col = mat[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                continue
            if self.with_mean:
                center[j] = float(np.mean(finite))
            if self.with_std and finite.size > self.ddof:
                scale[j] = float(np.std(finite, ddof=self.ddof))
        self.center_ = center
        self.scale_ = safe_scale(scale, self.eps)


class RobustScaler(_AffineScalerBase):
    """Heavy-tail-resistant scaler using median and IQR or scaled MAD."""

    def __init__(
        self,
        *,
        strategy: Literal["iqr", "mad"] = "mad",
        quantile_range: tuple[float, float] = (25.0, 75.0),
        with_centering: bool = True,
        with_scaling: bool = True,
        eps: float = 1e-12,
    ) -> None:
        if strategy not in ("iqr", "mad"):
            raise ValueError(f"Unknown RobustScaler strategy: {strategy!r}")
        super().__init__(eps=eps)
        self.strategy = strategy
        self.quantile_range = quantile_range
        self.with_centering = with_centering
        self.with_scaling = with_scaling

    @override
    def _fit_matrix(self, mat: np.ndarray) -> None:
        d = mat.shape[1]
        center = np.zeros(d, dtype=np.float64)
        scale = np.ones(d, dtype=np.float64)
        q_lo, q_hi = self.quantile_range
        for j in range(d):
            col = mat[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                continue
            med = float(np.median(finite))
            if self.with_centering:
                center[j] = med
            if self.with_scaling:
                if self.strategy == "mad":
                    mad = float(np.median(np.abs(finite - med)))
                    scale[j] = mad * MAD_SCALE_NORMAL
                else:
                    lo, hi = np.percentile(finite, [q_lo, q_hi])
                    scale[j] = float(hi - lo)
        self.center_ = center
        self.scale_ = safe_scale(scale, self.eps)


class MinMaxScaler(_AffineScalerBase):
    """Linear range normalization mapping ``[data_min, data_max]`` to ``feature_range``."""

    def __init__(
        self,
        *,
        feature_range: tuple[float, float] = (0.0, 1.0),
        clip: bool = False,
        eps: float = 1e-12,
    ) -> None:
        lo, hi = feature_range
        if hi <= lo:
            raise ValueError(f"feature_range must satisfy max > min, got {feature_range!r}")
        super().__init__(eps=eps)
        self.feature_range = (float(lo), float(hi))
        self.clip = clip
        self.data_min_: np.ndarray = np.empty(0, dtype=np.float64)
        self.data_max_: np.ndarray = np.empty(0, dtype=np.float64)

    @override
    def _fit_matrix(self, mat: np.ndarray) -> None:
        d = mat.shape[1]
        lo_t, hi_t = self.feature_range
        span_t = hi_t - lo_t
        data_min = np.zeros(d, dtype=np.float64)
        data_max = np.ones(d, dtype=np.float64)
        for j in range(d):
            col = mat[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                continue
            data_min[j] = float(np.min(finite))
            data_max[j] = float(np.max(finite))
        raw_span = safe_scale(data_max - data_min, self.eps)
        self.data_min_ = data_min
        self.data_max_ = data_max
        # Reuse affine (x - center) / scale so target range [lo_t, hi_t] matches exactly.
        self.scale_ = raw_span / span_t
        self.center_ = data_min - lo_t * self.scale_

    @override
    def _transform_matrix(self, mat: np.ndarray) -> np.ndarray:
        out = super()._transform_matrix(mat)
        if self.clip:
            lo_t, hi_t = self.feature_range
            out = np.clip(out, lo_t, hi_t)
        return out
