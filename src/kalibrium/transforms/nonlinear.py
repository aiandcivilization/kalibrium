"""Monotone non-linear variance/skew transforms: log1p, signed log1p, arcsinh, power."""

from __future__ import annotations

from typing import Literal, override

import numpy as np
from scipy import special, stats

from kalibrium.transforms._base import MAD_SCALE_NORMAL, BaseScaler, safe_scale


class Log1pScaler(BaseScaler):
    """Safe ``log1p(clip(x + shift, clip_min))`` transform with exact ``expm1`` inverse."""

    def __init__(self, *, shift: float = 0.0, clip_min: float = 0.0) -> None:
        super().__init__()
        self.shift = float(shift)
        self.clip_min = float(clip_min)

    @override
    def _fit_matrix(self, mat: np.ndarray) -> None:
        del mat  # stateless transform

    @override
    def _transform_matrix(self, mat: np.ndarray) -> np.ndarray:
        shifted = np.maximum(mat + self.shift, self.clip_min)
        return np.where(np.isfinite(mat), np.log1p(shifted), np.nan)

    @override
    def _inverse_matrix(self, mat: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(mat), np.expm1(mat) - self.shift, np.nan)


class SignedLog1pScaler(BaseScaler):
    """Signed ``log1p`` transform handling negative prices/residuals smoothly."""

    def __init__(self, *, scale: float = 1.0) -> None:
        if scale <= 0.0:
            raise ValueError(f"scale must be > 0, got {scale}")
        super().__init__()
        self.scale = float(scale)

    @override
    def _fit_matrix(self, mat: np.ndarray) -> None:
        del mat  # stateless transform

    @override
    def _transform_matrix(self, mat: np.ndarray) -> np.ndarray:
        return np.where(
            np.isfinite(mat),
            np.sign(mat) * np.log1p(np.abs(mat) / self.scale),
            np.nan,
        )

    @override
    def _inverse_matrix(self, mat: np.ndarray) -> np.ndarray:
        return np.where(
            np.isfinite(mat),
            np.sign(mat) * self.scale * np.expm1(np.abs(mat)),
            np.nan,
        )


class ArcsinhScaler(BaseScaler):
    """Smooth signed tail-compressing ``arcsinh((x - loc) / (scale * factor))``."""

    def __init__(
        self,
        *,
        center: Literal["median", "mean", "zero"] = "median",
        scale: Literal["mad", "std", "one"] = "mad",
        factor: float = 1.0,
        eps: float = 1e-12,
    ) -> None:
        if center not in ("median", "mean", "zero"):
            raise ValueError(f"Unknown center strategy: {center!r}")
        if scale not in ("mad", "std", "one"):
            raise ValueError(f"Unknown scale strategy: {scale!r}")
        if factor <= 0.0:
            raise ValueError(f"factor must be > 0, got {factor}")
        super().__init__()
        self.center = center
        self.scale = scale
        self.factor = float(factor)
        self.eps = float(eps)
        self.loc_: np.ndarray = np.empty(0, dtype=np.float64)
        self.scale_: np.ndarray = np.empty(0, dtype=np.float64)

    @override
    def _fit_matrix(self, mat: np.ndarray) -> None:
        d = mat.shape[1]
        locs = np.zeros(d, dtype=np.float64)
        scales = np.ones(d, dtype=np.float64)
        for j in range(d):
            col = mat[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                continue
            if self.center == "median":
                locs[j] = float(np.median(finite))
            elif self.center == "mean":
                locs[j] = float(np.mean(finite))
            if self.scale == "mad":
                med = float(np.median(finite))
                scales[j] = float(np.median(np.abs(finite - med))) * MAD_SCALE_NORMAL
            elif self.scale == "std":
                scales[j] = float(np.std(finite))
        self.loc_ = locs
        self.scale_ = safe_scale(scales, self.eps) * self.factor

    @override
    def _transform_matrix(self, mat: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(mat), np.arcsinh((mat - self.loc_) / self.scale_), np.nan)

    @override
    def _inverse_matrix(self, mat: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(mat), self.loc_ + self.scale_ * np.sinh(mat), np.nan)


def _yeojohnson_inverse_1d(z: np.ndarray, lmbda: float) -> np.ndarray:
    """Exact analytical inverse of the Yeo-Johnson power transform."""
    out = np.full_like(z, np.nan, dtype=np.float64)
    finite = np.isfinite(z)
    pos = finite & (z >= 0.0)
    neg = finite & (z < 0.0)
    if np.any(pos):
        zp = z[pos]
        if abs(lmbda) < 1e-12:
            out[pos] = np.expm1(zp)
        else:
            out[pos] = np.power(np.maximum(zp * lmbda + 1.0, 0.0), 1.0 / lmbda) - 1.0
    if np.any(neg):
        zn = z[neg]
        denom = 2.0 - lmbda
        if abs(denom) < 1e-12:
            out[neg] = 1.0 - np.exp(-zn)
        else:
            out[neg] = 1.0 - np.power(np.maximum(1.0 - denom * zn, 0.0), 1.0 / denom)
    return out


class PowerScaler(BaseScaler):
    """Box-Cox or Yeo-Johnson MLE power transform with optional Z-standardization."""

    def __init__(
        self,
        *,
        method: Literal["yeo-johnson", "box-cox"] = "yeo-johnson",
        standardize: bool = True,
        eps: float = 1e-12,
    ) -> None:
        if method not in ("yeo-johnson", "box-cox"):
            raise ValueError(f"Unknown PowerScaler method: {method!r}")
        super().__init__()
        self.method = method
        self.standardize = standardize
        self.eps = float(eps)
        self.lambdas_: np.ndarray = np.empty(0, dtype=np.float64)
        self.mean_: np.ndarray = np.empty(0, dtype=np.float64)
        self.std_: np.ndarray = np.empty(0, dtype=np.float64)

    @override
    def _fit_matrix(self, mat: np.ndarray) -> None:
        d = mat.shape[1]
        lambdas = np.ones(d, dtype=np.float64)
        means = np.zeros(d, dtype=np.float64)
        stds = np.ones(d, dtype=np.float64)
        for j in range(d):
            col = mat[:, j]
            finite = col[np.isfinite(col)]
            if finite.size < 3 or float(np.std(finite)) <= self.eps:
                continue
            if self.method == "box-cox":
                if np.any(finite <= 0.0):
                    raise ValueError(
                        f"Box-Cox requires strictly positive values in column {j}; "
                        "use method='yeo-johnson' or ArcsinhScaler instead."
                    )
                lmbda = float(stats.boxcox_normmax(finite, method="mle"))
                transformed = special.boxcox(finite, lmbda)
            else:
                lmbda = float(stats.yeojohnson_normmax(finite))
                transformed = stats.yeojohnson(finite, lmbda=lmbda)
            lambdas[j] = lmbda
            if self.standardize:
                means[j] = float(np.mean(transformed))
                stds[j] = float(np.std(transformed))
        self.lambdas_ = lambdas
        self.mean_ = means
        self.std_ = safe_scale(stds, self.eps)

    @override
    def _transform_matrix(self, mat: np.ndarray) -> np.ndarray:
        out = np.full_like(mat, np.nan, dtype=np.float64)
        for j in range(mat.shape[1]):
            col = mat[:, j]
            finite = np.isfinite(col)
            if not np.any(finite):
                continue
            vals = col[finite]
            lmbda = float(self.lambdas_[j])
            if self.method == "box-cox":
                t = special.boxcox(np.maximum(vals, self.eps), lmbda)
            else:
                t = stats.yeojohnson(vals, lmbda=lmbda)
            if self.standardize:
                t = (t - self.mean_[j]) / self.std_[j]
            out[finite, j] = t
        return out

    @override
    def _inverse_matrix(self, mat: np.ndarray) -> np.ndarray:
        out = np.full_like(mat, np.nan, dtype=np.float64)
        for j in range(mat.shape[1]):
            col = mat[:, j]
            finite = np.isfinite(col)
            if not np.any(finite):
                continue
            z = col[finite]
            if self.standardize:
                z = z * self.std_[j] + self.mean_[j]
            lmbda = float(self.lambdas_[j])
            if self.method == "box-cox":
                out[finite, j] = special.inv_boxcox(z, lmbda)
            else:
                out[finite, j] = _yeojohnson_inverse_1d(z, lmbda)
        return out
