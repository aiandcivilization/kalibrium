"""Optional Numba ``@njit`` kernels for ``kalibrium.transforms``."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

_KERNELS: dict[str, Any] | None = None
_CHECKED = False


def _build_affine_kernels(njit: Any, prange: Any) -> dict[str, Any]:
    @njit(cache=True, parallel=True, fastmath=False)
    def affine_forward_nb(
        arr: np.ndarray, loc: np.ndarray, scale: np.ndarray
    ) -> np.ndarray:
        n, d = arr.shape
        out = np.empty((n, d), dtype=np.float64)
        for j in prange(d):
            lj, sj = loc[j], scale[j]
            for i in range(n):
                v = arr[i, j]
                out[i, j] = (v - lj) / sj if np.isfinite(v) else np.nan
        return out

    @njit(cache=True, parallel=True, fastmath=False)
    def affine_inverse_nb(
        arr: np.ndarray, loc: np.ndarray, scale: np.ndarray
    ) -> np.ndarray:
        n, d = arr.shape
        out = np.empty((n, d), dtype=np.float64)
        for j in prange(d):
            lj, sj = loc[j], scale[j]
            for i in range(n):
                v = arr[i, j]
                out[i, j] = v * sj + lj if np.isfinite(v) else np.nan
        return out

    return {
        "affine_forward_nb": affine_forward_nb,
        "affine_inverse_nb": affine_inverse_nb,
    }


def _build_jsu_kernels(njit: Any, prange: Any) -> dict[str, Any]:
    @njit(cache=True, parallel=True, fastmath=False)
    def jsu_forward_nb(
        arr: np.ndarray,
        loc: np.ndarray,
        scale: np.ndarray,
        delta: np.ndarray,
        eps: np.ndarray,
    ) -> np.ndarray:
        n, d = arr.shape
        out = np.empty((n, d), dtype=np.float64)
        for j in prange(d):
            lj, sj, dj, ej = loc[j], scale[j], delta[j], eps[j]
            for i in range(n):
                v = arr[i, j]
                out[i, j] = (
                    ej + dj * np.arcsinh((v - lj) / sj) if np.isfinite(v) else np.nan
                )
        return out

    @njit(cache=True, parallel=True, fastmath=False)
    def jsu_inverse_nb(
        arr: np.ndarray,
        loc: np.ndarray,
        scale: np.ndarray,
        delta: np.ndarray,
        eps: np.ndarray,
    ) -> np.ndarray:
        n, d = arr.shape
        out = np.empty((n, d), dtype=np.float64)
        for j in prange(d):
            lj, sj, dj, ej = loc[j], scale[j], delta[j], eps[j]
            for i in range(n):
                v = arr[i, j]
                out[i, j] = (
                    lj + sj * np.sinh((v - ej) / dj) if np.isfinite(v) else np.nan
                )
        return out

    return {"jsu_forward_nb": jsu_forward_nb, "jsu_inverse_nb": jsu_inverse_nb}


def _build_welford_step(njit: Any) -> Any:
    @njit(cache=True, fastmath=False)
    def welford_past_nb(
        col: np.ndarray, start: int, end: int
    ) -> tuple[int, float, float]:
        count = 0
        mean = 0.0
        m2 = 0.0
        for j in range(start, end):
            x = col[j]
            if np.isfinite(x):
                count += 1
                diff = x - mean
                mean += diff / count
                m2 += diff * (x - mean)
        return count, mean, m2

    return welford_past_nb


def _build_median_mad_step(njit: Any) -> Any:
    @njit(cache=True, fastmath=False)
    def median_mad_past_nb(
        col: np.ndarray, start: int, end: int
    ) -> tuple[int, float, float]:
        buf = np.empty(end - start, dtype=np.float64)
        m = 0
        for j in range(start, end):
            x = col[j]
            if np.isfinite(x):
                buf[m] = x
                m += 1
        if m == 0:
            return 0, 0.0, 0.0
        sub = np.sort(buf[:m])
        mid = m >> 1
        med = sub[mid] if (m & 1) == 1 else 0.5 * (sub[mid - 1] + sub[mid])
        abs_dev = np.sort(np.abs(sub - med))
        mad = abs_dev[mid] if (m & 1) == 1 else 0.5 * (abs_dev[mid - 1] + abs_dev[mid])
        return m, med, mad * 1.482602218505602

    return median_mad_past_nb


def _build_causal_mean_std(njit: Any, welford_past_nb: Any) -> Any:
    @njit(cache=True, fastmath=False)
    def causal_mean_std_nb(
        col: np.ndarray,
        window: int,
        min_periods: int,
        eps: float,
        use_arcsinh: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strictly causal (past-only) expanding or rolling mean/std normalizer."""
        n = col.size
        eff_win = window if window > 0 else n
        out = np.full(n, np.nan, dtype=np.float64)
        locs = np.full(n, np.nan, dtype=np.float64)
        scales = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            val = col[i]
            if not np.isfinite(val):
                continue
            start = max(0, i - eff_win)
            count, mean, m2 = welford_past_nb(col, start, i)
            if count < min_periods:
                continue
            std = np.sqrt(m2 / count)
            safe_std = std if std > eps else 1.0
            z = (val - mean) / safe_std
            out[i] = np.arcsinh(z) if use_arcsinh else z
            locs[i] = mean
            scales[i] = safe_std
        return out, locs, scales

    return causal_mean_std_nb


def _build_causal_median_mad(njit: Any, median_mad_past_nb: Any) -> Any:
    @njit(cache=True, fastmath=False)
    def causal_median_mad_nb(
        col: np.ndarray,
        window: int,
        min_periods: int,
        eps: float,
        use_arcsinh: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strictly causal (past-only) rolling/expanding median + MAD normalizer."""
        n = col.size
        eff_win = window if window > 0 else n
        out = np.full(n, np.nan, dtype=np.float64)
        locs = np.full(n, np.nan, dtype=np.float64)
        scales = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            val = col[i]
            if not np.isfinite(val):
                continue
            start = max(0, i - eff_win)
            count, med, scaled_mad = median_mad_past_nb(col, start, i)
            if count < min_periods:
                continue
            safe_scale = scaled_mad if scaled_mad > eps else 1.0
            z = (val - med) / safe_scale
            out[i] = np.arcsinh(z) if use_arcsinh else z
            locs[i] = med
            scales[i] = safe_scale
        return out, locs, scales

    return causal_median_mad_nb


def get_transform_kernels() -> dict[str, Any] | None:
    """Lazily compile optional Numba ``@njit`` kernels for transforms."""
    global _KERNELS, _CHECKED
    if _CHECKED:
        return _KERNELS
    _CHECKED = True
    try:
        numba = importlib.import_module("numba")
    except ImportError:
        _KERNELS = None
        return None

    njit = numba.njit
    prange = numba.prange
    welford_step = _build_welford_step(njit)
    med_mad_step = _build_median_mad_step(njit)
    kernels = {}
    kernels.update(_build_affine_kernels(njit, prange))
    kernels.update(_build_jsu_kernels(njit, prange))
    kernels["causal_mean_std_nb"] = _build_causal_mean_std(njit, welford_step)
    kernels["causal_median_mad_nb"] = _build_causal_median_mad(njit, med_mad_step)
    _KERNELS = kernels
    return _KERNELS
