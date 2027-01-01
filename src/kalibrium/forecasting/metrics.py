"""Probabilistic forecasting and FM-ConformalBench evaluation metrics.

Re-exports all pure-NumPy point and probabilistic metrics from the vendored
``conformalforecasting.metrics`` module and adds calibration diagnostic metrics:
:func:`amce`, :func:`relative_wis`, :func:`band_bloat_ratio`, and
:func:`saturation_rate`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from kalibrium.forecasting._vendor.conformalforecasting.metrics import (
    coverage,
    crps,
    evaluate,
    fva_lead_time,
    interval_score,
    mae,
    mase,
    pinball_loss,
    rmse,
    smape,
    wis,
)

__all__ = [
    "mae",
    "rmse",
    "smape",
    "mase",
    "coverage",
    "interval_score",
    "pinball_loss",
    "wis",
    "crps",
    "fva_lead_time",
    "evaluate",
    "amce",
    "relative_wis",
    "band_bloat_ratio",
    "saturation_rate",
]


def amce(
    y_true: ArrayLike,
    q_preds: ArrayLike,
    quantiles: ArrayLike,
) -> float:
    """Compute Average Marginal Calibration Error (AMCE) over quantile levels.

    Purpose:
        Measure aggregate marginal miscalibration across a predicted quantile
        fan, detecting both under-coverage and over-coverage saturation.
    Logic:
        Computes ``mean(|mean(y_true <= q_preds[:, j]) - quantiles[j]|)`` across
        all quantile columns ``j`` over finite observations.

    Args:
        y_true: Realized values of shape ``(n,)``.
        q_preds: Predicted quantiles of shape ``(n, k)`` (or ``(n,)`` for ``k=1``).
        quantiles: Nominal quantile levels of shape ``(k,)`` in ``(0, 1)``.

    Returns:
        Scalar AMCE in ``[0, 1]`` (``0.0`` is perfectly calibrated).

    Raises:
        ValueError: If shapes are incompatible or no finite observations exist.
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    q_mat = np.asarray(q_preds, dtype=np.float64)
    taus = np.asarray(quantiles, dtype=np.float64).ravel()
    if q_mat.ndim == 1:
        q_mat = q_mat[:, None]
    if q_mat.shape != (y.size, taus.size):
        raise ValueError(
            f"q_preds shape {q_mat.shape} incompatible with y_true ({y.size},) and quantiles ({taus.size},)."
        )
    if np.any((taus <= 0.0) | (taus >= 1.0)):
        raise ValueError("quantiles must lie strictly in (0, 1).")

    valid = np.isfinite(y) & np.all(np.isfinite(q_mat), axis=1)
    if not np.any(valid):
        raise ValueError("No finite observations available to compute AMCE.")
    emp_freq = np.mean(y[valid, None] <= q_mat[valid], axis=0)
    return float(np.mean(np.abs(emp_freq - taus)))


def relative_wis(
    wis_model: ArrayLike,
    wis_baseline: ArrayLike,
    clip: tuple[float, float] = (0.01, 100.0),
) -> float:
    """Compute clipped geometric-mean Relative WIS across a panel of series.

    Purpose:
        Aggregate per-series Weighted Interval Score ratios without letting a
        single near-zero-scale series dominate the benchmark score (UCFB /
        FM-ConformalBench convention).
    Logic:
        Takes element-wise ``wis_model / wis_baseline``, clips strictly to
        ``clip`` bounds, and returns ``exp(mean(log(clipped_ratio)))``.

    Args:
        wis_model: Per-series (or scalar) model WIS values.
        wis_baseline: Aligned per-series (or scalar) baseline WIS values.
        clip: ``(low, high)`` positive clipping bounds applied to each ratio.

    Returns:
        Geometric-mean relative WIS (``< 1.0`` beats the baseline).

    Raises:
        ValueError: If shapes differ, clip bounds are non-positive, or no valid
            positive baseline pairs exist.
    """
    m = np.asarray(wis_model, dtype=np.float64).ravel()
    b = np.asarray(wis_baseline, dtype=np.float64).ravel()
    if m.size != b.size:
        raise ValueError(f"wis_model ({m.size}) and wis_baseline ({b.size}) must match.")
    lo_c, hi_c = float(clip[0]), float(clip[1])
    if not (0.0 < lo_c <= hi_c):
        raise ValueError(f"clip must satisfy 0 < lo <= hi, got {clip!r}.")
    valid = np.isfinite(m) & np.isfinite(b) & (b > 0.0) & (m >= 0.0)
    if not np.any(valid):
        raise ValueError("No valid finite positive pairs to compute relative_wis.")
    ratios = np.clip(m[valid] / b[valid], lo_c, hi_c)
    return float(np.exp(np.mean(np.log(ratios))))


def band_bloat_ratio(
    lo: ArrayLike,
    hi: ArrayLike,
    lo_ref: ArrayLike,
    hi_ref: ArrayLike,
) -> float:
    """Compute median ratio of predicted interval widths against a reference.

    Purpose:
        Detect bloated foundation-model intervals (e.g. 2.5x-12x wider than
        calibrated statistical or conformal baselines).
    Logic:
        Computes mean interval width per series (axis=-1 for 2-D inputs, or
        global mean for 1-D inputs) and returns ``median(width / width_ref)``.

    Args:
        lo: Lower interval bounds, 1-D ``(n,)`` or 2-D ``(n_series, horizon)``.
        hi: Upper interval bounds, same shape as ``lo``.
        lo_ref: Reference lower interval bounds, same shape as ``lo``.
        hi_ref: Reference upper interval bounds, same shape as ``lo``.

    Returns:
        Median width ratio (``> 1.0`` indicates wider bands than reference).

    Raises:
        ValueError: If shapes do not match or reference widths are non-positive.
    """
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    lo_r = np.asarray(lo_ref, dtype=np.float64)
    hi_r = np.asarray(hi_ref, dtype=np.float64)
    if not (lo_a.shape == hi_a.shape == lo_r.shape == hi_r.shape):
        raise ValueError("lo, hi, lo_ref, and hi_ref must share the same shape.")
    if lo_a.ndim == 1:
        w = np.array([float(np.nanmean(hi_a - lo_a))], dtype=np.float64)
        w_r = np.array([float(np.nanmean(hi_r - lo_r))], dtype=np.float64)
    else:
        w = np.nanmean(hi_a - lo_a, axis=-1).ravel()
        w_r = np.nanmean(hi_r - lo_r, axis=-1).ravel()
    valid = np.isfinite(w) & np.isfinite(w_r) & (w_r > 0.0)
    if not np.any(valid):
        raise ValueError("No valid positive reference widths to compute band_bloat_ratio.")
    return float(np.median(w[valid] / w_r[valid]))


def saturation_rate(
    y_true: ArrayLike,
    lo: ArrayLike,
    hi: ArrayLike,
    threshold: float = 0.995,
) -> float:
    """Fraction of series (2-D) or indicator (1-D) with coverage ``>= threshold``.

    Purpose:
        Detect over-coverage saturation (e.g. raw Chronos-3-style 99.5%-100%
        empirical coverage on nominal 80%-90% intervals).
    Logic:
        For 1-D inputs, computes overall empirical coverage and returns ``1.0``
        if it meets ``threshold`` else ``0.0``. For 2-D+ inputs, computes per-row
        empirical coverage along the last axis and returns the fraction of rows
        meeting ``threshold``.

    Args:
        y_true: Realized values, 1-D ``(n,)`` or 2-D ``(n_series, horizon)``.
        lo: Lower interval bounds, same shape as ``y_true``.
        hi: Upper interval bounds, same shape as ``y_true``.
        threshold: Coverage saturation threshold in ``(0, 1]``.

    Returns:
        Saturation rate in ``[0, 1]``.

    Raises:
        ValueError: If shapes mismatch or ``threshold`` is out of range.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold!r}.")
    y = np.asarray(y_true, dtype=np.float64)
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    if not (y.shape == lo_a.shape == hi_a.shape):
        raise ValueError("y_true, lo, and hi must share the same shape.")
    if y.ndim == 1:
        valid = np.isfinite(y) & np.isfinite(lo_a) & np.isfinite(hi_a)
        if not np.any(valid):
            return 0.0
        cov = float(np.mean((lo_a[valid] <= y[valid]) & (y[valid] <= hi_a[valid])))
        return 1.0 if cov >= threshold else 0.0
    hits = (lo_a <= y) & (y <= hi_a)
    valid = np.isfinite(y) & np.isfinite(lo_a) & np.isfinite(hi_a)
    counts = np.sum(valid, axis=-1)
    ok = counts > 0
    if not np.any(ok):
        return 0.0
    covs = np.sum(hits & valid, axis=-1)[ok] / counts[ok]
    return float(np.mean(covs >= threshold))
