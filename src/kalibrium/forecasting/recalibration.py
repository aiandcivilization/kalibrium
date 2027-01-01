"""Causal probabilistic recalibration wrappers for time-series forecasters.

Provides model-agnostic, strictly causal online recalibrators that wrap any
point/quantile/interval forecaster (e.g. Chronos, TimesFM, CatBoost
MultiQuantile, LightGBM, ERP) to correct bloated or miscalibrated intervals
while preserving finite-sample coverage and zero quantile crossings.

Includes:

- :func:`recency_geb_quantile` — Recency-weighted center with GEB-stabilized
  empirical tails (Barber et al., 2023).
- :class:`ScaledCQRCalibrator` — Strictly causal online rolling Scaled
  Conformalized Quantile Regression (symmetric or asymmetric).
- :class:`ACICQRCalibrator` — Strictly causal Adaptive Conformal Inference
  (Gibbs & Candès, 2021) coupled with Scaled CQR.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kalibrium.probabilistic import fix_quantile_crossing

__all__ = [
    "recency_geb_quantile",
    "RecalibrationResult",
    "ScaledCQRCalibrator",
    "ACICQRCalibrator",
]


@dataclass(frozen=True, slots=True)
class RecalibrationResult:
    """Output container for causal interval and quantile-fan recalibration.

    Attributes:
        lo_raw: Raw lower interval bounds of shape ``(n,)``.
        hi_raw: Raw upper interval bounds of shape ``(n,)``.
        lo_cal: Calibrated lower interval bounds of shape ``(n,)``.
        hi_cal: Calibrated upper interval bounds of shape ``(n,)``.
        scales_lo: Applied lower-side normalized score quantiles of shape ``(n,)``.
        scales_hi: Applied upper-side normalized score quantiles of shape ``(n,)``.
        q_raw: Raw quantile matrix of shape ``(n, k)``, if calibrated via
            :meth:`ScaledCQRCalibrator.calibrate_quantiles`.
        q_cal: Monotonic calibrated quantile matrix of shape ``(n, k)``.
        quantiles: Quantile levels of shape ``(k,)``.
        alpha_history: Online miscoverage levels tracked by
            :class:`ACICQRCalibrator` (shape ``(n, 2)`` when asymmetric or
            ``(n,)`` when symmetric).
    """

    lo_raw: NDArray[np.float64]
    hi_raw: NDArray[np.float64]
    lo_cal: NDArray[np.float64]
    hi_cal: NDArray[np.float64]
    scales_lo: NDArray[np.float64]
    scales_hi: NDArray[np.float64]
    q_raw: NDArray[np.float64] | None = None
    q_cal: NDArray[np.float64] | None = None
    quantiles: NDArray[np.float64] | None = None
    alpha_history: NDArray[np.float64] | None = None


def _weighted_quantiles(
    values: NDArray[np.float64],
    weights: NDArray[np.float64],
    qs: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute linearly interpolated weighted empirical quantiles.

    Args:
        values: Non-empty 1-D finite sample array.
        weights: Non-negative weights aligned with ``values``.
        qs: Quantile levels in ``[0, 1]``.

    Returns:
        Array of weighted quantiles aligned with ``qs``.
    """
    order = np.argsort(values, kind="mergesort")
    v_sorted = values[order]
    w_sorted = weights[order]
    total = float(np.sum(w_sorted))
    if total <= 0.0 or not np.isfinite(total):
        return np.quantile(v_sorted, qs)
    cdf = (np.cumsum(w_sorted) - 0.5 * w_sorted) / total
    return np.interp(qs, cdf, v_sorted).astype(np.float64, copy=False)


def recency_geb_quantile(
    scores: ArrayLike,
    quantiles: ArrayLike,
    rho_center: float = 0.985,
    tail_blend: float = 2.0,
) -> NDArray[np.float64]:
    """Estimate quantiles combining recency-weighted center with stabilized tails.

    Purpose:
        Adapt rapidly to distribution drift near the median while keeping
        extreme tail estimates (95%-99.5%) variance-stabilized against small
        effective sample sizes.
    Logic:
        Blends full-window unweighted empirical quantiles ``q_unw`` with
        exponentially recency-weighted quantiles ``q_rec`` using weight
        ``w_unw = clip((tail_blend * (tail_fac - 1)) / (10 + tail_blend * (tail_fac - 1)), 0, 0.95)``
        where ``tail_fac = 0.25 / max(q * (1 - q), 0.005)``.

    Args:
        scores: 1-D sequence of nonconformity scores (ordered oldest to newest).
        quantiles: Target quantile levels in ``(0, 1)``.
        rho_center: Exponential decay factor per observation in ``(0, 1]``.
        tail_blend: Non-negative tail stabilization strength toward unweighted
            empirical quantiles. ``0.0`` uses pure recency weights.

    Returns:
        Float64 array aligned with ``quantiles``, guaranteed non-decreasing in
        quantile order.

    Raises:
        ValueError: If ``scores`` has no finite values or parameters are invalid.
    """
    if not 0.0 < rho_center <= 1.0:
        raise ValueError(f"rho_center must be in (0, 1], got {rho_center!r}.")
    if tail_blend < 0.0:
        raise ValueError(f"tail_blend must be >= 0, got {tail_blend!r}.")

    raw = np.asarray(scores, dtype=np.float64).ravel()
    s = raw[np.isfinite(raw)]
    if s.size == 0:
        raise ValueError("scores must contain at least one finite value.")

    qs = np.asarray(quantiles, dtype=np.float64).ravel()
    if qs.size == 0:
        return np.empty(0, dtype=np.float64)
    if np.any((qs <= 0.0) | (qs >= 1.0)) or not np.all(np.isfinite(qs)):
        raise ValueError("quantiles must lie strictly in (0, 1).")

    order = np.argsort(qs, kind="mergesort")
    qs_sorted = qs[order]

    q_unw = np.quantile(s, qs_sorted).astype(np.float64, copy=False)
    if rho_center == 1.0 or s.size == 1:
        q_rec = q_unw
    else:
        exponents = np.arange(s.size - 1, -1, -1, dtype=np.float64)
        weights = np.power(float(rho_center), exponents)
        q_rec = _weighted_quantiles(s, weights, qs_sorted)

    tail_fac = 0.25 / np.maximum(qs_sorted * (1.0 - qs_sorted), 0.005)
    num = float(tail_blend) * (tail_fac - 1.0)
    w_unw = np.clip(num / (10.0 + num), 0.0, 0.95)
    blended = w_unw * q_unw + (1.0 - w_unw) * q_rec
    blended = np.maximum.accumulate(blended)

    out = np.empty_like(blended)
    out[order] = blended
    return out


def _finite_sample_level(target: float, n: int, *, finite_sample: bool) -> float:
    """Apply conformal finite-sample quantile inflation, clamped safely inside (0, 1)."""
    if not finite_sample or n <= 0:
        return float(np.clip(target, 1e-4, 1.0 - 1e-4))
    inflated = ((n + 1) * float(target)) / n
    return float(np.clip(inflated, 1e-4, 1.0 - 1e-4))


def _apply_clip_and_order(
    lo: float,
    hi: float,
    clip_min: float | None,
    clip_max: float | None,
) -> tuple[float, float]:
    """Clip scalar bounds to optional domain limits and prevent interval inversion."""
    lo_c = max(lo, clip_min) if clip_min is not None else lo
    hi_c = max(hi, clip_min) if clip_min is not None else hi
    if clip_max is not None:
        lo_c = min(lo_c, clip_max)
        hi_c = min(hi_c, clip_max)
    if hi_c < lo_c:
        mid = 0.5 * (lo_c + hi_c)
        lo_c = mid
        hi_c = mid
    return lo_c, hi_c


def _validate_interval_inputs(
    y: ArrayLike,
    lo: ArrayLike,
    hi: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Validate and coerce 1-D arrays ``(y, lo, hi)`` to float64."""
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    lo_arr = np.asarray(lo, dtype=np.float64).ravel()
    hi_arr = np.asarray(hi, dtype=np.float64).ravel()
    if not (y_arr.size == lo_arr.size == hi_arr.size):
        raise ValueError(
            f"y, lo, and hi must have equal length; got {y_arr.size}, {lo_arr.size}, {hi_arr.size}."
        )
    return y_arr, lo_arr, hi_arr


class ScaledCQRCalibrator:
    """Strictly causal online rolling Scaled Conformalized Quantile Regression.

    Purpose:
        Adaptively tighten over-wide (e.g. 2.5x-12x bloated foundation-model)
        or widen under-covering prediction intervals by normalizing residuals
        by the model's own predicted interval spread ``max(hi - lo, floor)``.
    Logic:
        At each step ``t``, computes normalized trailing nonconformity scores
        strictly from observations at indices ``< t - horizon_lag`` within a
        sliding ``window`` and estimates target quantiles with
        :func:`recency_geb_quantile`.

    Args:
        alpha: Target miscoverage rate in ``(0, 1)`` (e.g. ``0.1`` for 90% PI).
        window: Maximum number of trailing observations in the calibration pool.
        min_cal: Minimum valid historical observations required before adjusting.
        horizon_lag: Number of additional lagged steps withheld before ``t``.
            ``0`` uses indices ``< t`` (1-step online); ``h`` uses ``< t - h``.
        rho_center: Recency decay passed to :func:`recency_geb_quantile`.
        tail_blend: Tail stabilization strength passed to :func:`recency_geb_quantile`.
        asymmetric: If ``True``, calibrate lower and upper tails independently
            at level ``1 - alpha / 2``. Otherwise use symmetric max scores at
            level ``1 - alpha``.
        finite_sample: Apply ``(n + 1) * level / n`` conformal inflation.
        floor: Fixed positive denominator floor. When ``None``, a causal
            quantile floor is estimated strictly from the trailing window.
        floor_quantile: Quantile of trailing spreads used when ``floor is None``.
        floor_min: Hard positive lower bound for the spread floor.
        clip_min: Optional lower domain bound (e.g. ``0.0`` for solar/wind).
        clip_max: Optional upper domain bound.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        window: int = 240,
        min_cal: int = 24,
        horizon_lag: int = 0,
        rho_center: float = 0.985,
        tail_blend: float = 2.0,
        asymmetric: bool = True,
        finite_sample: bool = True,
        floor: float | None = None,
        floor_quantile: float = 0.05,
        floor_min: float = 1e-6,
        clip_min: float | None = None,
        clip_max: float | None = None,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window!r}.")
        if min_cal < 1:
            raise ValueError(f"min_cal must be >= 1, got {min_cal!r}.")
        if horizon_lag < 0:
            raise ValueError(f"horizon_lag must be >= 0, got {horizon_lag!r}.")
        if not 0.0 < rho_center <= 1.0:
            raise ValueError(f"rho_center must be in (0, 1], got {rho_center!r}.")
        if tail_blend < 0.0:
            raise ValueError(f"tail_blend must be >= 0, got {tail_blend!r}.")
        if floor is not None and floor <= 0.0:
            raise ValueError(f"floor must be > 0 when specified, got {floor!r}.")
        if floor_min <= 0.0:
            raise ValueError(f"floor_min must be > 0, got {floor_min!r}.")
        if not 0.0 <= floor_quantile <= 1.0:
            raise ValueError(f"floor_quantile must be in [0, 1], got {floor_quantile!r}.")
        if clip_min is not None and clip_max is not None and clip_min > clip_max:
            raise ValueError("clip_min must be <= clip_max.")

        self.alpha = float(alpha)
        self.window = int(window)
        self.min_cal = int(min_cal)
        self.horizon_lag = int(horizon_lag)
        self.rho_center = float(rho_center)
        self.tail_blend = float(tail_blend)
        self.asymmetric = bool(asymmetric)
        self.finite_sample = bool(finite_sample)
        self.floor = float(floor) if floor is not None else None
        self.floor_quantile = float(floor_quantile)
        self.floor_min = float(floor_min)
        self.clip_min = float(clip_min) if clip_min is not None else None
        self.clip_max = float(clip_max) if clip_max is not None else None

    def _causal_floor(self, spreads: NDArray[np.float64]) -> float:
        """Compute strictly causal positive scale floor from historical spreads."""
        if self.floor is not None:
            return max(self.floor, self.floor_min)
        return max(self.floor_min, float(np.quantile(spreads, self.floor_quantile)))

    def _step_interval(
        self,
        y_hist: NDArray[np.float64],
        lo_hist: NDArray[np.float64],
        hi_hist: NDArray[np.float64],
        lo_t: float,
        hi_t: float,
        alpha_lo: float,
        alpha_hi: float,
    ) -> tuple[float, float, float, float]:
        """Calibrate a single step ``t`` from strictly historical arrays."""
        if not (np.isfinite(lo_t) and np.isfinite(hi_t)):
            return lo_t, hi_t, np.nan, np.nan
        valid = np.isfinite(y_hist) & np.isfinite(lo_hist) & np.isfinite(hi_hist)
        m = int(valid.sum())
        if m < self.min_cal:
            lo_c, hi_c = _apply_clip_and_order(lo_t, hi_t, self.clip_min, self.clip_max)
            return lo_c, hi_c, 0.0, 0.0

        yv = y_hist[valid]
        lv = lo_hist[valid]
        hv = hi_hist[valid]
        spreads = np.maximum(hv - lv, 0.0)
        floor_t = self._causal_floor(spreads)
        scale_hist = np.maximum(spreads, floor_t)
        scale_t = max(hi_t - lo_t, floor_t)

        if self.asymmetric:
            tau_lo = _finite_sample_level(1.0 - alpha_lo, m, finite_sample=self.finite_sample)
            tau_hi = _finite_sample_level(1.0 - alpha_hi, m, finite_sample=self.finite_sample)
            q_lo = float(
                recency_geb_quantile(
                    (lv - yv) / scale_hist,
                    [tau_lo],
                    rho_center=self.rho_center,
                    tail_blend=self.tail_blend,
                )[0]
            )
            q_hi = float(
                recency_geb_quantile(
                    (yv - hv) / scale_hist,
                    [tau_hi],
                    rho_center=self.rho_center,
                    tail_blend=self.tail_blend,
                )[0]
            )
        else:
            tau = _finite_sample_level(1.0 - alpha_lo, m, finite_sample=self.finite_sample)
            sym_scores = np.maximum(lv - yv, yv - hv) / scale_hist
            q_sym = float(
                recency_geb_quantile(
                    sym_scores,
                    [tau],
                    rho_center=self.rho_center,
                    tail_blend=self.tail_blend,
                )[0]
            )
            q_lo = q_sym
            q_hi = q_sym

        lo_c, hi_c = _apply_clip_and_order(
            lo_t - q_lo * scale_t,
            hi_t + q_hi * scale_t,
            self.clip_min,
            self.clip_max,
        )
        return lo_c, hi_c, q_lo, q_hi

    def calibrate_sequence(
        self,
        y: ArrayLike,
        lo: ArrayLike,
        hi: ArrayLike,
    ) -> RecalibrationResult:
        """Run strictly causal online rolling Scaled CQR over a 1-D series.

        Args:
            y: Realized target values of shape ``(n,)``.
            lo: Raw lower interval bounds of shape ``(n,)``.
            hi: Raw upper interval bounds of shape ``(n,)``.

        Returns:
            :class:`RecalibrationResult` with raw/calibrated intervals and
            per-step normalized quantile adjustments ``scales_lo``/``scales_hi``.
        """
        y_arr, lo_arr, hi_arr = _validate_interval_inputs(y, lo, hi)
        n = y_arr.size
        lo_cal = lo_arr.copy()
        hi_cal = hi_arr.copy()
        scales_lo = np.zeros(n, dtype=np.float64)
        scales_hi = np.zeros(n, dtype=np.float64)

        alpha_side = 0.5 * self.alpha if self.asymmetric else self.alpha
        for t in range(n):
            end = max(0, t - self.horizon_lag)
            start = max(0, end - self.window)
            lc, hc, q_lo, q_hi = self._step_interval(
                y_arr[start:end],
                lo_arr[start:end],
                hi_arr[start:end],
                float(lo_arr[t]),
                float(hi_arr[t]),
                alpha_side,
                alpha_side,
            )
            lo_cal[t] = lc
            hi_cal[t] = hc
            scales_lo[t] = q_lo
            scales_hi[t] = q_hi

        return RecalibrationResult(
            lo_raw=lo_arr,
            hi_raw=hi_arr,
            lo_cal=lo_cal,
            hi_cal=hi_cal,
            scales_lo=scales_lo,
            scales_hi=scales_hi,
        )

    def calibrate_quantiles(
        self,
        y: ArrayLike,
        q_preds: ArrayLike,
        quantiles: ArrayLike,
    ) -> RecalibrationResult:
        """Causally recalibrate a full quantile fan and guarantee zero crossings.

        Purpose:
            Fix bloated or biased marginal quantiles across the entire predictive
            distribution while keeping quantile curves strictly non-decreasing.
        Logic:
            At each step ``t``, normalizes signed residuals ``(y - q_j)`` by the
            raw outer fan spread ``max(q_max - q_min, floor_t)`` strictly over
            ``< t - horizon_lag``, shifts each quantile by its recency-GEB
            residual quantile, applies optional clipping, and repairs crossings
            row-by-row with ``fix_quantile_crossing(..., method="isotonic")``.

        Args:
            y: Realized target values of shape ``(n,)``.
            q_preds: Raw quantile predictions of shape ``(n, k)``.
            quantiles: Strictly increasing quantile levels of shape ``(k,)`` in ``(0, 1)``.

        Returns:
            :class:`RecalibrationResult` with ``q_raw``, ``q_cal``, ``quantiles``,
            and outer bounds populated as ``lo_*``/``hi_*``.

        Raises:
            ValueError: If array shapes or quantile levels are invalid.
        """
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        q_raw = np.asarray(q_preds, dtype=np.float64)
        qs = np.asarray(quantiles, dtype=np.float64).ravel()
        if q_raw.ndim != 2:
            raise ValueError(f"q_preds must be 2-D with shape (n, k), got {q_raw.shape}.")
        n, k = q_raw.shape
        if y_arr.size != n:
            raise ValueError(f"y length ({y_arr.size}) must match q_preds rows ({n}).")
        if qs.size != k or k < 2:
            raise ValueError(f"quantiles must have length k={k} (>= 2), got {qs.size}.")
        if np.any((qs <= 0.0) | (qs >= 1.0)) or np.any(np.diff(qs) <= 0.0):
            raise ValueError("quantiles must be strictly increasing in (0, 1).")

        q_cal = q_raw.copy()
        scales_lo = np.zeros(n, dtype=np.float64)
        scales_hi = np.zeros(n, dtype=np.float64)
        raw_spreads = np.maximum(q_raw[:, -1] - q_raw[:, 0], 0.0)

        for t in range(n):
            end = max(0, t - self.horizon_lag)
            start = max(0, end - self.window)
            yh = y_arr[start:end]
            qh = q_raw[start:end]
            sh = raw_spreads[start:end]
            valid = np.isfinite(yh) & np.all(np.isfinite(qh), axis=1)
            m = int(valid.sum())
            if m < self.min_cal or not np.all(np.isfinite(q_raw[t])):
                continue

            floor_t = self._causal_floor(sh[valid])
            scale_hist = np.maximum(sh[valid], floor_t)
            scale_t = max(float(raw_spreads[t]), floor_t)
            yv = yh[valid]
            qv = qh[valid]

            for j in range(k):
                tau = float(qs[j])
                if self.finite_sample:
                    if tau >= 0.5:
                        tau_eff = _finite_sample_level(tau, m, finite_sample=True)
                    else:
                        tau_eff = float(
                            np.clip(1.0 - ((m + 1) * (1.0 - tau)) / m, 1e-4, 1.0 - 1e-4)
                        )
                else:
                    tau_eff = tau
                res_j = (yv - qv[:, j]) / scale_hist
                delta_j = float(
                    recency_geb_quantile(
                        res_j,
                        [tau_eff],
                        rho_center=self.rho_center,
                        tail_blend=self.tail_blend,
                    )[0]
                )
                q_cal[t, j] = q_raw[t, j] + delta_j * scale_t
                if j == 0:
                    scales_lo[t] = -delta_j
                elif j == k - 1:
                    scales_hi[t] = delta_j

        if self.clip_min is not None:
            q_cal = np.maximum(q_cal, self.clip_min)
        if self.clip_max is not None:
            q_cal = np.minimum(q_cal, self.clip_max)

        # Row-wise isotonic repair is strictly causal and enforces 0.00% crossings.
        finite_rows = np.all(np.isfinite(q_cal), axis=1)
        if np.any(finite_rows):
            q_cal[finite_rows] = fix_quantile_crossing(q_cal[finite_rows], method="isotonic")

        return RecalibrationResult(
            lo_raw=q_raw[:, 0].copy(),
            hi_raw=q_raw[:, -1].copy(),
            lo_cal=q_cal[:, 0].copy(),
            hi_cal=q_cal[:, -1].copy(),
            scales_lo=scales_lo,
            scales_hi=scales_hi,
            q_raw=q_raw.copy(),
            q_cal=q_cal,
            quantiles=qs.copy(),
        )


class ACICQRCalibrator(ScaledCQRCalibrator):
    """Strictly causal Adaptive Conformal Inference (ACI) + Scaled CQR.

    Purpose:
        Maintain long-run target coverage across abrupt regime shifts and
        non-stationary heteroscedasticity by adapting the nominal miscoverage
        rate ``alpha_t`` online via Gibbs & Candès (2021) updates.
    Logic:
        Uses :class:`ScaledCQRCalibrator` at each step ``t`` with the current
        ``alpha_t`` (per side when ``asymmetric=True``). Only once observation
        ``obs_idx = t - horizon_lag - 1`` becomes strictly available (index
        ``< t - horizon_lag``) does it update
        ``alpha_t <- clip(alpha_{t-1} + gamma * (target_alpha - err), alpha_lo, alpha_hi)``.

    Args:
        alpha: Target miscoverage rate in ``(0, 1)``.
        gamma: ACI step size (typically ``0.005`` to ``0.05``).
        alpha_bounds: ``(min_alpha, max_alpha)`` clipping bounds for online
            miscoverage rates (per side when ``asymmetric=True``).
        window: Trailing calibration window length.
        min_cal: Minimum historical observations required before adjusting.
        horizon_lag: Number of additional lagged steps withheld before ``t``.
        rho_center: Recency decay passed to :func:`recency_geb_quantile`.
        tail_blend: Tail stabilization strength passed to :func:`recency_geb_quantile`.
        asymmetric: Track independent lower/upper miscoverage levels when ``True``.
        finite_sample: Apply conformal finite-sample quantile inflation.
        floor: Optional fixed positive scale floor.
        floor_quantile: Quantile of trailing spreads used when ``floor is None``.
        floor_min: Hard positive lower bound for the spread floor.
        clip_min: Optional lower domain bound.
        clip_max: Optional upper domain bound.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.01,
        alpha_bounds: tuple[float, float] = (0.001, 0.45),
        window: int = 240,
        min_cal: int = 24,
        horizon_lag: int = 0,
        rho_center: float = 0.985,
        tail_blend: float = 2.0,
        asymmetric: bool = True,
        finite_sample: bool = True,
        floor: float | None = None,
        floor_quantile: float = 0.05,
        floor_min: float = 1e-6,
        clip_min: float | None = None,
        clip_max: float | None = None,
    ) -> None:
        super().__init__(
            alpha=alpha,
            window=window,
            min_cal=min_cal,
            horizon_lag=horizon_lag,
            rho_center=rho_center,
            tail_blend=tail_blend,
            asymmetric=asymmetric,
            finite_sample=finite_sample,
            floor=floor,
            floor_quantile=floor_quantile,
            floor_min=floor_min,
            clip_min=clip_min,
            clip_max=clip_max,
        )
        if gamma <= 0.0:
            raise ValueError(f"gamma must be > 0, got {gamma!r}.")
        a_lo, a_hi = float(alpha_bounds[0]), float(alpha_bounds[1])
        if not (0.0 < a_lo < a_hi < 1.0):
            raise ValueError(
                f"alpha_bounds must satisfy 0 < lo < hi < 1, got {alpha_bounds!r}."
            )
        self.gamma = float(gamma)
        self.alpha_bounds = (a_lo, a_hi)

    def calibrate_sequence(
        self,
        y: ArrayLike,
        lo: ArrayLike,
        hi: ArrayLike,
    ) -> RecalibrationResult:
        """Run strictly causal online ACI + Scaled CQR over a 1-D series.

        Args:
            y: Realized target values of shape ``(n,)``.
            lo: Raw lower interval bounds of shape ``(n,)``.
            hi: Raw upper interval bounds of shape ``(n,)``.

        Returns:
            :class:`RecalibrationResult` with ``alpha_history`` recording the
            online miscoverage state used at each step ``t``.
        """
        y_arr, lo_arr, hi_arr = _validate_interval_inputs(y, lo, hi)
        n = y_arr.size
        lo_cal = lo_arr.copy()
        hi_cal = hi_arr.copy()
        scales_lo = np.zeros(n, dtype=np.float64)
        scales_hi = np.zeros(n, dtype=np.float64)

        a_min, a_max = self.alpha_bounds
        if self.asymmetric:
            target_side = 0.5 * self.alpha
            a_lo = float(np.clip(target_side, a_min, a_max))
            a_hi = float(np.clip(target_side, a_min, a_max))
            alpha_hist = np.empty((n, 2), dtype=np.float64)
        else:
            target_sym = self.alpha
            a_sym = float(np.clip(target_sym, a_min, a_max))
            alpha_hist = np.empty(n, dtype=np.float64)

        for t in range(n):
            # Update ACI strictly from the latest newly revealed observation < t - horizon_lag.
            obs_idx = t - self.horizon_lag - 1
            if obs_idx >= 0 and np.isfinite(y_arr[obs_idx]):
                y_obs = float(y_arr[obs_idx])
                lc_obs = float(lo_cal[obs_idx])
                hc_obs = float(hi_cal[obs_idx])
                if np.isfinite(lc_obs) and np.isfinite(hc_obs):
                    if self.asymmetric:
                        err_lo = 1.0 if y_obs < lc_obs else 0.0
                        err_hi = 1.0 if y_obs > hc_obs else 0.0
                        a_lo = float(
                            np.clip(a_lo + self.gamma * (target_side - err_lo), a_min, a_max)
                        )
                        a_hi = float(
                            np.clip(a_hi + self.gamma * (target_side - err_hi), a_min, a_max)
                        )
                    else:
                        err_sym = 1.0 if (y_obs < lc_obs or y_obs > hc_obs) else 0.0
                        a_sym = float(
                            np.clip(a_sym + self.gamma * (target_sym - err_sym), a_min, a_max)
                        )

            end = max(0, t - self.horizon_lag)
            start = max(0, end - self.window)
            if self.asymmetric:
                alpha_hist[t, 0] = a_lo
                alpha_hist[t, 1] = a_hi
                lc, hc, q_lo, q_hi = self._step_interval(
                    y_arr[start:end],
                    lo_arr[start:end],
                    hi_arr[start:end],
                    float(lo_arr[t]),
                    float(hi_arr[t]),
                    a_lo,
                    a_hi,
                )
            else:
                alpha_hist[t] = a_sym
                lc, hc, q_lo, q_hi = self._step_interval(
                    y_arr[start:end],
                    lo_arr[start:end],
                    hi_arr[start:end],
                    float(lo_arr[t]),
                    float(hi_arr[t]),
                    a_sym,
                    a_sym,
                )
            lo_cal[t] = lc
            hi_cal[t] = hc
            scales_lo[t] = q_lo
            scales_hi[t] = q_hi

        return RecalibrationResult(
            lo_raw=lo_arr,
            hi_raw=hi_arr,
            lo_cal=lo_cal,
            hi_cal=hi_cal,
            scales_lo=scales_lo,
            scales_hi=scales_hi,
            alpha_history=alpha_hist,
        )
