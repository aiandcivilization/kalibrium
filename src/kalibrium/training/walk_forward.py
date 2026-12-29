"""Causal walk-forward retraining and rolling asymmetric CQR calibration.

Closes the gap between index-only splitters (:class:`kalibrium.splits.WalkForwardSplitter`)
and full production retraining loops with:

- strict publication-lag cutoffs (``t < origin - publication_lag``),
- expanding or rolling training windows,
- per-fold residual anchoring (``y - anchor``) and target transforms
  (e.g. :class:`kalibrium.transforms.ArcsinhScaler`,
  :class:`kalibrium.transforms.JohnsonSUScaler`) fitted strictly inside each fold,
- warm-up periods so causal rolling Conformalized Quantile Regression
  (:class:`CausalRollingCQR`, symmetric or asymmetric) is active on day 1 of test.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np

from kalibrium._numba_kernels import get_kernels

WindowMode = Literal["expanding", "rolling"]
FitPredictFn = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class WalkForwardConfig:
    """Schedule and causality contract for :class:`WalkForwardRetrainer`."""

    retrain_every_days: int = 30
    window_mode: WindowMode = "expanding"
    train_window_days: int | None = None
    publication_lag_hours: float = 2.0
    min_train_rows: int = 96 * 28
    warmup_days: int = 0

    def __post_init__(self) -> None:
        if self.retrain_every_days < 1:
            raise ValueError("retrain_every_days must be >= 1.")
        if self.window_mode == "rolling" and (
            self.train_window_days is None or self.train_window_days < 1
        ):
            raise ValueError("rolling window_mode requires train_window_days >= 1.")
        if self.publication_lag_hours < 0.0:
            raise ValueError("publication_lag_hours must be >= 0.")
        if self.min_train_rows < 1:
            raise ValueError("min_train_rows must be >= 1.")
        if self.warmup_days < 0:
            raise ValueError("warmup_days must be >= 0.")


@dataclass(frozen=True)
class FoldWindow:
    """One strictly causal walk-forward retraining fold."""

    fold_idx: int
    test_start_ns: int
    test_end_ns: int
    cutoff_ns: int
    train_mask: np.ndarray
    test_mask: np.ndarray


@dataclass(frozen=True)
class WalkForwardResult:
    """Outputs of :meth:`WalkForwardRetrainer.run`."""

    preds_raw: np.ndarray
    preds_calibrated: np.ndarray | None
    n_folds: int
    elapsed_s: float


def _to_utc_ns(values: object) -> np.ndarray:
    """Convert any datetime-like sequence to UTC int64 nanoseconds."""
    arr = np.asarray(values, dtype="datetime64[ns]")
    return arr.astype(np.int64)


def _enforce_order(preds: np.ndarray) -> np.ndarray:
    """Ensure ``q10 <= q50 <= q90`` row-wise on a ``(n, 3)`` array."""
    return np.sort(np.asarray(preds, dtype=np.float64), axis=1)


def _cqr_quantile(scores: np.ndarray, level: float) -> float:
    m = scores.size
    order = np.sort(scores)
    rank = int(np.ceil((m + 1) * level)) - 1
    rank = 0 if rank < 0 else (m - 1 if rank >= m else rank)
    return float(order[rank])


class CausalRollingCQR:
    """Causal rolling Conformalized Quantile Regression (symmetric or asymmetric).

    Calibrates each delivery group using only observed residuals whose
    timestamps are strictly before ``group_origin - publication_lag`` within
    a trailing ``window_days`` window. Set ``asymmetric=True`` for skewed
    distributions (e.g. balancing prices and signed energy activations) so
    lower and upper tails adapt independently at level ``1 - alpha / 2``.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.2,
        window_days: int = 28,
        publication_lag_hours: float = 2.0,
        asymmetric: bool = True,
        min_cal_rows: int = 96 * 5,
        clip_min: float | None = None,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie strictly in (0, 1).")
        if window_days < 1:
            raise ValueError("window_days must be >= 1.")
        if publication_lag_hours < 0.0:
            raise ValueError("publication_lag_hours must be >= 0.")
        self.alpha = float(alpha)
        self.window_days = int(window_days)
        self.publication_lag_hours = float(publication_lag_hours)
        self.asymmetric = bool(asymmetric)
        self.min_cal_rows = int(min_cal_rows)
        self.clip_min = clip_min

    def _adjust_group(
        self,
        out: np.ndarray,
        idxs: np.ndarray,
        lo_hist: np.ndarray,
        hi_hist: np.ndarray,
        y_hist: np.ndarray,
    ) -> None:
        if self.asymmetric:
            tail = 1.0 - self.alpha * 0.5
            d_lo = _cqr_quantile(lo_hist - y_hist, tail)
            d_hi = _cqr_quantile(y_hist - hi_hist, tail)
            out[idxs, 0] -= d_lo
            out[idxs, 2] += d_hi
        else:
            scores = np.maximum(lo_hist - y_hist, y_hist - hi_hist)
            delta = _cqr_quantile(scores, 1.0 - self.alpha)
            out[idxs, 0] -= delta
            out[idxs, 2] += delta
        if self.clip_min is not None:
            out[idxs, 0] = np.maximum(out[idxs, 0], self.clip_min)
        out[idxs] = _enforce_order(out[idxs])

    def calibrate_by_origin(
        self,
        timestamps: object,
        origins: object,
        y: np.ndarray,
        preds: np.ndarray,
    ) -> np.ndarray:
        """Apply origin-gated causal rolling CQR grouped by unique ``origins``."""
        t_ns = _to_utc_ns(timestamps)
        o_ns = _to_utc_ns(origins)
        y_arr = np.asarray(y, dtype=np.float64)
        p_arr = np.asarray(preds, dtype=np.float64)
        if p_arr.ndim != 2 or p_arr.shape[1] != 3:
            raise ValueError("preds must have shape (n, 3) for [q10, q50, q90].")

        out = p_arr.copy()
        lag_ns = int(self.publication_lag_hours * 3_600 * 1_000_000_000)
        win_ns = int(self.window_days * 86_400 * 1_000_000_000)
        finite_ok = np.isfinite(y_arr) & np.isfinite(p_arr[:, 0]) & np.isfinite(p_arr[:, 2])

        for orig in np.unique(o_ns):
            idxs = np.flatnonzero(o_ns == orig)
            cutoff = int(orig) - lag_ns
            start = cutoff - win_ns
            cal_mask = (t_ns >= start) & (t_ns < cutoff) & finite_ok
            if int(cal_mask.sum()) < self.min_cal_rows:
                continue
            self._adjust_group(
                out,
                idxs,
                p_arr[cal_mask, 0],
                p_arr[cal_mask, 2],
                y_arr[cal_mask],
            )
        return out

    def calibrate_rows(
        self,
        y: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        *,
        window: int,
        active_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast row-windowed causal rolling CQR (Numba-accelerated when available)."""
        y_arr = np.ascontiguousarray(y, dtype=np.float64)
        lo_arr = np.ascontiguousarray(lo, dtype=np.float64)
        hi_arr = np.ascontiguousarray(hi, dtype=np.float64)
        mask = (
            np.ones(y_arr.size, dtype=np.bool_)
            if active_mask is None
            else np.ascontiguousarray(active_mask, dtype=np.bool_)
        )
        kernels = get_kernels()
        if kernels is not None and self.asymmetric and "rolling_conformal_cqr_asym_nb" in kernels:
            return kernels["rolling_conformal_cqr_asym_nb"](
                y_arr,
                lo_arr,
                hi_arr,
                mask,
                int(window),
                self.alpha,
                self.clip_min is not None,
                float(self.clip_min or 0.0),
            )
        # Pure-NumPy fallback (exact parity with Numba kernel).
        out_lo = lo_arr.copy()
        out_hi = hi_arr.copy()
        level = 1.0 - (self.alpha * 0.5 if self.asymmetric else self.alpha)
        for i in range(y_arr.size):
            if not mask[i]:
                continue
            s = max(0, i - int(window))
            m = mask[s:i]
            if int(m.sum()) < max(5, self.min_cal_rows if self.min_cal_rows < window else 5):
                continue
            lo_h, hi_h, y_h = lo_arr[s:i][m], hi_arr[s:i][m], y_arr[s:i][m]
            if self.asymmetric:
                new_lo = lo_arr[i] - _cqr_quantile(lo_h - y_h, level)
                new_hi = hi_arr[i] + _cqr_quantile(y_h - hi_h, level)
            else:
                pad = _cqr_quantile(np.maximum(lo_h - y_h, y_h - hi_h), level)
                new_lo = lo_arr[i] - pad
                new_hi = hi_arr[i] + pad
            if self.clip_min is not None:
                new_lo = max(new_lo, self.clip_min)
            out_lo[i] = new_lo
            out_hi[i] = max(new_hi, new_lo)
        return out_lo, out_hi


class WalkForwardRetrainer:
    """Reusable causal walk-forward retraining harness for quantile models.

    Handles expanding/rolling windows, strict ``origin - publication_lag``
    cutoffs, optional residual anchoring (``y - anchor``), per-fold target
    transforms (cloned fresh every fold to prevent leakage), and optional
    :class:`CausalRollingCQR` post-calibration.
    """

    def __init__(self, config: WalkForwardConfig | None = None) -> None:
        self.config = config or WalkForwardConfig()

    def iter_folds(
        self,
        timestamps: object,
        origins: object,
        y: np.ndarray,
        *,
        eval_start: object,
        eval_end: object,
        anchor: np.ndarray | None = None,
    ) -> Iterator[FoldWindow]:
        """Yield strictly causal :class:`FoldWindow` objects covering ``[eval_start - warmup, eval_end]``."""
        t_ns = _to_utc_ns(timestamps)
        o_ns = _to_utc_ns(origins)
        y_arr = np.asarray(y, dtype=np.float64)
        valid_y = np.isfinite(y_arr)
        if anchor is not None:
            valid_y &= np.isfinite(np.asarray(anchor, dtype=np.float64))

        day_ns = 86_400 * 1_000_000_000
        step_ns = self.config.retrain_every_days * day_ns
        lag_ns = int(self.config.publication_lag_hours * 3_600 * 1_000_000_000)
        start_ns = int(np.datetime64(eval_start, "ns").astype(np.int64)) - (
            self.config.warmup_days * day_ns
        )
        end_ns = int(np.datetime64(eval_end, "ns").astype(np.int64))
        roll_ns = (
            self.config.train_window_days * day_ns
            if self.config.window_mode == "rolling" and self.config.train_window_days is not None
            else None
        )

        fold_idx = 0
        cur = start_ns
        while cur <= end_ns:
            f_end = min(cur + step_ns - 1, end_ns)
            te_mask = (t_ns >= cur) & (t_ns <= f_end)
            if te_mask.any():
                cutoff = int(np.min(o_ns[te_mask])) - lag_ns
                tr_mask = (t_ns < cutoff) & valid_y
                if roll_ns is not None:
                    tr_mask &= t_ns >= cutoff - roll_ns
                if int(tr_mask.sum()) >= self.config.min_train_rows:
                    fold_idx += 1
                    yield FoldWindow(
                        fold_idx=fold_idx,
                        test_start_ns=cur,
                        test_end_ns=f_end,
                        cutoff_ns=cutoff,
                        train_mask=tr_mask,
                        test_mask=te_mask,
                    )
            cur += step_ns

    def run(
        self,
        X: np.ndarray,
        y: np.ndarray,
        timestamps: object,
        origins: object,
        fit_predict_fn: FitPredictFn,
        *,
        eval_start: object,
        eval_end: object,
        anchor: np.ndarray | None = None,
        target_scaler: object | None = None,
        cqr: CausalRollingCQR | None = None,
    ) -> WalkForwardResult:
        """Execute causal walk-forward retraining across all folds."""
        t0 = time.perf_counter()
        X_arr = np.asarray(X)
        y_arr = np.asarray(y, dtype=np.float64)
        anc_arr = np.asarray(anchor, dtype=np.float64) if anchor is not None else None
        preds = np.full((len(y_arr), 3), np.nan, dtype=np.float64)
        n_folds = 0

        for fold in self.iter_folds(
            timestamps,
            origins,
            y_arr,
            eval_start=eval_start,
            eval_end=eval_end,
            anchor=anc_arr,
        ):
            y_tr = y_arr[fold.train_mask]
            if anc_arr is not None:
                y_tr = y_tr - anc_arr[fold.train_mask]

            scaler = copy.deepcopy(target_scaler) if target_scaler is not None else None
            y_fit = scaler.fit_transform(y_tr) if scaler is not None else y_tr
            raw_p = np.asarray(
                fit_predict_fn(X_arr[fold.train_mask], y_fit, X_arr[fold.test_mask]),
                dtype=np.float64,
            )
            if raw_p.ndim == 1:
                raw_p = np.column_stack([raw_p, raw_p, raw_p])
            if scaler is not None:
                raw_p = np.column_stack(
                    [scaler.inverse_transform(raw_p[:, k]) for k in range(3)]
                )
            if anc_arr is not None:
                anc_te = np.nan_to_num(anc_arr[fold.test_mask], nan=0.0)
                raw_p = raw_p + anc_te[:, None]

            preds[fold.test_mask] = _enforce_order(raw_p)
            n_folds += 1

        calibrated = (
            cqr.calibrate_by_origin(timestamps, origins, y_arr, preds)
            if cqr is not None
            else None
        )
        return WalkForwardResult(
            preds_raw=preds,
            preds_calibrated=calibrated,
            n_folds=n_folds,
            elapsed_s=time.perf_counter() - t0,
        )


__all__ = [
    "CausalRollingCQR",
    "FoldWindow",
    "WalkForwardConfig",
    "WalkForwardRetrainer",
    "WalkForwardResult",
]
