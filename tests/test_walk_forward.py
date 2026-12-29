"""Unit tests for causal walk-forward retraining and asymmetric rolling CQR."""

from __future__ import annotations

import numpy as np
import pytest

from kalibrium.training import (
    CausalRollingCQR,
    WalkForwardConfig,
    WalkForwardRetrainer,
)
from kalibrium.transforms import ArcsinhScaler, JohnsonSUScaler


def _synthetic_frame(n_days: int = 80) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    start = np.datetime64("2026-01-01T00:00:00", "ns")
    ts = start + np.arange(n_days * 24, dtype=np.int64) * np.timedelta64(1, "h")
    # Daily origin at previous day 14:00 UTC.
    day_idx = np.arange(n_days * 24, dtype=np.int64) // 24
    origins = start + day_idx * np.timedelta64(1, "D") - np.timedelta64(10, "h")
    rng = np.random.default_rng(7)
    x = rng.normal(size=(ts.size, 2))
    # Strongly skewed noise to exercise asymmetric tail calibration.
    noise = rng.exponential(scale=12.0, size=ts.size) - 8.0
    y = 50.0 + 10.0 * x[:, 0] + noise
    return x, y, ts, origins


def test_iter_folds_enforces_strict_publication_lag_and_rolling_window() -> None:
    _, y, ts, origins = _synthetic_frame(60)
    cfg = WalkForwardConfig(
        retrain_every_days=10,
        window_mode="rolling",
        train_window_days=20,
        publication_lag_hours=2.0,
        min_train_rows=24 * 10,
    )
    wf = WalkForwardRetrainer(cfg)
    folds = list(wf.iter_folds(ts, origins, y, eval_start="2026-02-01", eval_end="2026-02-25"))
    assert len(folds) == 3
    t_ns = ts.astype(np.int64)
    for fold in folds:
        assert np.all(t_ns[fold.train_mask] < fold.cutoff_ns)
        # Rolling window bounds oldest training row.
        oldest = int(t_ns[fold.train_mask].min())
        assert oldest >= fold.cutoff_ns - 20 * 86_400 * 1_000_000_000


def test_walk_forward_retrainer_with_anchor_transforms_and_asym_cqr() -> None:
    X, y, ts, origins = _synthetic_frame(80)
    anchor = np.full(len(y), 50.0)

    def constant_quantiles(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
        qs = np.quantile(y_tr, [0.1, 0.5, 0.9])
        return np.tile(qs, (len(X_te), 1))

    cqr = CausalRollingCQR(
        alpha=0.2,
        window_days=21,
        publication_lag_hours=2.0,
        asymmetric=True,
        min_cal_rows=24 * 5,
    )
    wf = WalkForwardRetrainer(
        WalkForwardConfig(
            retrain_every_days=14,
            publication_lag_hours=2.0,
            min_train_rows=24 * 14,
            warmup_days=14,
        )
    )
    for scaler in (ArcsinhScaler(), JohnsonSUScaler(robust=True)):
        res = wf.run(
            X,
            y,
            ts,
            origins,
            constant_quantiles,
            eval_start="2026-02-15",
            eval_end="2026-03-15",
            anchor=anchor,
            target_scaler=scaler,
            cqr=cqr,
        )
        assert res.n_folds >= 3
        assert res.preds_calibrated is not None
        ok = np.isfinite(res.preds_calibrated[:, 0])
        assert ok.any()
        assert np.all(res.preds_calibrated[ok, 0] <= res.preds_calibrated[ok, 1])
        assert np.all(res.preds_calibrated[ok, 1] <= res.preds_calibrated[ok, 2])


def test_causal_rolling_cqr_rows_allows_negative_values() -> None:
    rng = np.random.default_rng(123)
    n = 300
    y = rng.normal(loc=-20.0, scale=15.0, size=n)
    lo = np.full(n, -25.0)
    hi = np.full(n, -15.0)
    cqr = CausalRollingCQR(alpha=0.2, window_days=1, asymmetric=True, min_cal_rows=20, clip_min=None)
    new_lo, new_hi = cqr.calibrate_rows(y, lo, hi, window=100)
    # Must expand into negative territory (no forced clamp to 0.0).
    assert new_lo[-1] < -25.0
    assert np.all(new_hi >= new_lo)
    cov = np.mean((y[120:] >= new_lo[120:]) & (y[120:] <= new_hi[120:]))
    assert cov == pytest.approx(0.80, abs=0.12)
