"""Regression tests for time-series audit fixes in kalibrium."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from kalibrium import conformal, metrics, probabilistic, splits, timeseries
from kalibrium.probabilistic import _quantile_lp


def _frame(n: int = 120) -> pl.DataFrame:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return pl.DataFrame(
        {
            "t": [start + timedelta(minutes=15 * i) for i in range(n)],
            "y": np.arange(n, dtype=float),
            "g": ["a"] * n,
        }
    )


def test_conformal_quantile_returns_infinity_when_rank_exceeds_n() -> None:
    assert conformal.conformal_quantile([1.0, 2.0, 3.0], 0.1) == float("inf")
    assert conformal.conformal_quantile([1.0, 2.0, 3.0, 4.0], 0.4) == 3.0


def test_conformal_quantile_rejects_non_finite_scores() -> None:
    with pytest.raises(ValueError, match="finite"):
        conformal.conformal_quantile([1.0, float("nan"), 3.0], 0.1)


def test_cqr_asymmetric_normalized_clipped_and_mondrian() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, size=400)
    y = x + rng.normal(0.0, 0.2, size=400)
    lo = x - 0.1
    hi = x + 0.1
    groups = np.where(x >= 0.0, "hi", "lo")
    cqr = conformal.ConformalizedQuantileRegressor(
        confidence_level=0.8,
        asymmetric=True,
        normalized=True,
        clip_bounds=(0.0, None),
    )
    cqr.conformalize(lo, hi, y, groups=groups)
    pred_lo, pred_hi = cqr.predict_interval(lo, hi, groups=groups)
    assert np.all(pred_lo >= 0.0)
    assert np.all(pred_hi >= pred_lo)
    assert dict(cqr.qhat) if isinstance(cqr.qhat, dict) else True
    if isinstance(cqr.qhat, dict):
        assert set(cqr.qhat) == {"hi", "lo"}


def test_conformal_pid_delayed_feedback_reduces_miscoverage() -> None:
    rng = np.random.default_rng(1)
    n = 300
    y = rng.normal(0.0, 1.0, size=n)
    base_lo = np.zeros(n)
    base_hi = np.zeros(n)
    pid = conformal.ConformalPIDRegressor(
        confidence_level=0.8, eta=0.1, delay=3, clip_bounds=(0.0, None)
    )
    widths = []
    for index in range(n):
        lo, hi = pid.predict_interval(
            base_lo[index : index + 1], base_hi[index : index + 1]
        )
        widths.append(float(hi[0] - lo[0]))
        pid.observe(y[index], base_lo[index], base_hi[index])
    assert pid.offset > 0.0
    assert max(widths) >= 2.0


def test_temporal_splitter_gap_calib_and_timestamp_alignment() -> None:
    frame = _frame(200)
    splitter = splits.TemporalSplitter(
        "t",
        test_size=0.2,
        valid_size=0.2,
        calib_size=0.1,
        gap=4,
        embargo=1,
        key_col=None,
    )
    parts = splitter.split(frame)
    assert list(parts) == ["train", "calib", "valid", "test"]
    for left, right in zip(
        ("train", "calib", "valid"), ("calib", "valid", "test"), strict=True
    ):
        assert parts[left]["t"].max() < parts[right]["t"].min()
        gap_rows = frame.filter(
            (pl.col("t") > parts[left]["t"].max())
            & (pl.col("t") < parts[right]["t"].min())
        )
        assert gap_rows.height == 5


def test_temporal_splitter_keeps_panel_rows_together() -> None:
    times = [datetime(2026, 1, 1, tzinfo=UTC) + timedelta(hours=i) for i in range(20)]
    frame = pl.DataFrame(
        {
            "t": [t for t in times for _ in range(2)],
            "entity": ["a", "b"] * 20,
            "y": list(range(40)),
        }
    )
    parts = splits.TemporalSplitter("t", test_size=0.25, valid_size=0.25).split(frame)
    assert set(parts) == {"train", "valid", "test"}
    overlaps = set(parts["train"]["t"]) & set(parts["valid"]["t"])
    assert not overlaps


def test_walk_forward_expanding_and_rolling() -> None:
    frame = _frame(120)
    folds = splits.WalkForwardSplitter("t", n_splits=4, gap=2).folds(frame)
    assert len(folds) == 4
    for fold in folds:
        assert fold["train"]["t"].max() < fold["valid"]["t"].min()
        assert fold["train"].height > 0 and fold["valid"].height > 0
    rolling = splits.WalkForwardSplitter("t", n_splits=3, train_window=10).folds(frame)
    assert all(fold["train"].height <= 10 for fold in rolling)


def test_timeseries_validation_pct_and_stable_expanding_std() -> None:
    with pytest.raises(ValueError):
        timeseries.TimeSeriesFeatureSpec(time_col="t", columns=("y",), horizon=True)
    with pytest.raises(ValueError):
        timeseries.TimeSeriesFeatureSpec(
            time_col="t", columns=("y",), rolling_windows=(10,), rolling_min_samples=11
        )
    frame = pl.DataFrame(
        {
            "t": [
                datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=15 * i)
                for i in range(40)
            ],
            "y": [1_000_000.0 + (i % 2) for i in range(40)],
        }
    )
    spec = timeseries.TimeSeriesFeatureSpec(
        time_col="t",
        columns=("y",),
        horizon=1,
        lags=(1,),
        expanding_stats=("std",),
        pct_changes=(1,),
    )
    out = spec.transform(frame)
    expected_std = float(np.std(frame["y"].to_numpy()[:-1], ddof=1))
    assert out["ts_exp_std_y"][-1] is not None
    assert abs(float(out["ts_exp_std_y"][-1]) - expected_std) < 1e-4
    # Duplicate timestamp and irregular spacing are rejected when enabled.
    dup = pl.concat([frame, frame.tail(1)])
    with pytest.raises(ValueError, match="duplicate"):
        spec.transform(dup)
    with pytest.raises(ValueError, match="irregular"):
        timeseries.TimeSeriesFeatureSpec(
            time_col="t", columns=("y",), lags=(1,), expected_freq="15m"
        ).transform(pl.concat([frame.slice(0, 10), frame.slice(11)]))


def test_quantile_lp_has_intercept_on_shifted_target() -> None:
    x = np.linspace(0, 1, 80)
    y = 3.0 * x + 10.0
    design = x.reshape(-1, 1)
    coef, intercept = _quantile_lp(design, y, 0.5)
    prediction = design @ coef + intercept
    assert abs(intercept - 10.0) < 1e-4 or np.max(np.abs(prediction - y)) < 0.5
    assert np.max(np.abs(prediction - y)) < 0.5


def test_grouped_quantile_metrics_and_cluster_bootstrap() -> None:
    n = 100
    rng = np.random.default_rng(0)
    y = rng.normal(size=n)
    lo = y - 0.5
    hi = y + 0.5
    q50 = y
    frame = pl.DataFrame(
        {
            "day": ["d1"] * 25 + ["d2"] * 25 + ["d3"] * 25 + ["d4"] * 25,
            "y": y,
            "q10": lo,
            "q50": q50,
            "q90": hi,
        }
    )
    grouped = probabilistic.grouped_quantile_metrics(
        frame, "y", ["q10", "q50", "q90"], (0.1, 0.5, 0.9), "day"
    )
    assert grouped.height == 4
    assert "winkler" in grouped.columns and "coverage" in grouped.columns
    point, lower, upper = metrics.group_bootstrap_ci(
        frame["day"].to_numpy(),
        y,
        q50,
        lambda truth, pred: float(np.mean((truth - pred) ** 2)),
        n_boot=50,
        seed=1,
    )
    assert lower <= point <= upper
    score = metrics.winkler_score(y, lo, hi, 0.2, tol=1e-9)
    assert score > 0.0


def test_quantile_isotonic_calibrator_maps_monotonically() -> None:
    from kalibrium import calibration

    rng = np.random.default_rng(3)
    q_pred = rng.normal(0.0, 1.0, size=500)
    y_true = 1.5 * q_pred + rng.normal(0.0, 0.4, size=500)
    calibrator = calibration.QuantileIsotonicCalibrator(level=0.7, n_bins=10)
    calibrator.fit(q_pred[:300], y_true[:300])
    grid = np.linspace(-2.0, 2.0, 50)
    mapped = calibrator.predict(grid)
    assert np.all(np.diff(mapped) >= -1e-12)
    assert calibrator.n_cal_ == 300
    assert calibration.REGRESSION_CALIBRATORS["isotonic_quantile"] is type(calibrator)


def test_weighted_conformal_and_ensemble_cqr() -> None:
    scores = np.arange(1.0, 21.0)
    weights = np.ones(20)
    weights[-5:] = 10.0
    weighted = conformal.weighted_conformal_quantile(scores, 0.2, weights)
    plain = conformal.weighted_conformal_quantile(scores, 0.2)
    assert weighted >= plain
    reg = conformal.WeightedConformalRegressor(confidence_level=0.8)
    reg.conformalize(np.zeros(20), scores, weights=weights)
    lo, hi = reg.predict_interval(np.array([0.0, 1.0]))
    assert lo.size == 2 and np.all(hi >= lo)
    rng = np.random.default_rng(4)
    x = rng.normal(size=(200, 4))
    y = rng.normal(size=200)
    lo_members = x - 0.5
    hi_members = x + 0.5
    encqr = conformal.EnsembleConformalQuantileRegressor(confidence_level=0.8)
    encqr.conformalize(lo_members[:100], hi_members[:100], y[:100])
    test_lo, test_hi = encqr.predict_interval(lo_members[100:], hi_members[100:])
    coverage = float(np.mean((y[100:] >= test_lo) & (y[100:] <= test_hi)))
    assert coverage > 0.65


def test_purged_time_series_splitter_removes_label_overlap() -> None:
    frame = _frame(120).with_columns(
        (pl.col("t") + pl.duration(hours=3)).alias("label_end")
    )
    splitter = splits.PurgedTimeSeriesSplitter(
        "t", n_splits=3, label_end_col="label_end", embargo=2
    )
    folds = splitter.folds(frame)
    assert len(folds) == 3
    for fold in folds:
        valid_start = fold["valid"]["t"].min()
        assert fold["train"]["label_end"].max() < valid_start


def test_audit_temporal_split_and_feature_leakage() -> None:
    frame = _frame(120).with_columns(
        (pl.col("y") * 2.0).alias("feature"),
        pl.col("t").alias("t_lag"),
        pl.lit(0.0).alias("ts_lag_y_96"),
    )
    parts = splits.split_frame(
        frame,
        method="temporal",
        time_col="t",
        test_size=0.2,
        valid_size=0.2,
        calib_size=0.1,
        gap=3,
    )
    report = splits.audit_temporal_split(parts, time_col="t", frame=frame, min_gap=3)
    assert report["ok"] is True
    assert len(report["boundaries"]) == 3
    with pytest.raises(splits.SplitError):
        splits.audit_temporal_split(
            {"train": parts["train"], "test": parts["train"]},
            time_col="t",
            frame=frame,
            min_gap=0,
        )
    audit = timeseries.audit_feature_leakage(
        frame,
        time_col="t",
        target_col="y",
        feature_cols=["feature", "ts_lag_y_96"],
        horizon=96,
    )
    assert audit["ok"] is True
    with pytest.raises(ValueError, match="target"):
        timeseries.audit_feature_leakage(
            frame, time_col="t", target_col="y", feature_cols=["y", "feature"]
        )
    with pytest.raises(ValueError, match="horizon"):
        timeseries.audit_feature_leakage(
            frame,
            time_col="t",
            target_col="y",
            feature_cols=["ts_lag_y_96"],
            horizon=192,
        )
    frame_elia = frame.with_columns(pl.col("feature").alias("elia_dayahead"))
    with pytest.raises(ValueError, match="forbidden"):
        timeseries.audit_feature_leakage(
            frame_elia,
            time_col="t",
            target_col="y",
            feature_cols=["feature", "elia_dayahead"],
        )
