"""Unit & integration tests for kalibrium.forecasting."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

import kalibrium.forecasting as kf
from kalibrium.forecasting import (
    CSP,
    ACICQRCalibrator,
    ConformalAutoARIMA,
    ConformalAutoCES,
    ConformalAutoETS,
    ConformalAutoForecast,
    ConformalAutoIntermittent,
    ConformalAutoMFLES,
    ConformalAutoTBATS,
    ConformalAutoTheta,
    ConformalForecast,
    ConformalMSSA,
    ConformalNBEATS,
    ConformalNHITS,
    ConformalSCUM,
    ConformalSeasonalPool,
    ConformalSSA,
    CSPAutoACF,
    CSPPlus,
    CSPUltra,
    RollingQuantile,
    ScaledCQRCalibrator,
    amce,
    audit_batch_counterfactual,
    audit_prefix_causality,
    band_bloat_ratio,
    coverage,
    crps,
    evaluate,
    fva_lead_time,
    interval_score,
    mae,
    mase,
    pinball_loss,
    recency_geb_quantile,
    relative_wis,
    rmse,
    saturation_rate,
    smape,
    wis,
)
from kalibrium.forecasting.causal_audit import certify_causal_conformal


def _synthetic_energy_series(
    n: int = 900,
    *,
    period: int = 24,
    seed: int = 42,
    regime_shift_at: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate heteroscedastic diurnal+weekly series with point mean & true sigma."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    diurnal = np.sin(2.0 * np.pi * t / period)
    weekly = 0.4 * np.cos(2.0 * np.pi * t / (period * 7))
    mean = 100.0 + 35.0 * diurnal + 12.0 * weekly
    # Higher volatility during peak daytime hours.
    sigma = 4.0 + 6.0 * np.maximum(diurnal, 0.0)
    if regime_shift_at is not None:
        sigma = sigma.copy()
        sigma[regime_shift_at:] *= 2.2
    y = mean + rng.normal(0.0, sigma)
    return y, mean, sigma


def test_recency_geb_quantile_monotonic_and_blends_tails() -> None:
    rng = np.random.default_rng(7)
    # Old distribution centered low, recent distribution shifted higher.
    scores = np.concatenate([rng.normal(0.0, 1.0, 200), rng.normal(3.0, 1.0, 80)])
    qs = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
    out = recency_geb_quantile(scores, qs, rho_center=0.985, tail_blend=2.0)
    assert out.shape == qs.shape
    assert out.dtype == np.float64
    assert np.all(np.diff(out) >= 0.0)

    unw = np.quantile(scores, qs)
    # Recency shifts the median upward relative to the unweighted full window.
    assert out[3] > unw[3] + 0.3

    # Passing rho_center=1.0 recovers unweighted empirical quantiles exactly.
    out_unw = recency_geb_quantile(scores, qs, rho_center=1.0, tail_blend=2.0)
    np.testing.assert_allclose(out_unw, unw, atol=1e-12)


def test_scaled_cqr_tightens_bloated_bands_and_is_strictly_causal() -> None:
    y, mean, sigma = _synthetic_energy_series(n=720, seed=11)
    # Nominal 90% true interval (z = 1.64485) vs 3x bloated TSFM-like band.
    z90 = 1.6448536269514722
    lo_true = mean - z90 * sigma
    hi_true = mean + z90 * sigma
    lo_raw = mean - 3.0 * z90 * sigma
    hi_raw = mean + 3.0 * z90 * sigma

    cal = ScaledCQRCalibrator(
        alpha=0.1,
        window=240,
        min_cal=48,
        horizon_lag=0,
        rho_center=0.985,
        tail_blend=2.0,
        asymmetric=True,
    )
    res = cal.calibrate_sequence(y, lo_raw, hi_raw)
    sl = slice(200, None)

    raw_cov = coverage(y[sl], lo_raw[sl], hi_raw[sl])
    cal_cov = coverage(y[sl], res.lo_cal[sl], res.hi_cal[sl])
    bloat_raw = band_bloat_ratio(lo_raw[sl], hi_raw[sl], lo_true[sl], hi_true[sl])
    bloat_cal = band_bloat_ratio(res.lo_cal[sl], res.hi_cal[sl], lo_true[sl], hi_true[sl])

    assert bloat_raw == pytest.approx(3.0, abs=1e-9)
    assert bloat_cal < 1.35
    assert raw_cov > 0.995
    assert saturation_rate(y[sl], lo_raw[sl], hi_raw[sl]) == 1.0
    assert 0.85 <= cal_cov <= 0.95
    assert np.all(res.hi_cal >= res.lo_cal)

    # Strict prefix causality check (both horizon_lag=0 and horizon_lag=24).
    for lag in (0, 24):
        c_lag = ScaledCQRCalibrator(alpha=0.1, window=200, min_cal=36, horizon_lag=lag)
        r_base = c_lag.calibrate_sequence(y, lo_raw, hi_raw)
        y_p, lo_p, hi_p = y.copy(), lo_raw.copy(), hi_raw.copy()
        cut = 420
        y_p[cut:] += 1e5
        lo_p[cut:] -= 1e5
        hi_p[cut:] += 2e5
        r_pert = c_lag.calibrate_sequence(y_p, lo_p, hi_p)
        np.testing.assert_array_equal(r_base.lo_cal[:cut], r_pert.lo_cal[:cut])
        np.testing.assert_array_equal(r_base.hi_cal[:cut], r_pert.hi_cal[:cut])


def test_scaled_cqr_quantile_fan_drops_amce_zero_crossings() -> None:
    y, mean, sigma = _synthetic_energy_series(n=720, seed=21)
    qs = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
    z = np.array([-1.6449, -1.2816, -0.6745, 0.0, 0.6745, 1.2816, 1.6449])
    # 3x bloated quantile fan around mean.
    q_raw = mean[:, None] + 3.0 * sigma[:, None] * z[None, :]

    cal = ScaledCQRCalibrator(window=240, min_cal=48, rho_center=0.985, tail_blend=2.0)
    res = cal.calibrate_quantiles(y, q_raw, qs)
    assert res.q_cal is not None
    assert res.q_raw is not None
    assert res.quantiles is not None

    sl = slice(200, None)
    amce_raw = amce(y[sl], q_raw[sl], qs)
    amce_cal = amce(y[sl], res.q_cal[sl], qs)
    assert amce_cal < amce_raw * 0.45
    assert np.all(np.diff(res.q_cal, axis=1) >= 0.0)  # 0.00% crossings


def test_aci_cqr_adapts_to_regime_shift_and_is_causal() -> None:
    y, mean, sigma = _synthetic_energy_series(n=900, seed=31, regime_shift_at=450)
    z90 = 1.6448536269514722
    # Intentionally under-covering raw intervals after the shift (uses pre-shift sigma).
    lo_raw = mean - z90 * sigma[0]
    hi_raw = mean + z90 * sigma[0]

    aci = ACICQRCalibrator(
        alpha=0.1,
        gamma=0.02,
        window=180,
        min_cal=36,
        horizon_lag=0,
        asymmetric=True,
    )
    res = aci.calibrate_sequence(y, lo_raw, hi_raw)
    assert res.alpha_history is not None
    assert res.alpha_history.shape == (y.size, 2)

    sl_post = slice(520, None)
    cov_raw_post = coverage(y[sl_post], lo_raw[sl_post], hi_raw[sl_post])
    cov_aci_post = coverage(y[sl_post], res.lo_cal[sl_post], res.hi_cal[sl_post])
    assert cov_raw_post < 0.70
    assert 0.84 <= cov_aci_post <= 0.96
    assert np.all(res.hi_cal >= res.lo_cal)

    # Strict prefix causality check with horizon_lag=12.
    aci_lag = ACICQRCalibrator(alpha=0.1, gamma=0.02, window=150, min_cal=30, horizon_lag=12)
    r1 = aci_lag.calibrate_sequence(y, lo_raw, hi_raw)
    y_p, lo_p, hi_p = y.copy(), lo_raw.copy(), hi_raw.copy()
    cut = 600
    y_p[cut:] *= -50.0
    lo_p[cut:] -= 1e4
    hi_p[cut:] += 1e4
    r2 = aci_lag.calibrate_sequence(y_p, lo_p, hi_p)
    np.testing.assert_array_equal(r1.lo_cal[:cut], r2.lo_cal[:cut])
    np.testing.assert_array_equal(r1.hi_cal[:cut], r2.hi_cal[:cut])
    np.testing.assert_array_equal(r1.alpha_history[:cut], r2.alpha_history[:cut])


def test_causal_audit_passes_clean_and_catches_leaky_forecasters() -> None:
    y, _, _ = _synthetic_energy_series(n=200, seed=5)

    def clean_series(arr: np.ndarray, t: int) -> np.ndarray:
        fc = ConformalAutoETS(seasonal_period=24).fit(arr[:t])
        return fc.forecast(h=6, level=[90]).predictions

    cert = certify_causal_conformal(
        predict_series=clean_series,
        y=y,
        predict_batch=lambda batch: [np.array([float(np.mean(row))]) for row in batch],
    )
    assert cert.certified is True
    assert cert.checks["prefix_poisoning"].passed is True
    assert cert.checks["batch_counterfactual"].passed is True

    # Global-scaling leaker: uses full array mean including future values.
    def leaky_prefix(arr: np.ndarray, t: int) -> np.ndarray:
        return np.full(6, float(np.nanmean(arr)))

    chk_leak = audit_prefix_causality(leaky_prefix, y=y)
    assert chk_leak.passed is False

    # Cross-batch leaker: mixes statistics across rows in the same batch.
    def leaky_batch(batch: list[np.ndarray]) -> list[np.ndarray]:
        global_mean = float(np.mean([row[-1] for row in batch]))
        return [np.array([global_mean]) for _ in batch]

    chk_batch = audit_batch_counterfactual(leaky_batch)
    assert chk_batch.passed is False


def test_csp_family_and_auto_acf_on_seasonal_series() -> None:
    y, _, _ = _synthetic_energy_series(n=360, period=24, seed=9)
    train, test = y[:288], y[288:]

    for cls in (CSP, CSPPlus, CSPUltra):
        model = cls(seasonal_period="auto", alpha=0.1, random_state=42)
        model.fit(train)
        assert model.choice_.get("season") in (24, 12, 48, 168, 1)
        pi = model.forecast(h=12, alpha=0.1)
        assert pi.lower.shape == (12,)
        assert np.all(np.isfinite(pi.lower))
        assert np.all(np.isfinite(pi.upper))
        assert np.all(pi.upper >= pi.lower)

        roll = model.run(test, alpha=0.1, batch_size=12)
        cov = coverage(test, roll.lower, roll.upper)
        assert 0.72 <= cov <= 0.99

    # Direct CSPAutoACF, ConformalSeasonalPool, and RollingQuantile sanity checks.
    L = 24
    X_tr = np.column_stack([train[L - k - 1 : L - k - 1 + (train.size - L)] for k in range(L)])
    y_tr = train[L:]
    acf = CSPAutoACF(seasonal_period="auto", alpha=0.1).fit(X_tr, y_tr)
    assert acf.choice_["season"] == 24
    pool = ConformalSeasonalPool().fit(train, seasonal_period=24)
    assert pool is not None
    rq = RollingQuantile(train[:100], maxlen=100)
    assert np.isfinite(rq.quantile(0.5))


def test_conformalforecasting_models_and_polars_panel() -> None:
    y, _, _ = _synthetic_energy_series(n=240, period=24, seed=13)
    train = y[:216]
    h = 12

    models = [
        ConformalAutoForecast(season_length=24),
        ConformalAutoARIMA(season_length=24),
        ConformalAutoETS(seasonal_period=24),
        ConformalAutoTheta(season_length=24),
        ConformalAutoMFLES(season_length=24),
        ConformalAutoTBATS(season_length=24),
        ConformalAutoCES(season_length=24),
        ConformalSCUM(season_length=24),
        ConformalNBEATS(season_length=24),
        ConformalNHITS(season_length=24),
    ]
    for model in models:
        res = model.fit(train).forecast(h=h, level=[80, 90])
        assert res.predictions.shape == (h,)
        assert res.intervals is not None
        assert res.intervals.shape == (h, 2, 2)
        assert np.all(np.isfinite(res.predictions))
        assert np.all(res.intervals[:, 1, :] >= res.intervals[:, 0, :])

    # Univariate SSA (predict API).
    res_ssa = ConformalSSA(season_length=24).fit(train).predict(horizon=h, alpha=0.1)
    assert res_ssa.point.shape == (h,)
    assert np.all(np.isfinite(res_ssa.point))
    assert np.all(res_ssa.upper >= res_ssa.lower)

    # Intermittent demand model on sparse non-negative series.
    rng = np.random.default_rng(19)
    y_sparse = np.where(rng.random(120) < 0.25, rng.integers(1, 8, size=120), 0).astype(float)
    res_int = ConformalAutoIntermittent().fit(y_sparse).forecast(h=6, level=[90])
    assert res_int.predictions.shape == (6,)
    assert np.all(np.isfinite(res_int.predictions))

    # Multivariate SSA on 2-channel coupled series (predict API).
    y_multi = np.column_stack([train, train * 0.5 + 10.0])
    res_mssa = ConformalMSSA(season_length=24).fit(y_multi).predict(horizon=h, alpha=0.1)
    assert res_mssa.point.shape == (h, 2)
    assert np.all(res_mssa.upper >= res_mssa.lower)

    # Polars panel API end-to-end with cross_validation + evaluate.
    start = datetime(2026, 1, 1, tzinfo=UTC)
    n_pts = 160
    rows = []
    for uid, seed in (("BE_SOLAR", 1), ("DE_WIND", 2)):
        ys, _, _ = _synthetic_energy_series(n=n_pts, period=24, seed=seed)
        for i in range(n_pts):
            rows.append({"unique_id": uid, "ds": start + timedelta(hours=i), "y": float(ys[i])})
    df_pl = pl.DataFrame(rows)

    cf = ConformalForecast(
        models=[
            ConformalAutoETS(seasonal_period=24),
            ConformalAutoTheta(season_length=24),
        ],
        freq="h",
        n_jobs=1,
    )
    preds = cf.forecast(df_pl, h=12, level=[80, 90])
    assert isinstance(preds, pl.DataFrame)
    assert preds.height == 24
    assert "ConformalAutoETS-lo-90" in preds.columns

    cv_df = cf.cross_validation(df_pl, h=12, n_windows=2, step_size=12, level=[80, 90])
    assert isinstance(cv_df, pl.DataFrame)
    summary = evaluate(cv_df, train_df=df_pl, season_length=24)
    assert isinstance(summary, pl.DataFrame)
    assert set(("model", "mae", "rmse", "smape", "mase", "wis", "crps")).issubset(summary.columns)
    assert summary.height == 2


def test_metrics_facade_and_calibration_diagnostics() -> None:
    y = np.array([10.0, 12.0, 14.0, 16.0])
    p = np.array([10.0, 11.0, 15.0, 16.0])
    lo = p - 2.0
    hi = p + 2.0
    assert mae(y, p) == pytest.approx(0.5)
    assert rmse(y, p) == pytest.approx(np.sqrt(0.5))
    assert smape(y, p) > 0.0
    assert mase(y, p, np.array([8.0, 10.0, 12.0, 14.0]), season_length=1) == pytest.approx(0.25)
    assert coverage(y, lo, hi) == pytest.approx(1.0)
    assert interval_score(y, lo, hi, alpha=0.1) == pytest.approx(4.0)
    assert pinball_loss(y, p, q=0.5) == pytest.approx(0.25)

    iv = np.stack([lo, hi], axis=1)[:, :, None]
    assert wis(y, iv, p, alphas=[0.1]) > 0.0
    qs = np.array([0.1, 0.5, 0.9])
    q_mat = np.column_stack([lo, p, hi])
    assert crps(y, q_mat, qs) > 0.0
    assert 0.0 <= amce(y, q_mat, qs) <= 1.0

    # Clipped geometric mean relative WIS.
    assert relative_wis([1.0, 4.0], [2.0, 2.0]) == pytest.approx(1.0)
    assert relative_wis([0.001], [10.0], clip=(0.05, 20.0)) == pytest.approx(0.05)

    # Band bloat ratio (2-D panel of 2 series with 3x and 5x bloat -> median 4.0).
    lo_r = np.zeros((2, 4))
    hi_r = np.ones((2, 4))
    lo_b = np.zeros((2, 4))
    hi_b = np.array([[3.0] * 4, [5.0] * 4])
    assert band_bloat_ratio(lo_b, hi_b, lo_r, hi_r) == pytest.approx(4.0)

    # Saturation rate (1 of 2 series saturated).
    y_2d = np.array([[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 5.0]])
    assert saturation_rate(y_2d, lo_r, hi_r, threshold=0.995) == pytest.approx(0.5)

    # FVA lead time helper.
    fva = fva_lead_time(
        np.array([10.0, 20.0, 30.0]),
        np.array([11.0, 19.0, 28.0]),
        np.array([
            [5.0, 8.0, 10.0, 11.0, 13.0, 15.0, 18.0],
            [12.0, 15.0, 17.0, 19.0, 22.0, 25.0, 28.0],
            [20.0, 23.0, 26.0, 28.0, 32.0, 35.0, 39.0],
        ]),
    )
    assert "wql" in fva and "csl_90" in fva

    # Public __all__ completeness.
    assert len(kf.__all__) >= 60
    for name in kf.__all__:
        assert hasattr(kf, name)
