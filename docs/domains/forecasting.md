# Probabilistic Forecasting & Recalibration

> Distribution-free conformal time-series forecasting (AutoARIMA, AutoETS, AutoTheta, AutoMFLES, AutoTBATS, AutoCES, SCUM, intermittent, N-BEATS/N-HiTS, MSSA), Conformal Seasonal Pools (CSP/CSP+/CSP-Ultra), causal leakage audit, ForecastZero recalibration (Scaled CQR, ACI-CQR, recency-GEB quantiles), and calibration benchmark metrics.

- **Namespace:** `kalibrium.forecasting`
- **Modules:** `4` · **Classes:** `3` · **Functions:** `5` · **Lines:** `1,138`

## Overview

| Module | Lines | Classes | Functions | Summary |
|---|---:|---:|---:|---|
| `kalibrium.forecasting` | 184 | 0 | 0 | Probabilistic time-series forecasting, conformal pools, causal audit & recalibration. |
| `kalibrium.forecasting.recalibration` | 700 | 3 | 1 | Causal probabilistic recalibration wrappers for time-series forecasters. |
| `kalibrium.forecasting.metrics` | 226 | 0 | 4 | Probabilistic forecasting and FM-ConformalBench evaluation metrics. |
| `kalibrium.forecasting.causal_audit` | 28 | 0 | 0 | Causal Conformal Forecasting certification and temporal leakage audit suite. |

## `kalibrium.forecasting`

Probabilistic time-series forecasting, conformal pools, causal audit & recalibration.

*Source:* `src/kalibrium/forecasting/__init__.py` (184 lines)

## `kalibrium.forecasting.recalibration`

Causal probabilistic recalibration wrappers for time-series forecasters.

*Source:* `src/kalibrium/forecasting/recalibration.py` (700 lines)

### Classes

#### `class RecalibrationResult` — Output container for causal interval and quantile-fan recalibration.

#### `class ScaledCQRCalibrator` — Strictly causal online rolling Scaled Conformalized Quantile Regression.

- `calibrate_sequence(y, lo, hi)`: Run strictly causal online rolling Scaled CQR over a 1-D series.
- `calibrate_quantiles(y, q_preds, quantiles)`: Causally recalibrate a full quantile fan and guarantee zero crossings.

#### `class ACICQRCalibrator` — Strictly causal Adaptive Conformal Inference (ACI) + Scaled CQR.

- `calibrate_sequence(y, lo, hi)`: Run strictly causal online ACI + Scaled CQR over a 1-D series.

### Functions

- **`recency_geb_quantile(scores, quantiles, rho_center, tail_blend)`**: Estimate quantiles combining recency-weighted center with stabilized tails.

## `kalibrium.forecasting.metrics`

Probabilistic forecasting and FM-ConformalBench evaluation metrics.

*Source:* `src/kalibrium/forecasting/metrics.py` (226 lines)

### Functions

- **`amce(y_true, q_preds, quantiles)`**: Compute Average Marginal Calibration Error (AMCE) over quantile levels.
- **`relative_wis(wis_model, wis_baseline, clip)`**: Compute clipped geometric-mean Relative WIS across a panel of series.
- **`band_bloat_ratio(lo, hi, lo_ref, hi_ref)`**: Compute median ratio of predicted interval widths against a reference.
- **`saturation_rate(y_true, lo, hi, threshold)`**: Fraction of series (2-D) or indicator (1-D) with coverage ``>= threshold``.

## `kalibrium.forecasting.causal_audit`

Causal Conformal Forecasting certification and temporal leakage audit suite.

*Source:* `src/kalibrium/forecasting/causal_audit.py` (28 lines)

