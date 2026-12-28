# Calibration & Conformal

> Probability calibration (temperature, Platt, isotonic), split & CQR conformal prediction, quantile regression averaging (QRA), thresholds, and post-processing pipelines.

- **Namespace:** `kalibrium.uncertainty`
- **Modules:** `6` · **Classes:** `21` · **Functions:** `36` · **Lines:** `3,885`

## Overview

| Module | Lines | Classes | Functions | Summary |
|---|---:|---:|---:|---|
| `kalibrium.calibration` | 945 | 9 | 7 | Probability calibration: temperature, Platt and isotonic scaling. |
| `kalibrium.conformal` | 1138 | 7 | 8 | Conformal prediction: split classification and split / CQR regression. |
| `kalibrium.probabilistic` | 818 | 1 | 16 | Probabilistic forecasting: quantile models, QRA, CRPS, PIT and coverage. |
| `kalibrium.thresholds` | 432 | 1 | 3 | Per-class multiplicative thresholds for multiclass probabilities. |
| `kalibrium.multilabel_thresholds` | 312 | 2 | 2 | Multi-label probability calibration, threshold tuning and label hierarchy. |
| `kalibrium.postprocess` | 240 | 1 | 0 | Composable scikit-learn style post-processing pipeline. |

## `kalibrium.calibration`

Probability calibration: temperature, Platt and isotonic scaling.

*Source:* `src/kalibrium/calibration.py` (945 lines)

### Classes

#### `class BaseCalibrator` — Common ``fit`` / ``transform`` / ``save`` / ``load`` interface.

- `fit(proba, y, classes)`: Fit on a calibration split (never on the training split).
- `transform(proba)`: Return calibrated, row-normalised probabilities.
- `fit_transform(proba, y, classes)`: Fit then transform the same matrix (mostly for reports).
- `save(path)`: Pickle the fitted calibrator and return the written path.
- `load(path)`: Read back a calibrator written by :meth:`save`.

#### `class TemperatureScaler` — Single temperature fitted by minimising the NLL over ``log T``.

#### `class OrdinalTemperatureScaler` — Temperature scaling minimising Ranked Probability Score for ordered classes.

#### `class IsotonicRegressionCalibrator` — Monotonic post-hoc calibrator for continuous scalar regression (arXiv:1807.00263).

- `fit(y_pred, y_true)`: Fit a non-decreasing calibration curve on a held-out calibration split.
- `transform(y_pred)`: Map raw scalar predictions to calibrated values.
- `fit_transform(y_pred, y_true)`: Fit on calibration predictions and return calibrated values.
- `save(path)`: Persist this calibrator via pickle.
- `load(path)`: Reload a pickled :class:`IsotonicRegressionCalibrator`.

#### `class PlattScaler` — One-vs-rest logistic regression on the per-class logit.

#### `class IsotonicCalibrator` — One-vs-rest isotonic regression on the per-class probability.

#### `class BetaCalibrator` — Beta calibration (Kull et al. 2017), one-vs-rest then renormalise.

#### `class VennAbersCalibrator` — Inductive Venn-Abers calibration, binary or one-vs-rest multiclass.

#### `class QuantileIsotonicCalibrator` — Monotone quantile recalibration fitted with binned pinball-loss PAVA.

- `fit(q_pred, y_true)`: Fit the monotone quantile map on a held-out calibration split.
- `predict(q_pred)`: Map new predicted quantiles to recalibrated quantiles.
- `fit_predict(q_pred, y_true)`: Fit then predict on the same calibration predictions.

### Functions

- **`expected_calibration_error(y_true, proba, classes, n_bins, strategy, kind)`**: Expected calibration error of a multiclass probability matrix.
- **`max_calibration_error(y_true, proba, classes, n_bins, strategy, kind)`**: Largest calibration gap over the non-empty bins (MCE).
- **`reliability_curve(y_true, proba, classes, n_bins, strategy)`**: Top-label reliability curve.
- **`brier_score(y_true, proba, classes)`**: Multiclass Brier score: mean squared error against the one-hot target.
- **`spiegelhalter_test(y_true_binary, p)`**: Spiegelhalter's z statistic and its two-sided p-value.
- **`calibration_report(y_true, proba, classes, n_bins, strategy)`**: One-dict calibration summary used by the CLI and the store.
- **`beta_features(proba)`**: Return the ``[ln p, -ln(1-p)]`` design matrix per class, shape ``(n, k, 2)``.

## `kalibrium.conformal`

Conformal prediction: split classification and split / CQR regression.

*Source:* `src/kalibrium/conformal.py` (1138 lines)

### Classes

#### `class SplitConformalClassifier` — Split-conformal prediction sets for a pre-fitted multiclass model.

- `conformalize(proba_cal, y_cal, classes)`: Calibrate the threshold(s) on a held-out split.
- `predict_set(proba)`: Boolean ``(n, n_classes)`` membership matrix.
- `label_sets(proba)`: Prediction sets as lists of class labels (CLI friendly).
- `fit(proba_cal, y_cal, classes)`: Scikit-learn style alias for :meth:`conformalize`.
- `save(path)`: Pickle the fitted conformal predictor to *path*.
- `load(path)`: Reload a pickled :class:`SplitConformalClassifier`.

#### `class RPSOrdinalConformal` — Split ordinal conformal predictor using Ranked Probability Score (arXiv:2606.24959).

- `conformalize(proba_cal, y_cal, classes)`: Fit RPS conformity thresholds on a held-out calibration split.
- `predict_set(proba)`: Return boolean ``(n, K)`` prediction sets for ordered classes.
- `label_sets(proba)`: Prediction sets as lists of ordered class labels.
- `fit(proba_cal, y_cal, classes)`: Scikit-learn style alias for :meth:`conformalize`.
- `save(path)`: Pickle the fitted ordinal conformal predictor to *path*.
- `load(path)`: Reload a pickled :class:`RPSOrdinalConformal`.

#### `class SplitConformalRegressor` — Split conformal on absolute residuals, with a symmetric interval.

- `conformalize(y_pred_cal, y_cal)`: Calibrate ``qhat`` on the absolute residuals of a held-out split.
- `predict_interval(y_pred)`: Return ``(lower, upper)`` for each point prediction.
- `fit(y_pred_cal, y_cal)`: Scikit-learn style alias for :meth:`conformalize`.
- `predict(y_pred)`: Scikit-learn style alias for :meth:`predict_interval`.
- `save(path)`: Pickle the fitted regressor to *path*.
- `load(path)`: Reload a pickled :class:`SplitConformalRegressor`.

#### `class ConformalizedQuantileRegressor` — CQR with optional asymmetric, normalized, clipped and Mondrian modes.

- `conformalize(q_lo_cal, q_hi_cal, y_cal, groups)`: Calibrate threshold(s) on a held-out, non-overlapping calibration split.
- `predict_interval(q_lo, q_hi, groups)`: Return the conformalized ``(lower, upper)`` interval.
- `fit(q_lo_cal, q_hi_cal, y_cal, groups)`: Scikit-learn style alias for :meth:`conformalize`.
- `predict(q_lo, q_hi, groups)`: Scikit-learn style alias for :meth:`predict_interval`.
- `save(path)`: Pickle the fitted CQR predictor to *path*.
- `load(path)`: Reload a pickled :class:`ConformalizedQuantileRegressor`.

#### `class ConformalPIDRegressor` — Online PID / adaptive conformal interval-width controller.

- `observe(y_true, q_lo, q_hi)`: Feed realised targets and base intervals into the controller.
- `predict_interval(q_lo, q_hi)`: Return base intervals widened or tightened by the current offset.
- `save(path)`: Pickle the online PID state to *path*.
- `load(path)`: Reload a pickled :class:`ConformalPIDRegressor`.

#### `class WeightedConformalRegressor` — Split conformal regressor with optional calibration sample weights.

- `conformalize(y_pred_cal, y_cal, weights)`: Calibrate absolute residuals with optional per-row weights.
- `predict_interval(y_pred)`: Return symmetric ``(lower, upper)`` weighted-conformal intervals.
- `fit(y_pred_cal, y_cal, weights)`: Scikit-learn style alias for :meth:`conformalize`.
- `predict(y_pred)`: Scikit-learn style alias for :meth:`predict_interval`.
- `save(path)`: Pickle the calibrated weighted regressor to *path*.
- `load(path)`: Reload a pickled :class:`WeightedConformalRegressor`.

#### `class EnsembleConformalQuantileRegressor` — EnCQR-style ensemble CQR aggregating member quantile forecasts.

- `conformalize(q_lo_cal, q_hi_cal, y_cal, groups)`: Aggregate ensemble bounds and calibrate CQR on a held-out split.
- `predict_interval(q_lo, q_hi, groups)`: Aggregate ensemble bounds and return the CQR interval.
- `fit(q_lo_cal, q_hi_cal, y_cal, groups)`: Scikit-learn style alias for :meth:`conformalize`.
- `predict(q_lo, q_hi, groups)`: Scikit-learn style alias for :meth:`predict_interval`.
- `save(path)`: Pickle the fitted ensemble CQR predictor to *path*.
- `load(path)`: Reload a pickled :class:`EnsembleConformalQuantileRegressor`.

### Functions

- **`conformal_quantile(scores, alpha)`**: Finite-sample corrected quantile of the calibration scores.
- **`rps_scores(proba)`**: Ranked Probability Score conformity matrix ``(n, K)`` for ordered classes.
- **`weighted_conformal_quantile(scores, alpha, weights)`**: Weighted conformal quantile for non-exchangeable calibration samples.
- **`coverage_metrics(sets, y_true, classes)`**: Marginal coverage, mean set size, empty rate and singleton rate.
- **`per_class_coverage(sets, y_true, classes)`**: Class-conditional coverage, one row per class.
- **`size_stratified_coverage(sets, y_true, classes)`**: Coverage per observed set size (MAPIE's size-stratified coverage).
- **`interval_metrics(y, lo, hi)`**: Empirical coverage and mean width of a regression interval.
- **`coverage_curve(proba_cal, y_cal, proba_test, y_test, classes, levels, score, randomized, seed)`**: Empirical coverage and set size over a grid of confidence levels.

## `kalibrium.probabilistic`

Probabilistic forecasting: quantile models, QRA, CRPS, PIT and coverage.

*Source:* `src/kalibrium/probabilistic.py` (818 lines)

### Classes

#### `class QuantileRegressionAveraging` — QRA meta-model: linearly combine member quantiles per target level.

- `fit(member_preds, y, quantiles)`: Learn one quantile regressor per target level.
- `predict(member_preds)`: Predict every quantile for new member predictions.
- `coef_frame()`: One row per member and target level.

### Functions

- **`catboost_quantile_params(quantiles, iterations, learning_rate)`**: CatBoost ``MultiQuantile`` parameters (one model, all levels).
- **`lightgbm_quantile_params(quantiles, learning_rate)`**: LightGBM quantile parameters (one model per level, horizon list).
- **`xgboost_quantile_params(quantiles, learning_rate)`**: XGBoost quantile parameters (one model per level).
- **`fix_quantile_crossing(q_preds, method)`**: Enforce non-decreasing predictions across quantile levels.
- **`crps_from_quantiles(y, q_preds, quantiles)`**: Approximate CRPS from a quantile grid.
- **`pinball_by_quantile(y, q_preds, quantiles)`**: Pinball loss, observed coverage and bias per quantile level.
- **`interval_score(y, lo, hi, alpha)`**: Mean Winkler interval score (width plus outside penalties).
- **`pit_values(y, q_preds, quantiles)`**: Probability integral transform from the predicted quantile function.
- **`quantile_reliability(y, q_preds, quantiles)`**: Nominal level versus empirical ``P(y <= q_pred)``.
- **`coverage_by_group(y, lo, hi, groups)`**: Empirical coverage and width of ``[lo, hi]`` per group.
- **`grouped_quantile_metrics(frame, y_col, q_cols, quantiles, group_col, alpha)`**: Per-group quantile forecast diagnostics for time-series slices.
- **`quantile_metrics_report(y, q_preds, quantiles)`**: One dictionary with every quantile-forecast diagnostic.
- **`entropy(proba, normalize)`**: Shannon entropy of each row (nats), optionally divided by ``log K``.
- **`margin(proba)`**: Difference between the top-1 and top-2 probabilities.
- **`top_k_confidence(proba, k)`**: Sum of the ``k`` largest class probabilities.
- **`predictive_summary(proba, classes)`**: One row per observation: predicted class, confidence, margin, entropy.

## `kalibrium.thresholds`

Per-class multiplicative thresholds for multiclass probabilities.

*Source:* `src/kalibrium/thresholds.py` (432 lines)

### Classes

#### `class ThresholdOptimizer` — Scikit-learn style per-class multiplicative threshold optimizer.

- `fit(proba, y, classes)`: Fit per-class thresholds on held-out probabilities and labels.
- `decision_function(proba)`: Return threshold-rescaled scores before argmax.
- `predict(proba)`: Predict class labels using the fitted multiplicative thresholds.
- `fit_predict(proba, y, classes)`: Fit thresholds and predict on the same probability matrix.
- `score(proba, y)`: Evaluate the configured objective metric on predicted labels.
- `to_dict()`: Serialise optimizer configuration and learned thresholds to JSON-safe dict.
- `from_dict(payload)`: Restore a fitted optimizer from :meth:`to_dict`.
- `save(path)`: Pickle the optimizer to disk.
- `load(path)`: Load a pickled :class:`ThresholdOptimizer`.

### Functions

- **`predict_with_thresholds(proba, classes, thresholds)`**: Predict ``argmax(proba / thresholds)`` and return the original class labels.
- **`threshold_vector(thresholds, classes)`**: Expand a threshold mapping or sequence to one positive float per class.
- **`optimize_class_thresholds(y_true, proba, classes, metric, n_trials, bounds, seed)`**: Maximise a metric over per-class multiplicative thresholds.

## `kalibrium.multilabel_thresholds`

Multi-label probability calibration, threshold tuning and label hierarchy.

*Source:* `src/kalibrium/multilabel_thresholds.py` (312 lines)

### Classes

#### `class MultilabelPlattCalibrator` — Independent per-label Platt scaling for multi-label probabilities.

- `fit(proba_cal, y_cal)`: Fit per-label Platt slopes and intercepts on a calibration slice.
- `transform(proba)`: Apply the learned per-label Platt curves to a probability matrix.
- `to_dict()`: Serialise Platt parameters to a JSON-safe dict.
- `from_dict(payload)`: Restore a calibrator from a dict written by :meth:`to_dict`.

#### `class MultilabelThresholdOptimizer` — Scikit-learn style per-label binary threshold optimizer with optional hierarchy.

- `fit(proba, y, classes)`: Tune per-label F1 thresholds on held-out multi-label probabilities.
- `predict_proba(proba)`: Return probability matrix after optional parent/child hierarchy clamping.
- `predict(proba)`: Return binary multi-hot indicator predictions using fitted thresholds.
- `fit_predict(proba, y, classes)`: Tune thresholds and binarise *proba* in one step.
- `to_dict()`: Serialise tuned thresholds and hierarchy settings to a plain dict.
- `from_dict(payload)`: Restore an optimizer from :meth:`to_dict`.
- `save(path)`: Pickle the optimizer to disk.
- `load(path)`: Load a pickled :class:`MultilabelThresholdOptimizer`.

### Functions

- **`tune_multilabel_thresholds(y_true, proba, *, grid, low, high, min_support, fallback)`**: Tune one decision threshold per label to maximise per-label F1.
- **`apply_label_hierarchy(proba, label_names, hierarchy)`**: Clamp every child probability below its parent: ``p(child) <= p(parent)``.

## `kalibrium.postprocess`

Composable scikit-learn style post-processing pipeline.

*Source:* `src/kalibrium/postprocess.py` (240 lines)

### Classes

#### `class PostProcessingPipeline` — Composable ``calibrator -> thresholds -> conformal`` estimator pipeline.

- `fit(proba_cal, y_cal, classes, *, proba_thresh, y_thresh)`: Fit calibration, optional thresholds, and optional conformal sets.
- `predict_proba_raw(proba)`: Apply calibration when enabled, without requiring full pipeline fit.
- `predict_proba(proba)`: Return calibrated probabilities (or validated input when uncalibrated).
- `predict(proba)`: Predict class labels via thresholds when fitted, else calibrated argmax.
- `predict_set(proba)`: Return boolean conformal prediction set matrix ``(n, K)``.
- `predict_label_sets(proba)`: Return conformal prediction sets as lists of class labels.
- `evaluate(proba, y_true)`: Score classification, probability calibration, and optional conformal coverage.
- `save(path)`: Pickle the fitted post-processing pipeline to disk.
- `load(path)`: Reload a pickled :class:`PostProcessingPipeline`.

