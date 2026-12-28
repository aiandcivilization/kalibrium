# Evaluation & Metrics

> Classification, ordinal, regression, and probabilistic metrics, paired bootstrap confidence intervals, and multi-stage cascade benchmarking.

- **Namespace:** `kalibrium.eval`
- **Modules:** `4` · **Classes:** `8` · **Functions:** `20` · **Lines:** `2,844`

## Overview

| Module | Lines | Classes | Functions | Summary |
|---|---:|---:|---:|---|
| `ml_tool.evaluation` | 534 | 0 | 4 | Per-split evaluation: metrics, confusion, calibration and the split folder. |
| `ml_tool.metrics` | 811 | 0 | 12 | Classification, ordinal, probabilistic, regression and grouped metrics. |
| `ml_tool.bootstrap_stats` | 140 | 0 | 3 | Bootstrap confidence intervals for classification metrics. |
| `ml_tool.pipeline_benchmark` | 1359 | 8 | 1 | Benchmark a multi-stage cascade instead of a single model. |

## `ml_tool.evaluation`

Per-split evaluation: metrics, confusion, calibration and the split folder.

*Source:* `src/ml_tool/evaluation.py` (534 lines)

### Functions

- **`toon_text(payload)`**: Encode a payload as TOON, after making every value JSON-safe.
- **`evaluate_split(directory, *, split, y_true, y_pred, proba, classes, proba_classes, group, task, n_bins...)`**: Score one split and write its proof folder.
- **`split_metrics_frame(summary)`**: Flatten one :func:`evaluate_split` result into a metric table row.
- **`build_run_toon(store, run_ref)`**: Rebuild ``toon/run.toon`` for a run that predates the TOON reports.

## `ml_tool.metrics`

Classification, ordinal, probabilistic, regression and grouped metrics.

*Source:* `src/ml_tool/metrics.py` (811 lines)

### Functions

- **`classification_metrics(y_true, y_pred, labels)`**: Score a hard-label classifier.
- **`per_class_metrics(y_true, y_pred, labels)`**: Return one row per class with ``precision``, ``recall``, ``f1``, ``support``.
- **`confusion(y_true, y_pred, labels, normalize)`**: Confusion matrix, rows = truth, columns = prediction.
- **`probabilistic_metrics(y_true, proba, labels)`**: Score a probabilistic classifier.
- **`regression_metrics(y_true, y_pred)`**: Score a point regression.
- **`pinball_loss(y, q_pred, quantile)`**: Mean pinball (quantile) loss for one quantile level.
- **`winkler_score(y, lo, hi, alpha, *, tol)`**: Mean Winkler (interval) score; lower is better.
- **`bootstrap_ci(y_true, y_pred, metric_fn, n_boot, alpha, seed)`**: Percentile bootstrap of one scalar metric.
- **`group_bootstrap_ci(groups, y_true, y_pred, metric_fn, n_boot, alpha, seed)`**: Cluster bootstrap of a paired metric by resampling whole groups.
- **`wilson_interval(successes, n, alpha)`**: Wilson score interval for a binomial proportion.
- **`metrics_by_group(df, group_col, y_true_col, y_pred_col, labels, ci)`**: Per-group classification report with Wilson confidence intervals.
- **`to_metric_values(metrics, split, group, step)`**: Convert a metrics dict to :class:`MetricValue` rows ready for the store.

## `ml_tool.bootstrap_stats`

Bootstrap confidence intervals for classification metrics.

*Source:* `src/ml_tool/bootstrap_stats.py` (140 lines)

### Functions

- **`confusion_from_split(run_dir, split)`**: Load ``<run_dir>/<split>/confusion.csv`` as (matrix, labels).
- **`metrics_from_confusion(matrix, labels)`**: Hard-label metrics from a confusion matrix.
- **`bootstrap_ci(matrix, labels, metric, *, n_boot, level, seed)`**: Return a percentile bootstrap interval for one confusion-based metric.

## `ml_tool.pipeline_benchmark`

Benchmark a multi-stage cascade instead of a single model.

*Source:* `src/ml_tool/pipeline_benchmark.py` (1359 lines)

### Classes

#### `class StageOutput` — What one stage returns for the whole frame.

#### `class Stage` — Anything with a name, a kind and a ``decide`` method.

- `decide(df)`: Claim a subset of ``df`` rows and predict a label for each.

#### `class FunctionStage` — Wrap a plain ``df -> StageOutput`` (or tuple) function as a stage.

- `decide(df)`

#### `class CascadePipeline` — Run stages in order; the first stage that claims a row decides it.

- `run(df)`: Decide every row and return the pipeline output frame.

#### `class GlobalStats` — Whole-cascade scores, with abstention treated as its own class.

#### `class StageStats` — Scores and error attribution for one deciding stage.

#### `class PipelineReport` — Full cascade evaluation: global, per stage, per group, errors.

- `stage(name)`: Return the stats of one stage, raising when it is absent.
- `to_metric_values(split, step)`: Flatten the report into store-ready :class:`MetricValue` rows.
- `save(directory)`: Write CSV tables plus ``report.yaml``; return the written paths.

#### `class PipelineBenchmark` — Score a cascade and attribute every success and error to its stage.

- `evaluate(results_df, y_true_col)`: Score the cascade in ``results_df`` against ``y_true_col``.

### Functions

- **`from_predictions(df, pred_col, stage_col, proba_cols, *, stage_order, abstain_label)`**: Canonicalise an existing pipeline output table for benchmarking.

