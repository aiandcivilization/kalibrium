# Evaluation & Metrics

> Classification, ordinal, regression, and probabilistic metrics, paired bootstrap confidence intervals, and multi-stage cascade benchmarking.

- **Namespace:** `kalibrium.eval`
- **Modules:** `5` · **Classes:** `12` · **Functions:** `20` · **Lines:** `3,521`

## Overview

| Module | Lines | Classes | Functions | Summary |
|---|---:|---:|---:|---|
| `kalibrium.evaluation` | 534 | 0 | 4 | Per-split evaluation: metrics, confusion, calibration and the split folder. |
| `kalibrium.metrics` | 835 | 0 | 12 | Classification, ordinal, probabilistic, regression and grouped metrics. |
| `kalibrium.bootstrap_stats` | 151 | 0 | 3 | Bootstrap confidence intervals for classification metrics. |
| `kalibrium.significance` | 642 | 4 | 0 | Statistical significance testing and multiple-testing correction. |
| `kalibrium.pipeline_benchmark` | 1359 | 8 | 1 | Benchmark a multi-stage cascade instead of a single model. |

## `kalibrium.evaluation`

Per-split evaluation: metrics, confusion, calibration and the split folder.

*Source:* `src/kalibrium/evaluation.py` (534 lines)

### Functions

- **`toon_text(payload)`**: Encode a payload as TOON, after making every value JSON-safe.
- **`evaluate_split(directory, *, split, y_true, y_pred, proba, classes, proba_classes, group, task, n_bins...)`**: Score one split and write its proof folder.
- **`split_metrics_frame(summary)`**: Flatten one :func:`evaluate_split` result into a metric table row.
- **`build_run_toon(store, run_ref)`**: Rebuild ``toon/run.toon`` for a run that predates the TOON reports.

## `kalibrium.metrics`

Classification, ordinal, probabilistic, regression and grouped metrics.

*Source:* `src/kalibrium/metrics.py` (835 lines)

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

## `kalibrium.bootstrap_stats`

Bootstrap confidence intervals for classification metrics.

*Source:* `src/kalibrium/bootstrap_stats.py` (151 lines)

### Functions

- **`confusion_from_split(run_dir, split)`**: Load ``<run_dir>/<split>/confusion.csv`` as (matrix, labels).
- **`metrics_from_confusion(matrix, labels)`**: Hard-label metrics from a confusion matrix.
- **`bootstrap_ci(matrix, labels, metric, *, n_boot, level, seed)`**: Return a percentile bootstrap interval for one confusion-based metric.

## `kalibrium.significance`

Statistical significance testing and multiple-testing correction.

*Source:* `src/kalibrium/significance.py` (642 lines)

### Classes

#### `class ComparisonResult` — Outcome of a single paired statistical comparison (``delta = b - a``).

- `to_dict()`

#### `class MultipleTestResult` — Adjusted p-values and rejection flags across multiple comparisons.

- `to_dict()`

#### `class PairedSignificanceTester` — Run paired model comparisons for tabular, grouped, and time-series losses.

- `paired_t(loss_a, loss_b, *, groups, name)`: Two-sided paired Student-t test (optionally aggregated by group).
- `diebold_mariano(loss_a, loss_b, *, horizon, max_lag, small_sample, name)`: Diebold-Mariano (1995) test with Newey-West HAC variance.
- `wilcoxon(loss_a, loss_b, *, groups, name)`: Non-parametric Wilcoxon signed-rank test on paired differences.
- `permutation(loss_a, loss_b, *, groups, block_size, n_perm, name)`: Paired sign-flip permutation test at row, group, or block level.
- `bootstrap(loss_a, loss_b, *, groups, block_size, n_boot, name)`: Paired percentile bootstrap CI (supports cluster and block resampling).
- `compare_all(loss_a, loss_b, *, horizon, groups, block_size, n_resamples, name)`: Run parametric, HAC, non-parametric, and resampling comparisons.

#### `class MultipleTestingAdjuster` — Adjust p-values across multiple hypotheses (Holm-Bonferroni or BH-FDR).

- `adjust_p_values(p_values)`: Return adjusted p-values in the original input order.
- `adjust(comparisons)`: Apply multiple-testing correction to a sequence of comparison results.

## `kalibrium.pipeline_benchmark`

Benchmark a multi-stage cascade instead of a single model.

*Source:* `src/kalibrium/pipeline_benchmark.py` (1359 lines)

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

