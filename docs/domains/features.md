# Features & Time Series

> Feature selection (Chatterjee xi, mRMR, grouped permutation, SAGE, PCMCI), time-series engineering, regularization, and class imbalance.

- **Namespace:** `kalibrium.features`
- **Modules:** `11` · **Classes:** `17` · **Functions:** `24` · **Lines:** `4,318`

## Overview

| Module | Lines | Classes | Functions | Summary |
|---|---:|---:|---:|---|
| `ml_tool.feature_selection` | 55 | 0 | 0 | Modular, pluggable feature redundancy, importance, and causal selection. |
| `ml_tool.feature_selection.schemas` | 89 | 6 | 0 | Typed result schemas for ``ml_tool.feature_selection``. |
| `ml_tool.feature_selection.redundancy` | 442 | 1 | 3 | Fast redundancy detection: Spearman, Chatterjee's xi, and hybrid clustering. |
| `ml_tool.feature_selection.mrmr` | 171 | 1 | 0 | Minimum Redundancy Maximum Relevance (mRMR) selector using scikit-learn MI. |
| `ml_tool.feature_selection.importance` | 232 | 2 | 0 | Model-aware global importance: grouped block permutation and optional SAGE. |
| `ml_tool.feature_selection.causal` | 166 | 1 | 0 | Lazy pluggable wrapper around ``tigramite`` PCMCI / PCMCI+ causal discovery. |
| `ml_tool.feature_selection.io` | 91 | 0 | 1 | Native Polars 2.x and optional DuckDB frame loaders for feature selection. |
| `ml_tool.feature_selection.pipeline` | 154 | 1 | 0 | Composable orchestrator chaining redundancy, mRMR, importance, and causality. |
| `ml_tool.timeseries` | 874 | 1 | 2 | Reusable time-series feature engineering primitives. |
| `ml_tool.regularization` | 1096 | 1 | 7 | Anti-overfitting toolkit, CatBoost first. |
| `ml_tool.imbalance` | 948 | 3 | 11 | Class-imbalance diagnostics and remedies. |

## `ml_tool.feature_selection`

Modular, pluggable feature redundancy, importance, and causal selection.

*Source:* `src/ml_tool/feature_selection/__init__.py` (55 lines)

## `ml_tool.feature_selection.schemas`

Typed result schemas for ``ml_tool.feature_selection``.

*Source:* `src/ml_tool/feature_selection/schemas.py` (89 lines)

### Classes

#### `class FeatureCluster` — One group of redundant features and its chosen representative.

#### `class RedundancyReport` — Output of :class:`RedundancyPruner`.

- `to_dict()`

#### `class SelectionResult` — Output of :class:`MRMRSelector`.

- `to_dict()`

#### `class ImportanceRow` — Global importance estimate for one feature or correlated cluster.

#### `class CausalLink` — One lagged or contemporaneous causal link returned by PCMCI / PCMCI+.

#### `class FeatureAuditReport` — Unified output of :class:`FeatureAuditPipeline`.

- `to_dict()`

## `ml_tool.feature_selection.redundancy`

Fast redundancy detection: Spearman, Chatterjee's xi, and hybrid clustering.

*Source:* `src/ml_tool/feature_selection/redundancy.py` (442 lines)

### Classes

#### `class RedundancyPruner` — Cluster redundant features and keep one deterministic representative each.

- `fit(X, y, *, feature_names, priority_scores)`
- `transform(X, *, feature_names)`

### Functions

- **`chatterjee_backend()`**: Return the active backend for pairwise Chatterjee's xi (``numba`` or ``numpy``).
- **`chatterjee_xi(x, y, *, seed)`**: Compute Chatterjee's rank correlation ``xi_n(x, y)`` (JASA 2021).
- **`redundancy_matrix(X, *, method, max_samples, seed)`**: Compute a symmetric ``(d, d)`` similarity matrix in ``[0, 1]``.

## `ml_tool.feature_selection.mrmr`

Minimum Redundancy Maximum Relevance (mRMR) selector using scikit-learn MI.

*Source:* `src/ml_tool/feature_selection/mrmr.py` (171 lines)

### Classes

#### `class MRMRSelector` — Greedy mRMR feature selector with non-monotonic redundancy support.

- `fit(X, y, *, feature_names)`
- `transform(X, *, feature_names)`

## `ml_tool.feature_selection.importance`

Model-aware global importance: grouped block permutation and optional SAGE.

*Source:* `src/ml_tool/feature_selection/importance.py` (232 lines)

### Classes

#### `class GroupedPermutationImportance` — Cluster-level, block-aware permutation importance for ANY model & metric.

- `fit(X, y, *, feature_names, groups)`

#### `class SageImportanceAdapter` — Lazy pluggable wrapper around ``sage-importance`` (Covert et al., NeurIPS 2020).

- `fit(X, y, *, feature_names, groups, thresh)`

## `ml_tool.feature_selection.causal`

Lazy pluggable wrapper around ``tigramite`` PCMCI / PCMCI+ causal discovery.

*Source:* `src/ml_tool/feature_selection/causal.py` (166 lines)

### Classes

#### `class TigramiteCausalSelector` — Causal parent discovery for compact multivariate time series.

- `fit(X, *, feature_names, cond_ind_test)`
- `parent_names()`: Return unique causal source names ordered by strongest effect.

## `ml_tool.feature_selection.io`

Native Polars 2.x and optional DuckDB frame loaders for feature selection.

*Source:* `src/ml_tool/feature_selection/io.py` (91 lines)

### Functions

- **`load_sample_matrix(source, feature_cols, target_col, *, max_samples, where)`**: Extract a bounded, chronologically sampled ``(X, y, names)`` tuple.

## `ml_tool.feature_selection.pipeline`

Composable orchestrator chaining redundancy, mRMR, importance, and causality.

*Source:* `src/ml_tool/feature_selection/pipeline.py` (154 lines)

### Classes

#### `class FeatureAuditPipeline` — Easily pluggable multi-stage feature audit pipeline.

- `run(X, y, *, feature_names, X_eval, y_eval, causal_X, causal_names)`

## `ml_tool.timeseries`

Reusable time-series feature engineering primitives.

*Source:* `src/ml_tool/timeseries.py` (874 lines)

### Classes

#### `class TimeSeriesFeatureSpec` — Declaration of reusable time-series features for one frame schema.

- `feature_names(frame)`: Return generated feature names in deterministic emission order.
- `transform(frame, *, include_input)`: Compute every declared feature on ``frame`` without mutating it.

### Functions

- **`audit_feature_leakage(frame, *, time_col, target_col, feature_cols, group_cols, forbidden_prefixes, horizon)`**: Audit a feature table for common time-series leakage mistakes.
- **`add_time_series_features(frame, *, time_col, columns, group_cols, horizon, lags, differences, pct_changes, rolli...)`**: Add leakage-safe time-series features to ``frame`` in one call.

## `ml_tool.regularization`

Anti-overfitting toolkit, CatBoost first.

*Source:* `src/ml_tool/regularization.py` (1096 lines)

### Classes

#### `class PresetDict` — A parameter dict that also carries one explanatory note per knob.

### Functions

- **`catboost_regularization_preset(level, n_rows, has_text)`**: CatBoost parameters for a requested anti-overfitting strength.
- **`overfitting_report(train_curve, valid_curve, metric_mode, patience, tolerance)`**: Compare a training curve with its validation curve.
- **`catboost_curves(model)`**: Normalise ``model.evals_result_`` into the chart dictionary.
- **`cross_validate(model_factory, X, y, cv, n_splits, groups, fit_params, metric_fns, gap, seed)`**: Fit one fresh model per fold and return per-fold scores plus mean/std.
- **`learning_curve_data(model_factory, X, y, train_sizes, cv, n_splits, groups, gap, seed)`**: Score train and validation at several training-set sizes.
- **`adversarial_validation(train_df, test_df, cat_features, text_features, seed, top)`**: Predict "is this row from the test set?" from the features.
- **`leakage_scan(X, y, top)`**: Rank features by how well they predict the target on their own.

## `ml_tool.imbalance`

Class-imbalance diagnostics and remedies.

*Source:* `src/ml_tool/imbalance.py` (948 lines)

### Classes

#### `class ClassProfile` — One row of the per-class diagnosis.

#### `class ImbalanceReport` — Validated diagnosis of a label vector.

#### `class Recommendation` — One ordered remedy with its rationale and ready-to-use parameters.

### Functions

- **`diagnose_imbalance(y, task)`**: Profile the class distribution of ``y``.
- **`severity_from_ratio(imbalance_ratio, normalized_entropy)`**: Map an imbalance ratio to a severity band, optionally escalating on entropy.
- **`effective_number(counts, beta)`**: Effective number of samples per class (Cui et al., CVPR 2019).
- **`recommend_strategy(report, n_samples, model, has_text)`**: Order the remedies for one model family.
- **`compute_class_weights(y, method, beta)`**: Per-class weights keyed by the original labels.
- **`sample_weights(y, class_weights)`**: Expand per-class weights into one weight per row.
- **`random_oversample(X, y, seed)`**: Duplicate random minority rows up to the majority count.
- **`random_undersample(X, y, seed)`**: Drop random majority rows down to the minority count.
- **`smote(X, y, k, seed)`**: Synthetic Minority Over-sampling Technique, numpy implementation.
- **`model_imbalance_params(strategy, model, y)`**: Translate a strategy name into model-family parameters.
- **`prior_shift_correction(proba, train_priors, target_priors)`**: Re-weight probabilities for deployment priors (Saerens et al., 2002).

