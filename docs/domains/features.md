# Features & Time Series

> Feature selection (Chatterjee xi, mRMR, grouped permutation, SAGE, PCMCI), leak-free transforms (standard, robust, log1p, arcsinh, causal, Johnson SU), time-series engineering, regularization, and class imbalance.

- **Namespace:** `kalibrium.features`
- **Modules:** `18` · **Classes:** `33` · **Functions:** `30` · **Lines:** `5,449`

## Overview

| Module | Lines | Classes | Functions | Summary |
|---|---:|---:|---:|---|
| `kalibrium.transforms` | 37 | 0 | 0 | Leak-free, Numba-accelerated feature & target transforms for tabular and time-series ML. |
| `kalibrium.transforms._base` | 193 | 2 | 5 | Base protocol, NumPy/Polars conversion helpers, and optional Numba kernels. |
| `kalibrium.transforms.standard` | 180 | 3 | 0 | Standard affine scalers: Z-score, Robust (IQR/MAD), and Min-Max. |
| `kalibrium.transforms.nonlinear` | 228 | 4 | 0 | Monotone non-linear variance/skew transforms: log1p, signed log1p, arcsinh, power. |
| `kalibrium.transforms.causal` | 213 | 2 | 0 | Leak-free Prefix@k and Causal(+arcsinh) normalizers (arXiv:2606.09954). |
| `kalibrium.transforms.johnson` | 179 | 1 | 1 | Non-linear reversible Johnson S_U normalizer (NoRIN, arXiv:2605.10823). |
| `kalibrium.transforms.pipeline` | 44 | 1 | 0 | Composable transform pipeline with reverse-order inverse transforms. |
| `kalibrium.feature_selection` | 69 | 0 | 0 | Modular, pluggable feature redundancy, importance, and causal selection. |
| `kalibrium.feature_selection.schemas` | 132 | 9 | 0 | Typed result schemas for ``kalibrium.feature_selection``. |
| `kalibrium.feature_selection.redundancy` | 442 | 1 | 3 | Fast redundancy detection: Spearman, Chatterjee's xi, and hybrid clustering. |
| `kalibrium.feature_selection.mrmr` | 171 | 1 | 0 | Minimum Redundancy Maximum Relevance (mRMR) selector using scikit-learn MI. |
| `kalibrium.feature_selection.importance` | 232 | 2 | 0 | Model-aware global importance: grouped block permutation and optional SAGE. |
| `kalibrium.feature_selection.causal` | 166 | 1 | 0 | Lazy pluggable wrapper around ``tigramite`` PCMCI / PCMCI+ causal discovery. |
| `kalibrium.feature_selection.io` | 91 | 0 | 1 | Native Polars 2.x and optional DuckDB frame loaders for feature selection. |
| `kalibrium.feature_selection.pipeline` | 154 | 1 | 0 | Composable orchestrator chaining redundancy, mRMR, importance, and causality. |
| `kalibrium.timeseries` | 874 | 1 | 2 | Reusable time-series feature engineering primitives. |
| `kalibrium.regularization` | 1096 | 1 | 7 | Anti-overfitting toolkit, CatBoost first. |
| `kalibrium.imbalance` | 948 | 3 | 11 | Class-imbalance diagnostics and remedies. |

## `kalibrium.transforms`

Leak-free, Numba-accelerated feature & target transforms for tabular and time-series ML.

*Source:* `src/kalibrium/transforms/__init__.py` (37 lines)

## `kalibrium.transforms._base`

Base protocol, NumPy/Polars conversion helpers, and optional Numba kernels.

*Source:* `src/kalibrium/transforms/_base.py` (193 lines)

### Classes

#### `class MatrixEnvelope` — Metadata describing the caller's original container for round-tripping.

#### `class BaseScaler` — Abstract leak-free scaler supporting NumPy arrays and Polars DataFrames.

- `fit(X, *, columns)`
- `transform(X, *, columns)`
- `transform(X, *, columns)`
- `transform(X, *, columns)`
- `inverse_transform(X, *, columns)`
- `inverse_transform(X, *, columns)`
- `inverse_transform(X, *, columns)`
- `fit_transform(X, *, columns)`

### Functions

- **`transform_backend()`**: Return ``'numba'`` when compiled transform kernels are active, else ``'numpy'``.
- **`to_matrix(data, columns)`**: Convert a NumPy array or Polars DataFrame into a float64 2D matrix.
- **`from_matrix(mat, envelope)`**: Restore a transformed float64 matrix back into the caller's container type.
- **`safe_scale(values, eps)`**: Replace zero or non-finite scale estimates with ``1.0`` to avoid NaN/inf.
- **`check_fitted(is_fitted, cls_name)`**: Raise ``RuntimeError`` when transforming before ``fit()``.

## `kalibrium.transforms.standard`

Standard affine scalers: Z-score, Robust (IQR/MAD), and Min-Max.

*Source:* `src/kalibrium/transforms/standard.py` (180 lines)

### Classes

#### `class StandardScaler` — Zero-mean, unit-variance standardization fitted strictly on training rows.

#### `class RobustScaler` — Heavy-tail-resistant scaler using median and IQR or scaled MAD.

#### `class MinMaxScaler` — Linear range normalization mapping ``[data_min, data_max]`` to ``feature_range``.

## `kalibrium.transforms.nonlinear`

Monotone non-linear variance/skew transforms: log1p, signed log1p, arcsinh, power.

*Source:* `src/kalibrium/transforms/nonlinear.py` (228 lines)

### Classes

#### `class Log1pScaler` — Safe ``log1p(clip(x + shift, clip_min))`` transform with exact ``expm1`` inverse.

#### `class SignedLog1pScaler` — Signed ``log1p`` transform handling negative prices/residuals smoothly.

#### `class ArcsinhScaler` — Smooth signed tail-compressing ``arcsinh((x - loc) / (scale * factor))``.

#### `class PowerScaler` — Box-Cox or Yeo-Johnson MLE power transform with optional Z-standardization.

## `kalibrium.transforms.causal`

Leak-free Prefix@k and Causal(+arcsinh) normalizers (arXiv:2606.09954).

*Source:* `src/kalibrium/transforms/causal.py` (213 lines)

### Classes

#### `class CausalNormState` — Per-step causal location/scale statistics for exact leak-free inversion.

#### `class CausalWindowNormalizer` — Strictly causal (past-only) or ``Prefix@k`` normalizer with optional ``arcsinh``.

- `inverse_with_state(X, state, *, columns)`: Invert causal normalized predictions using an explicit :class:`CausalNormState`.

## `kalibrium.transforms.johnson`

Non-linear reversible Johnson S_U normalizer (NoRIN, arXiv:2605.10823).

*Source:* `src/kalibrium/transforms/johnson.py` (179 lines)

### Classes

#### `class JohnsonSUScaler` — Backbone-adaptive non-linear reversible Johnson ``S_U`` scaler (NoRIN).

### Functions

- **`fit_jsu_shape_slifker_shapiro(values, *, z_quantile, min_delta, max_delta)`**: Estimate Johnson ``S_U`` shape ``(delta, eps)`` via Slifker-Shapiro quantiles.

## `kalibrium.transforms.pipeline`

Composable transform pipeline with reverse-order inverse transforms.

*Source:* `src/kalibrium/transforms/pipeline.py` (44 lines)

### Classes

#### `class TransformPipeline` — Chain several :class:`BaseScaler` steps with leak-free fit & exact inverse.

## `kalibrium.feature_selection`

Modular, pluggable feature redundancy, importance, and causal selection.

*Source:* `src/kalibrium/feature_selection/__init__.py` (69 lines)

## `kalibrium.feature_selection.schemas`

Typed result schemas for ``kalibrium.feature_selection``.

*Source:* `src/kalibrium/feature_selection/schemas.py` (132 lines)

### Classes

#### `class FeatureCluster` — One group of redundant features and its chosen representative.

#### `class RedundancyReport` — Output of :class:`RedundancyPruner`.

- `to_dict()`

#### `class SelectionResult` — Output of :class:`MRMRSelector`.

- `to_dict()`

#### `class ImportanceRow` — Global importance estimate for one feature or correlated cluster.

#### `class CausalLink` — One lagged or contemporaneous causal link returned by PCMCI / PCMCI+.

#### `class MemberDiagnostic` — Zero-training residual diagnostic for one non-exchangeable ensemble member.

#### `class EnsembleAuditReport` — Output of :class:`EnsembleDecomposer` (inspired by 2309.04452 & 2412.09583).

- `to_dict()`

#### `class DualSelectionResult` — Separate location (mu) and dispersion (sigma) selections (MIXSAMOS-GB).

- `to_dict()`

#### `class FeatureAuditReport` — Unified output of :class:`FeatureAuditPipeline`.

- `to_dict()`

## `kalibrium.feature_selection.redundancy`

Fast redundancy detection: Spearman, Chatterjee's xi, and hybrid clustering.

*Source:* `src/kalibrium/feature_selection/redundancy.py` (442 lines)

### Classes

#### `class RedundancyPruner` — Cluster redundant features and keep one deterministic representative each.

- `fit(X, y, *, feature_names, priority_scores)`
- `transform(X, *, feature_names)`

### Functions

- **`chatterjee_backend()`**: Return the active backend for pairwise Chatterjee's xi (``numba`` or ``numpy``).
- **`chatterjee_xi(x, y, *, seed)`**: Compute Chatterjee's rank correlation ``xi_n(x, y)`` (JASA 2021).
- **`redundancy_matrix(X, *, method, max_samples, seed)`**: Compute a symmetric ``(d, d)`` similarity matrix in ``[0, 1]``.

## `kalibrium.feature_selection.mrmr`

Minimum Redundancy Maximum Relevance (mRMR) selector using scikit-learn MI.

*Source:* `src/kalibrium/feature_selection/mrmr.py` (171 lines)

### Classes

#### `class MRMRSelector` — Greedy mRMR feature selector with non-monotonic redundancy support.

- `fit(X, y, *, feature_names)`
- `transform(X, *, feature_names)`

## `kalibrium.feature_selection.importance`

Model-aware global importance: grouped block permutation and optional SAGE.

*Source:* `src/kalibrium/feature_selection/importance.py` (232 lines)

### Classes

#### `class GroupedPermutationImportance` — Cluster-level, block-aware permutation importance for ANY model & metric.

- `fit(X, y, *, feature_names, groups)`

#### `class SageImportanceAdapter` — Lazy pluggable wrapper around ``sage-importance`` (Covert et al., NeurIPS 2020).

- `fit(X, y, *, feature_names, groups, thresh)`

## `kalibrium.feature_selection.causal`

Lazy pluggable wrapper around ``tigramite`` PCMCI / PCMCI+ causal discovery.

*Source:* `src/kalibrium/feature_selection/causal.py` (166 lines)

### Classes

#### `class TigramiteCausalSelector` — Causal parent discovery for compact multivariate time series.

- `fit(X, *, feature_names, cond_ind_test)`
- `parent_names()`: Return unique causal source names ordered by strongest effect.

## `kalibrium.feature_selection.io`

Native Polars 2.x and optional DuckDB frame loaders for feature selection.

*Source:* `src/kalibrium/feature_selection/io.py` (91 lines)

### Functions

- **`load_sample_matrix(source, feature_cols, target_col, *, max_samples, where)`**: Extract a bounded, chronologically sampled ``(X, y, names)`` tuple.

## `kalibrium.feature_selection.pipeline`

Composable orchestrator chaining redundancy, mRMR, importance, and causality.

*Source:* `src/kalibrium/feature_selection/pipeline.py` (154 lines)

### Classes

#### `class FeatureAuditPipeline` — Easily pluggable multi-stage feature audit pipeline.

- `run(X, y, *, feature_names, X_eval, y_eval, causal_X, causal_names)`

## `kalibrium.timeseries`

Reusable time-series feature engineering primitives.

*Source:* `src/kalibrium/timeseries.py` (874 lines)

### Classes

#### `class TimeSeriesFeatureSpec` — Declaration of reusable time-series features for one frame schema.

- `feature_names(frame)`: Return generated feature names in deterministic emission order.
- `transform(frame, *, include_input)`: Compute every declared feature on ``frame`` without mutating it.

### Functions

- **`audit_feature_leakage(frame, *, time_col, target_col, feature_cols, group_cols, forbidden_prefixes, horizon)`**: Audit a feature table for common time-series leakage mistakes.
- **`add_time_series_features(frame, *, time_col, columns, group_cols, horizon, lags, differences, pct_changes, rolli...)`**: Add leakage-safe time-series features to ``frame`` in one call.

## `kalibrium.regularization`

Anti-overfitting toolkit, CatBoost first.

*Source:* `src/kalibrium/regularization.py` (1096 lines)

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

## `kalibrium.imbalance`

Class-imbalance diagnostics and remedies.

*Source:* `src/kalibrium/imbalance.py` (948 lines)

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

