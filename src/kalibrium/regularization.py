"""Anti-overfitting toolkit, CatBoost first.

Two blocks:

* **Diagnosis** — :func:`overfitting_report` reads a pair of training curves and
  returns a verdict; :func:`catboost_curves` normalises ``eval_results_`` into
  the ``{series: [(step, value), ...]}`` shape the charts consume.
* **Prevention** — :func:`catboost_regularization_preset` returns a complete
  CatBoost parameter set with one note per knob, :func:`cross_validate` and
  :func:`learning_curve_data` measure stability, :func:`adversarial_validation`
  detects train/test drift and :func:`leakage_scan` finds single features that
  predict the target on their own.

Verdict rules in :func:`overfitting_report`:

* ``overfit`` requires evidence that the model is moving the wrong way, never a
  large gap on its own:
  - the validation metric degraded from its best by more than ``tolerance``
    (relative to that best value) for at least ``patience`` steps while the
    training metric kept improving; or
  - the generalisation gap is widening and is already larger than the ``ok``
    band.
* A large but narrowing (or stable) gap is ``watch`` and is reported as a
  generalisation gap; the validation curve may still be improving.
* ``ok`` when the gap stays inside the band.

The magnitude bands stay as documentation of "large": rate-like curves (every
value inside ``[-0.01, 1.01]``) use an absolute gap of ``0.02``/``0.05``,
unbounded curves use a relative gap of ``5%``/``20%``.

The gap is always signed so that a positive value means "validation is worse
than training", whatever the metric direction.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl
from kalibrium.early_stopping import catboost_early_stopping_params

Curve = Sequence[float] | Sequence[tuple[int, float]]
MetricFn = Callable[[np.ndarray, np.ndarray], float]

RATE_GAP_OK = 0.02
RATE_GAP_WATCH = 0.05
RELATIVE_GAP_OK = 0.05
RELATIVE_GAP_WATCH = 0.20
DEFAULT_PATIENCE = 3
DEFAULT_TOLERANCE = 0.01

_PRESETS: dict[str, dict[str, float]] = {
    "light": {
        "depth": 8,
        "l2_leaf_reg": 3.0,
        "rsm": 1.0,
        "subsample": 0.85,
        "random_strength": 1.0,
        "min_leaf_fraction": 1 / 2000,
        "border_count": 254,
        "learning_rate": 0.05,
        "iterations": 1500,
        "patience": 100,
    },
    "medium": {
        "depth": 6,
        "l2_leaf_reg": 8.0,
        "rsm": 0.85,
        "subsample": 0.75,
        "random_strength": 2.0,
        "min_leaf_fraction": 1 / 1000,
        "border_count": 128,
        "learning_rate": 0.04,
        "iterations": 3000,
        "patience": 150,
    },
    "strong": {
        "depth": 4,
        "l2_leaf_reg": 30.0,
        "rsm": 0.70,
        "subsample": 0.65,
        "random_strength": 3.0,
        "min_leaf_fraction": 1 / 500,
        "border_count": 64,
        "learning_rate": 0.03,
        "iterations": 5000,
        "patience": 200,
    },
}


class PresetDict(dict):
    """A parameter dict that also carries one explanatory note per knob.

    It is a plain ``dict`` for ``Model(**preset)``; the notes live in
    ``preset.notes`` and are not passed to the model.
    """

    def __init__(self, params: Mapping[str, Any], notes: Mapping[str, str]) -> None:
        super().__init__(params)
        self.notes: dict[str, str] = dict(notes)


# ---------------------------------------------------------------------------
# regularisation preset
# ---------------------------------------------------------------------------
def catboost_regularization_preset(
    level: str = "light",
    n_rows: int = 10_000,
    has_text: bool = False,
) -> PresetDict:
    """CatBoost parameters for a requested anti-overfitting strength.

    ``depth`` is the strongest capacity knob, ``l2_leaf_reg`` the leaf penalty,
    ``rsm`` the per-split column sample, ``subsample`` the row sample,
    ``random_strength`` the split-score noise, ``min_data_in_leaf`` the leaf
    support and ``border_count`` the numeric binarisation budget.

    Args:
        level: ``"light"``, ``"medium"`` or ``"strong"``.  Light keeps room for
            complex interactions and relies on early stopping; strong shrinks
            the trees themselves.
        n_rows: Training rows; sets ``min_data_in_leaf`` and raises the border
            budget on small tables.
        has_text: True when CatBoost text features are used.  ``rsm`` is forced
            to 1.0 because CatBoost does not combine column subsampling with
            text features on every backend.

    Returns:
        :class:`PresetDict` ready for ``CatBoostClassifier(**preset)``.
    """
    if level not in _PRESETS:
        raise ValueError(f"level must be one of {tuple(_PRESETS)}, got {level!r}")
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    preset = _PRESETS[level]

    depth = int(preset["depth"])
    l2_leaf_reg = float(preset["l2_leaf_reg"])
    rsm = 1.0 if has_text else float(preset["rsm"])
    subsample = float(preset["subsample"])
    random_strength = float(preset["random_strength"])
    min_data_in_leaf = int(np.clip(round(n_rows * preset["min_leaf_fraction"]), 1, 500))
    border_count = int(preset["border_count"])
    if n_rows < 5000:
        # Few rows: keep resolution, the preset border budget would round too hard.
        border_count = max(border_count, 128)
    learning_rate = float(preset["learning_rate"])
    iterations = int(preset["iterations"])
    patience = int(preset["patience"])

    training = catboost_early_stopping_params({"patience": patience})
    params: dict[str, Any] = {
        "depth": depth,
        "l2_leaf_reg": l2_leaf_reg,
        "rsm": rsm,
        "bootstrap_type": "Bernoulli",
        "subsample": subsample,
        "random_strength": random_strength,
        "min_data_in_leaf": min_data_in_leaf,
        "border_count": border_count,
        "learning_rate": learning_rate,
        "iterations": iterations,
        **training,
    }
    notes = {
        "depth": "Tree depth: the dominant capacity knob; every extra level doubles interactions.",
        "l2_leaf_reg": "L2 penalty on leaf values; raise it before lowering the learning rate.",
        "rsm": (
            "Column subsample ratio per split; 1.0 because text features disable rsm."
            if has_text
            else "Column subsample ratio per split; below 1 decorrelates trees."
        ),
        "bootstrap_type": "Bernoulli = row subsampling with an explicit rate (Bayesian is the alternative).",
        "subsample": "Row fraction per tree; small values add noise and reduce variance.",
        "random_strength": "Noise added to split scores; higher values fight noisy features.",
        "min_data_in_leaf": f"Minimum rows per leaf, scaled to n_rows={n_rows:,}.",
        "border_count": "Numeric binarisation budget; fewer borders mean coarser, safer splits.",
        "learning_rate": "Shrinkage per tree; lower values need more iterations.",
        "iterations": "Upper bound only: early stopping decides the real length.",
        "od_type": "Overfitting detector type from kalibrium.early_stopping.",
        "od_wait": "Rounds without improvement before stopping.",
        "use_best_model": "Restore the best iteration instead of keeping the last one.",
    }
    return PresetDict(params, notes)


# ---------------------------------------------------------------------------
# curve diagnosis
# ---------------------------------------------------------------------------
def overfitting_report(
    train_curve: Curve,
    valid_curve: Curve,
    metric_mode: str = "min",
    patience: int = DEFAULT_PATIENCE,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Compare a training curve with its validation curve.

    Args:
        train_curve: Values or ``(step, value)`` pairs on the training split.
        valid_curve: Values or ``(step, value)`` pairs on the validation split.
        metric_mode: ``"min"`` for a loss, ``"max"`` for a score.
        patience: Steps without a validation improvement before degradation
            counts as real.
        tolerance: Relative tolerance on the best validation value; a smaller
            change is noise.

    Returns:
        Dict with ``best_iteration`` (0-based), ``best_step``, ``final_gap``,
        ``relative_gap``, ``gap_trend`` (slope per step), ``gap_change``,
        ``trend`` (widening/stable/narrowing), ``verdict`` (ok/watch/overfit),
        ``final_train``, ``final_valid``, ``n_steps``, ``patience``,
        ``tolerance``, ``steps_since_best``, ``valid_degradation``,
        ``train_improving``, ``gap_widening`` and ``message``.

    Raises:
        ValueError: empty or non-finite curves, different lengths, or fewer
            than two points.
    """
    if metric_mode not in ("min", "max"):
        raise ValueError(f"metric_mode must be 'min' or 'max', got {metric_mode!r}")
    if patience < 1:
        raise ValueError("patience must be >= 1")
    if tolerance < 0.0:
        raise ValueError("tolerance must be >= 0")
    train_steps, train_values, _ = _curve(train_curve)
    _, valid_values, _ = _curve(valid_curve)
    if train_values.size != valid_values.size:
        raise ValueError("train_curve and valid_curve must have the same length")
    if train_values.size < 2:
        raise ValueError("curves need at least two points")
    if not np.isfinite(train_values).all() or not np.isfinite(valid_values).all():
        raise ValueError("curves contain non-finite values")

    sign = 1.0 if metric_mode == "min" else -1.0
    gap = (valid_values - train_values) * sign
    best_index = int(
        np.argmin(valid_values) if metric_mode == "min" else np.argmax(valid_values)
    )

    window = max(3, min(train_values.size, train_values.size // 4))
    slope = (
        float(np.polyfit(train_steps[-window:], gap[-window:], 1)[0])
        if window >= 3
        else 0.0
    )
    gap_change = float(gap[-1] - gap[-window])
    tolerance_abs = 1e-9 * max(float(np.max(np.abs(gap))), 1.0)
    if slope > tolerance_abs:
        trend = "widening"
    elif slope < -tolerance_abs:
        trend = "narrowing"
    else:
        trend = "stable"

    final_gap = float(gap[-1])
    denom = max(abs(float(train_values[-1])), 1e-12)
    relative_gap = float(final_gap / denom)
    rate_like = bool(
        np.all(train_values >= -0.01)
        and np.all(train_values <= 1.01)
        and np.all(valid_values >= -0.01)
        and np.all(valid_values <= 1.01)
    )
    # Magnitude only decides between ok and watch: a large gap alone is a
    # generalisation gap, not proof of overfitting.
    magnitude = "ok" if relative_gap < RELATIVE_GAP_OK else "watch"
    if rate_like:
        absolute = "watch" if final_gap >= RATE_GAP_OK else "ok"
        if _severity_rank(absolute) > _severity_rank(magnitude):
            magnitude = absolute

    # Rule 1: validation has stopped improving for `patience` steps and has
    # degraded from its best while the training metric keeps improving.
    steps_since_best = int(valid_values.size - 1 - best_index)
    best_valid = float(valid_values[best_index])
    if metric_mode == "min":
        valid_degradation = max(0.0, float(valid_values[-1] - best_valid))
    else:
        valid_degradation = max(0.0, float(best_valid - valid_values[-1]))
    degradation_floor = tolerance * max(abs(best_valid), 1e-12)
    degraded = valid_degradation > degradation_floor and steps_since_best >= patience

    train_window = max(1, min(patience, train_values.size - 1))
    if metric_mode == "min":
        train_gain = float(train_values[-1 - train_window] - train_values[-1])
    else:
        train_gain = float(train_values[-1] - train_values[-1 - train_window])
    train_floor = tolerance * max(abs(float(train_values[-1 - train_window])), 1e-12)
    train_improving = train_gain > train_floor

    # Rule 2: the gap itself is widening from an already meaningful level.
    gap_widening = trend == "widening" and final_gap > 0.0 and magnitude == "watch"

    if degraded and train_improving:
        verdict = "overfit"
        message = (
            f"Validation worsened from its best by {valid_degradation:.4g} over "
            f"{steps_since_best} steps while training kept improving"
        )
    elif gap_widening:
        verdict = "overfit"
        message = (
            f"Generalisation gap widened to {final_gap:+.4g} "
            f"({gap_change:+.4g} over the last {window} steps)"
        )
    else:
        verdict = magnitude
        if verdict == "watch":
            if steps_since_best == 0:
                detail = "validation is still at its best"
            else:
                detail = (
                    f"validation has not improved for {steps_since_best} step(s), "
                    f"below the {patience}-step patience"
                )
            message = (
                f"Generalisation gap {final_gap:+.4g} is large but {trend}; "
                f"{detail} and the gap is not widening"
            )
        else:
            message = "Train and validation move together"

    scale = (
        "absolute (bounded metric) and relative"
        if rate_like
        else "relative to the final training value"
    )
    return {
        "best_iteration": best_index,
        "best_step": float(train_steps[best_index]),
        "final_gap": final_gap,
        "relative_gap": relative_gap,
        "gap_trend": slope,
        "gap_change": gap_change,
        "trend": trend,
        "verdict": verdict,
        "final_train": float(train_values[-1]),
        "final_valid": float(valid_values[-1]),
        "n_steps": int(train_values.size),
        "metric_mode": metric_mode,
        "patience": int(patience),
        "tolerance": float(tolerance),
        "steps_since_best": steps_since_best,
        "valid_degradation": valid_degradation,
        "train_improving": train_improving,
        "gap_widening": gap_widening,
        "gap_scale": scale,
        "message": message,
    }


def catboost_curves(model: Any) -> dict[str, list[tuple[int, float]]]:
    """Normalise ``model.evals_result_`` into the chart dictionary.

    Returns:
        ``{"learn:Logloss": [(step, value), ...], "validation:Logloss": [...]}``

    Raises:
        ValueError: the model was not fitted with an ``eval_set``.
    """
    result = getattr(model, "evals_result_", None)
    if not result:
        raise ValueError("model has no evals_result_; fit it with an eval_set first")
    curves: dict[str, list[tuple[int, float]]] = {}
    for dataset, metrics in result.items():
        for metric, values in metrics.items():
            curves[f"{dataset}:{metric}"] = [
                (index, float(value)) for index, value in enumerate(values)
            ]
    return curves


# ---------------------------------------------------------------------------
# cross-validation
# ---------------------------------------------------------------------------
def cross_validate(
    model_factory: Callable[[], Any] | Any,
    X: pl.DataFrame | np.ndarray,
    y: Sequence[Any] | np.ndarray,
    cv: str = "stratified",
    n_splits: int = 5,
    groups: Sequence[Any] | None = None,
    fit_params: Mapping[str, Any] | Callable[[int], Mapping[str, Any]] | None = None,
    metric_fns: Mapping[str, MetricFn] | None = None,
    gap: int = 0,
    seed: int = 42,
) -> pl.DataFrame:
    """Fit one fresh model per fold and return per-fold scores plus mean/std.

    Args:
        model_factory: Callable returning a new estimator, or an estimator that
            is cloned for each fold.
        X: Feature matrix.
        y: Target vector.
        cv: ``"stratified"`` (falls back to KFold on a continuous target),
            ``"group"`` (needs ``groups``) or ``"time"`` (``TimeSeriesSplit``).
        n_splits: Number of folds.
        groups: Group vector for ``cv="group"``.
        fit_params: Constant fit kwargs or ``callable(fold) -> kwargs``.
        metric_fns: ``{name: fn(y_true, y_pred)}``.  Defaults to the estimator's
            own ``score`` (one column named ``score``).
        gap: Rows dropped between train and validation in the time splitter.
        seed: Random state for the shuffled splitters.

    Returns:
        One row per fold with ``fold``, ``n_train``, ``n_valid``, the metric
        columns and ``fit_seconds``; then two extra rows with ``fold`` equal to
        ``"mean"`` and ``"std"``.
    """
    frame, values = _as_inputs(X, y)
    splits = _make_splits(cv, values, n_splits, groups, gap, seed)
    rows: list[dict[str, Any]] = []

    for fold, (train_index, valid_index) in enumerate(splits):
        estimator = _clone(model_factory)
        kwargs = _fit_kwargs(fit_params, fold)
        started = time.perf_counter()
        estimator.fit(
            _slice(frame, train_index).to_numpy(), values[train_index], **kwargs
        )
        predictions = np.asarray(
            estimator.predict(_slice(frame, valid_index).to_numpy())
        )
        elapsed = time.perf_counter() - started

        if metric_fns:
            scores = {
                name: float(fn(values[valid_index], predictions))
                for name, fn in metric_fns.items()
            }
        else:
            scores = {
                "score": float(
                    estimator.score(
                        _slice(frame, valid_index).to_numpy(), values[valid_index]
                    )
                )
            }
        rows.append(
            {
                "fold": fold,
                "n_train": len(train_index),
                "n_valid": len(valid_index),
                **scores,
                "fit_seconds": float(elapsed),
            }
        )

    results = pl.DataFrame(rows)
    return _with_summary(results)


def learning_curve_data(
    model_factory: Callable[[], Any] | Any,
    X: pl.DataFrame | np.ndarray,
    y: Sequence[Any] | np.ndarray,
    train_sizes: Sequence[int | float],
    cv: str = "stratified",
    n_splits: int = 5,
    groups: Sequence[Any] | None = None,
    gap: int = 0,
    seed: int = 42,
) -> pl.DataFrame:
    """Score train and validation at several training-set sizes.

    ``train_sizes`` accepts absolute row counts and fractions in ``(0, 1]``.
    The subset is always the *first* rows of the fold's training index, which
    keeps the chronological order for ``cv="time"``.

    Returns:
        Long DataFrame with ``train_size``, ``requested_size``, ``fold``,
        ``n_train``, ``train_score``, ``valid_score`` and ``fit_seconds``.
    """
    frame, values = _as_inputs(X, y)
    splits = _make_splits(cv, values, n_splits, groups, gap, seed)
    rows: list[dict[str, Any]] = []

    for fold, (train_index, valid_index) in enumerate(splits):
        total = len(train_index)
        for requested in train_sizes:
            fractional = (
                isinstance(requested, (float, np.floating)) and requested <= 1.0
            )
            size = round(float(requested) * total) if fractional else int(requested)
            size = min(max(size, 2), total)
            subset = train_index[:size]
            estimator = _clone(model_factory)
            started = time.perf_counter()
            estimator.fit(_slice(frame, subset).to_numpy(), values[subset])
            elapsed = time.perf_counter() - started
            rows.append(
                {
                    "train_size": int(size),
                    "requested_size": requested,
                    "fold": fold,
                    "n_train": int(size),
                    "train_score": float(
                        estimator.score(
                            _slice(frame, subset).to_numpy(), values[subset]
                        )
                    ),
                    "valid_score": float(
                        estimator.score(
                            _slice(frame, valid_index).to_numpy(), values[valid_index]
                        )
                    ),
                    "fit_seconds": float(elapsed),
                }
            )
    return pl.DataFrame(rows).sort(["train_size", "fold"])


# ---------------------------------------------------------------------------
# drift and leakage
# ---------------------------------------------------------------------------
def adversarial_validation(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    cat_features: Sequence[str] | None = None,
    text_features: Sequence[str] | None = None,
    seed: int = 42,
    top: int = 10,
) -> dict[str, Any]:
    """Predict "is this row from the test set?" from the features.

    A model that cannot separate the two tables (AUC near 0.5) means the
    validation split is exchangeable with training.  High AUC names the features
    that drift.

    Args:
        train_df: Training table.
        test_df: Test table with the same feature columns.
        cat_features: Categorical columns.  Defaults to object/category dtypes.
        text_features: Text columns; summarised as length and word count and
            then dropped.
        seed: Random state.
        top: Number of drifting features to return.

    Returns:
        ``{"auc", "top_features" (list of dicts), "verdict", "n_train",
        "n_test", "n_features", "text_features_summarised"}``.

    Raises:
        ValueError: empty table or no overlapping feature column.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    if train_df.is_empty() or test_df.is_empty():
        raise ValueError("train_df and test_df must be non-empty")
    if train_df.height < 3 or test_df.height < 3:
        raise ValueError("adversarial validation needs at least 3 rows per table")
    if not set(train_df.columns) & set(test_df.columns):
        raise ValueError("train_df and test_df share no column")

    columns = [column for column in train_df.columns if column in test_df.columns]
    train = train_df.select(columns)
    test = test_df.select(columns)
    cat_columns = (
        list(cat_features)
        if cat_features is not None
        else [column for column in columns if not train.schema[column].is_numeric()]
    )
    text_columns = list(text_features or [])
    for column in text_columns:
        if column not in columns:
            raise ValueError(f"text feature not found: {column}")

    matrix = _encode_adversarial(train, test, cat_columns, text_columns)
    matrix_np = matrix.to_numpy()
    labels = np.concatenate([np.zeros(train.height), np.ones(test.height)])
    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=seed,
    )

    folds = 4 if min(train.height, test.height) >= 4 * 20 else 3
    predictions = np.full(labels.size, np.nan)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train_index, valid_index in splitter.split(matrix_np, labels):
        fold_model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=seed,
        )
        fold_model.fit(matrix_np[train_index], labels[train_index])
        predictions[valid_index] = fold_model.predict_proba(matrix_np[valid_index])[
            :, 1
        ]
    auc = float(roc_auc_score(labels, predictions))

    model.fit(matrix_np, labels)
    sample_size = min(matrix.height, 4000)
    if sample_size < matrix.height:
        sampled = np.random.default_rng(seed).choice(
            matrix.height, sample_size, replace=False
        )
        importance = permutation_importance(
            model,
            matrix_np[sampled],
            labels[sampled],
            scoring="roc_auc",
            n_repeats=3,
            random_state=seed,
        )
        importances = importance.importances_mean
    else:
        importance = permutation_importance(
            model,
            matrix_np,
            labels,
            scoring="roc_auc",
            n_repeats=3,
            random_state=seed,
        )
        importances = importance.importances_mean

    drift = _column_drift(matrix, train.height)
    features = [
        {
            "feature": name,
            "importance": float(max(importance_value, 0.0)),
            "drift": float(drift.get(name, 0.0)),
        }
        for name, importance_value in zip(matrix.columns, importances, strict=False)
    ]
    features.sort(key=lambda item: item["importance"], reverse=True)

    if auc >= 0.8:
        verdict = "strong drift: the test set is a different population"
    elif auc >= 0.65:
        verdict = "moderate drift: check the top features before trusting the score"
    elif auc >= 0.55:
        verdict = "weak drift: acceptable but monitor the top features"
    else:
        verdict = "no drift: train and test are exchangeable"

    return {
        "auc": auc,
        "top_features": features[:top],
        "verdict": verdict,
        "n_train": train.height,
        "n_test": test.height,
        "n_features": int(matrix.width),
        "text_features_summarised": text_columns,
    }


def leakage_scan(
    X: pl.DataFrame,
    y: Sequence[Any] | np.ndarray,
    top: int = 10,
) -> pl.DataFrame:
    """Rank features by how well they predict the target on their own.

    Mutual information is normalised by the entropy of the target (or of the
    target binned into ten quantiles for a continuous target), so the score is
    in ``[0, 1]``.  A value above 0.5 (classification) or 0.6 (regression)
    means the feature alone is suspiciously predictive.

    Identifier-like columns (unique ratio above 0.99), datetime columns and
    constant columns are flagged separately.

    Args:
        X: Feature table.
        y: Target vector.
        top: Rows to return.

    Returns:
        DataFrame with ``feature``, ``kind``, ``n_unique``, ``missing_pct``,
        ``score``, ``abs_corr``, ``flag`` and ``note``, most suspicious first.
    """
    if X.is_empty():
        raise ValueError("X is empty")
    values = np.asarray(y).ravel()
    if len(values) != X.height:
        raise ValueError(f"X has {X.height} rows but y has {values.size}")
    classification = _is_classification(values)
    target, target_entropy = _target_codes(values, classification)
    corr_target: Any = _sorted_codes(pl.Series(values)) if classification else values
    rows: list[dict[str, Any]] = []

    for column in X.columns:
        series = X[column]
        kind, encoded, discrete = _encode_feature(series)
        if kind == "constant":
            rows.append(
                _leak_row(
                    column,
                    kind,
                    series,
                    0.0,
                    np.nan,
                    "constant",
                    "single value, carries no signal",
                )
            )
            continue
        score = _mutual_information(encoded, target, discrete, target_entropy)
        abs_corr = _abs_correlation(encoded, corr_target)

        flag, note = "", ""
        unique_ratio = float(_n_unique_non_missing(series)) / max(series.len(), 1)
        if kind == "datetime" or _date_like_name(column):
            flag = "datetime"
            note = "raw timestamp: encodes the period, not a causal driver"
        elif _is_identifier(series, kind, unique_ratio):
            flag = "identifier"
            note = "nearly unique per row: an ID or a free-text key"
        elif score >= (0.6 if not classification else 0.5):
            flag = "high_signal"
            note = "alone predicts the target: check how it is produced"
        elif not np.isnan(abs_corr) and abs_corr >= 0.9:
            flag = "high_signal"
            note = "almost perfectly rank-correlated with the target"

        rows.append(_leak_row(column, kind, series, score, abs_corr, flag, note))

    frame = pl.DataFrame(rows)
    frame = frame.with_columns((pl.col("flag") != "").cast(pl.Int64).alias("_flagged"))
    frame = frame.sort(["_flagged", "score"], descending=True).drop("_flagged")
    return frame.head(top)


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------
def _curve(curve: Curve) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return ``(steps, values, steps_were_given)`` from values or pairs."""
    items = list(curve)
    if not items:
        raise ValueError("curve is empty")
    first = items[0]
    if isinstance(first, (tuple, list, np.ndarray)) and np.asarray(first).size == 2:
        steps = np.asarray([pair[0] for pair in items], dtype=float)
        values = np.asarray([pair[1] for pair in items], dtype=float)
        return steps, values, True
    return np.arange(len(items), dtype=float), np.asarray(items, dtype=float), False


def _as_inputs(
    X: pl.DataFrame | np.ndarray, y: Sequence[Any] | np.ndarray
) -> tuple[pl.DataFrame, np.ndarray]:
    values = np.asarray(y).ravel()
    frame = X if isinstance(X, pl.DataFrame) else pl.DataFrame(np.asarray(X))
    if frame.height != values.size:
        raise ValueError(f"X has {frame.height} rows but y has {values.size}")
    return frame, values


def _slice(frame: pl.DataFrame, index: np.ndarray) -> pl.DataFrame:
    return frame[index]


def _clone(model_factory: Callable[[], Any] | Any) -> Any:
    if callable(model_factory) and not hasattr(model_factory, "fit"):
        return model_factory()
    from sklearn.base import clone

    return clone(model_factory)


def _fit_kwargs(
    fit_params: Mapping[str, Any] | Callable[[int], Mapping[str, Any]] | None, fold: int
) -> dict[str, Any]:
    if fit_params is None:
        return {}
    if callable(fit_params):
        return dict(fit_params(fold))
    return dict(fit_params)


def _make_splits(
    cv: str,
    y: np.ndarray,
    n_splits: int,
    groups: Sequence[Any] | None,
    gap: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import (
        GroupKFold,
        KFold,
        StratifiedGroupKFold,
        StratifiedKFold,
        TimeSeriesSplit,
    )

    if cv not in ("stratified", "group", "time"):
        raise ValueError(f"cv must be 'stratified', 'group' or 'time', got {cv!r}")
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")

    if cv == "time":
        splitter: Any = TimeSeriesSplit(n_splits=n_splits, gap=max(int(gap), 0))
    elif cv == "group":
        if groups is None:
            raise ValueError("cv='group' needs a groups vector")
        group_values = np.asarray(groups).ravel()
        if group_values.size != y.size:
            raise ValueError("groups must align with y")
        splitter = (
            StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            if _is_classification(y)
            else GroupKFold(n_splits=n_splits)
        )
        return list(splitter.split(np.zeros(y.size), y, group_values))
    elif _is_classification(y):
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(y.size), y))


def _with_summary(results: pl.DataFrame) -> pl.DataFrame:
    numeric = [
        column
        for column in results.columns
        if column != "fold" and results.schema[column].is_numeric()
    ]
    summary: list[dict[str, Any]] = []
    for name, function in (("mean", np.mean), ("std", lambda v: np.std(v, ddof=1))):
        row: dict[str, Any] = {"fold": name}
        for column in numeric:
            row[column] = float(
                function(np.asarray(results[column].to_numpy(), dtype=float))
            )
        summary.append(row)
    combined = pl.concat([results, pl.DataFrame(summary)], how="diagonal_relaxed")
    for column in ("n_train", "n_valid"):
        if column in combined.columns:
            values = np.asarray(combined[column].drop_nulls().to_numpy(), dtype=float)
            if values.size and np.allclose(values, np.round(values)):
                combined = combined.with_columns(
                    pl.col(column).cast(pl.Int64).alias(column)
                )
    return combined


def _is_classification(y: np.ndarray) -> bool:
    if y.dtype.kind in "OUSb":
        return True
    return np.unique(y).size <= 20


def _severity_rank(verdict: str) -> int:
    """Order the overfitting verdicts for the stricter-wins comparison."""
    return {"ok": 0, "watch": 1, "overfit": 2}.get(verdict, 0)


def _sorted_codes(series: pl.Series) -> np.ndarray:
    """Sorted 0-based category codes with -1 for missing values."""
    if series.len() == 0:
        return np.empty(0, dtype=np.int64)
    work = series
    if work.dtype.is_float():
        work = work.fill_nan(None)
    ranks = work.rank("dense").fill_null(0).to_numpy().astype(np.int64)
    return ranks - 1


def _non_missing(series: pl.Series) -> pl.Series:
    """Drop nulls and float NaNs before counting or profiling."""
    clean = series.drop_nulls()
    if clean.dtype.is_float():
        clean = clean.filter(~clean.is_nan())
    return clean


def _n_unique_non_missing(series: pl.Series) -> int:
    """Count distinct non-missing values."""
    return int(_non_missing(series).n_unique())


def _missing_count(series: pl.Series) -> int:
    """Count nulls and float NaNs."""
    missing = int(series.null_count())
    if series.dtype.is_float():
        missing += int(series.is_nan().fill_null(False).sum())
    return missing


def _is_identifier(series: pl.Series, kind: str, unique_ratio: float) -> bool:
    """A near-unique key, not a continuous measurement."""
    if unique_ratio <= 0.99 or _n_unique_non_missing(series) <= 10:
        return False
    if kind == "categorical":
        return True
    dtype = series.dtype
    return bool(dtype.is_integer() or dtype == pl.String or dtype == pl.Categorical)


def _encode_adversarial(
    train: pl.DataFrame,
    test: pl.DataFrame,
    cat_features: Sequence[str],
    text_features: Sequence[str],
) -> pl.DataFrame:
    combined = pl.concat(
        [
            train.with_columns(pl.lit(0).alias("_is_test")),
            test.with_columns(pl.lit(1).alias("_is_test")),
        ],
        how="diagonal_relaxed",
    )
    pieces: dict[str, pl.Series] = {}
    dropped = set(text_features) | set(cat_features)

    for column in text_features:
        text = combined[column].cast(pl.String).fill_null("")
        values = text.to_list()
        length_name = f"{column}__len"
        words_name = f"{column}__words"
        pieces[length_name] = pl.Series(
            length_name,
            [float(len(value)) for value in values],
            dtype=pl.Float64,
        )
        pieces[words_name] = pl.Series(
            words_name,
            [float(len(value.split())) for value in values],
            dtype=pl.Float64,
        )

    for column in cat_features:
        if column in text_features:
            continue
        values = combined[column].cast(pl.String).fill_null("<missing>")
        categories = values.drop_nulls().unique().sort().to_list()
        if len(categories) <= 12:
            for category in categories:
                name = f"{column}_{category}"
                pieces[name] = (values == category).cast(pl.Float64).alias(name)
        else:
            pieces[column] = pl.Series(
                column,
                _sorted_codes(values).astype(float),
                dtype=pl.Float64,
            )

    for column in combined.columns:
        if column in dropped or column == "_is_test":
            continue
        series = combined[column]
        numeric = _to_numeric_coerced(series)
        numeric_values = numeric.to_numpy()
        if numeric_values.size and np.any(~np.isnan(numeric_values)):
            pieces[column] = numeric.alias(column)
        else:
            pieces[column] = pl.Series(
                column,
                _sorted_codes(series).astype(float),
                dtype=pl.Float64,
            )

    return pl.DataFrame(pieces)


def _to_numeric_coerced(series: pl.Series) -> pl.Series:
    """Coerce a column to Float64 with unparseable values as NaN."""
    dtype = series.dtype
    if dtype.is_numeric() or dtype == pl.Boolean:
        return series.cast(pl.Float64).fill_null(float("nan"))
    if dtype.is_temporal():
        return series.to_physical().cast(pl.Float64).fill_null(float("nan"))
    if dtype == pl.String or dtype == pl.Categorical or isinstance(dtype, pl.Enum):
        parsed = series.cast(pl.String).str.strip_chars().cast(pl.Float64, strict=False)
        return parsed.fill_null(float("nan"))
    return pl.Series(series.name, [float("nan")] * series.len(), dtype=pl.Float64)


def _column_drift(matrix: pl.DataFrame, half: int) -> dict[str, float]:
    """Kolmogorov-Smirnov distance on encoded columns (0 = identical)."""
    from scipy.stats import ks_2samp

    drift: dict[str, float] = {}
    for column in matrix.columns:
        encoded = np.asarray(matrix[column].to_numpy(), dtype=float)
        left = encoded[:half]
        right = encoded[half:]
        left = left[np.isfinite(left)]
        right = right[np.isfinite(right)]
        if left.size < 2 or right.size < 2:
            drift[column] = 0.0
            continue
        drift[column] = float(ks_2samp(left, right).statistic)
    return drift


def _target_codes(y: np.ndarray, classification: bool) -> tuple[np.ndarray, float]:
    if classification:
        codes = _sorted_codes(pl.Series(y))
    else:
        numeric = np.asarray(y, dtype=float)
        edges = np.unique(np.quantile(numeric, np.linspace(0.0, 1.0, 11)))
        codes = (
            np.digitize(numeric, edges[1:-1])
            if edges.size > 2
            else np.zeros_like(numeric, dtype=int)
        )
    _, counts = np.unique(codes, return_counts=True)
    probabilities = counts / counts.sum()
    entropy = float(
        -np.sum(probabilities * np.log(np.clip(probabilities, 1e-300, None)))
    )
    return np.asarray(codes), max(entropy, 1e-12)


def _mutual_information(
    encoded: np.ndarray, target: np.ndarray, discrete: bool, entropy: float
) -> float:
    from sklearn.feature_selection import mutual_info_classif

    if encoded.size == 0:
        return 0.0
    score = mutual_info_classif(
        encoded.reshape(-1, 1),
        target,
        discrete_features=[bool(discrete)],
        random_state=0,
    )
    return float(np.clip(score[0] / entropy, 0.0, 1.0))


def _encode_feature(series: pl.Series) -> tuple[str, np.ndarray, bool]:
    if _n_unique_non_missing(series) <= 1:
        return "constant", np.zeros(series.len()), True
    if series.dtype.is_temporal():
        values = np.asarray(
            series.to_physical().cast(pl.Float64).to_numpy(), dtype=float
        )
        return "datetime", _fill_median(values), False
    if series.dtype.is_numeric() or series.dtype == pl.Boolean:
        values = np.asarray(series.cast(pl.Float64).to_numpy(), dtype=float)
        return "numeric", _fill_median(values), False
    codes = _sorted_codes(series.cast(pl.String).fill_null("<missing>")).astype(float)
    return "categorical", codes, True


def _fill_median(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values)
    filled = values.copy()
    filled[~finite] = float(np.median(values[finite]))
    return filled


def _abs_correlation(encoded: np.ndarray, y: np.ndarray) -> float:
    target = np.asarray(y, dtype=float)
    if target.size != encoded.size or np.unique(target).size <= 1:
        return float("nan")
    if not np.isfinite(target).all():
        return float("nan")
    from scipy.stats import spearmanr

    statistic = spearmanr(encoded, target).statistic
    return float(abs(statistic)) if np.isfinite(statistic) else float("nan")


def _date_like_name(name: str) -> bool:
    lowered = str(name).lower()
    return any(token in lowered for token in ("date", "time", "timestamp", "datetime"))


def _leak_row(
    feature: str,
    kind: str,
    series: pl.Series,
    score: float,
    abs_corr: float,
    flag: str,
    note: str,
) -> dict[str, Any]:
    return {
        "feature": str(feature),
        "kind": kind,
        "n_unique": _n_unique_non_missing(series),
        "missing_pct": float(_missing_count(series) / max(series.len(), 1) * 100.0),
        "score": float(score),
        "abs_corr": float(abs_corr),
        "flag": flag,
        "note": note,
    }
