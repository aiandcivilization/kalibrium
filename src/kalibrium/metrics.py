"""Classification, ordinal, probabilistic, regression and grouped metrics.

The helpers accept string labels (``"1"``, ``"2"``, ``"3"``, ``"4"``, ``"ND"``),
numeric labels and numpy/polars scalars. Labels are compared on a canonical
string key, so ``1``, ``1.0`` and ``"1"`` denote the same class.

Ordinal metrics (``qwk``, ``mae_ordinal``, ``within_1_accuracy``) are produced
only when every label can be cast to a number. A label such as ``"ND"``
disables them instead of inventing a rank for it.

Agreement, ranking and error metrics come from scikit-learn; the orchestration,
the label handling, the bootstrap and the Wilson interval are local.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl
from scipy import stats
from sklearn.metrics import (
    cohen_kappa_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)

from kalibrium.ontology import MetricValue

NORMALIZATIONS = ("true", "pred", "all")


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------
def classification_metrics(
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    labels: Sequence[Any] | None = None,
) -> dict[str, float]:
    """Score a hard-label classifier.

    Args:
        y_true: Ground-truth labels (strings, numbers, numpy/polars scalars).
        y_pred: Predicted labels, possibly missing classes present in ``y_true``.
        labels: Explicit label universe and order. Missing values are appended.

    Returns:
        Dict with ``n``, ``accuracy``, ``balanced_accuracy``, ``f1_macro``,
        ``f1_weighted``, ``precision_macro``, ``recall_macro``, ``cohen_kappa``.
        When every label is numeric-like it also holds ``qwk``,
        ``mae_ordinal`` and ``within_1_accuracy``.
    """
    truth, pred = _prepare_pair(y_true, y_pred)
    order = _resolve_labels(truth, pred, labels)
    codes_true = _to_codes(truth, order)
    codes_pred = _to_codes(pred, order)
    present = np.unique(np.concatenate([codes_true, codes_pred]))
    n = int(codes_true.size)
    accuracy = float(np.mean(codes_true == codes_pred))

    precision, recall, f1, support = precision_recall_fscore_support(
        codes_true, codes_pred, labels=present, average=None, zero_division=0
    )
    metrics: dict[str, float] = {
        "n": n,
        "accuracy": accuracy,
        "balanced_accuracy": _safe_balanced_accuracy(codes_true, codes_pred, accuracy),
        "f1_macro": float(np.mean(f1)),
        "f1_weighted": float(np.average(f1, weights=support)),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "cohen_kappa": _safe_kappa(codes_true, codes_pred, present),
    }
    numeric = _numeric_labels(order)
    if numeric is not None:
        metrics.update(_ordinal_metrics(codes_true, codes_pred, present, numeric))
    return metrics


def per_class_metrics(
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    labels: Sequence[Any] | None = None,
) -> pl.DataFrame:
    """Return one row per class with ``precision``, ``recall``, ``f1``, ``support``.

    Classes that only appear in ``y_true`` or only in ``y_pred`` get a zero
    score and their true support, so the table never silently drops a class.
    """
    truth, pred = _prepare_pair(y_true, y_pred)
    order = _resolve_labels(truth, pred, labels)
    codes_true = _to_codes(truth, order)
    codes_pred = _to_codes(pred, order)
    positions = np.arange(len(order))
    precision, recall, f1, support = precision_recall_fscore_support(
        codes_true, codes_pred, labels=positions, average=None, zero_division=0
    )
    return pl.DataFrame(
        {
            "label": list(order),
            "precision": precision.astype(float),
            "recall": recall.astype(float),
            "f1": f1.astype(float),
            "support": support.astype(int),
        }
    )


def confusion(
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    labels: Sequence[Any] | None = None,
    normalize: str | None = None,
) -> np.ndarray:
    """Confusion matrix, rows = truth, columns = prediction.

    Args:
        normalize: ``None`` for counts, ``"true"`` for row recall, ``"pred"`` for
            column precision, ``"all"`` for the grand total.

    Returns:
        Integer counts, or floats summing to 1 in the requested direction.
    """
    if normalize is not None and normalize not in NORMALIZATIONS:
        raise ValueError(
            f"normalize must be one of {NORMALIZATIONS}, got {normalize!r}"
        )
    truth, pred = _prepare_pair(y_true, y_pred)
    order = _resolve_labels(truth, pred, labels)
    codes_true = _to_codes(truth, order)
    codes_pred = _to_codes(pred, order)
    matrix = confusion_matrix(codes_true, codes_pred, labels=np.arange(len(order)))
    if normalize is None:
        return matrix
    floats = matrix.astype(float)
    if normalize == "true":
        totals = floats.sum(axis=1, keepdims=True)
    elif normalize == "pred":
        totals = floats.sum(axis=0, keepdims=True)
    else:
        totals = np.full((1, 1), floats.sum())
    return np.divide(floats, totals, out=np.zeros_like(floats), where=totals != 0)


# ---------------------------------------------------------------------------
# probabilistic
# ---------------------------------------------------------------------------
def probabilistic_metrics(
    y_true: Iterable[Any],
    proba: np.ndarray,
    labels: Sequence[Any],
) -> dict[str, float]:
    """Score a probabilistic classifier.

    Args:
        y_true: True labels.
        proba: Array ``(n_samples, n_classes)``; columns follow ``labels`` order.
            Rows are clipped at 0 and renormalised, so raw logits are rejected.
        labels: Class order of the probability columns (required).

    Returns:
        ``n``, ``log_loss``, ``brier_multiclass`` (sum of squared errors over the
        classes, averaged over the rows) and ``roc_auc_ovr`` (macro one-vs-rest,
        classes lacking positives or negatives are skipped; NaN if none is usable).
    """
    order = _require_labels(labels)
    truth = _prepare_array(y_true, "y_true")
    codes = _to_codes(truth, order)
    probabilities = _as_probability_matrix(proba, codes, len(order))
    n, n_classes = probabilities.shape
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(n), codes] = 1.0
    return {
        "n": int(n),
        "log_loss": float(log_loss(codes, probabilities, labels=np.arange(n_classes))),
        "brier_multiclass": float(
            np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))
        ),
        "roc_auc_ovr": _macro_roc_auc(codes, probabilities, n_classes),
    }


# ---------------------------------------------------------------------------
# regression and intervals
# ---------------------------------------------------------------------------
def regression_metrics(
    y_true: Iterable[float],
    y_pred: Iterable[float],
) -> dict[str, float]:
    """Score a point regression.

    ``mape`` and ``mare`` are fractions (0.12 means 12 %) and ignore rows where
    ``y_true == 0``; they are NaN when every target is zero. ``mare`` uses
    ``|y_true|`` in the denominator so negative targets stay meaningful.
    ``bias`` is the mean signed residual ``y_pred - y_true``.
    """
    truth = _prepare_numeric(y_true, "y_true")
    pred = _prepare_numeric(y_pred, "y_pred")
    _require_same_size(truth, pred)
    residual = pred - truth
    nonzero = truth != 0
    denominator = np.abs(truth[nonzero])
    usable = nonzero & (denominator != 0)
    mape = (
        float(np.mean(np.abs(residual[usable] / truth[usable])))
        if usable.any()
        else float("nan")
    )
    mare = (
        float(np.mean(np.abs(residual[usable]) / denominator[usable]))
        if usable.any()
        else float("nan")
    )
    return {
        "n": int(truth.size),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mape": mape,
        "mare": mare,
        "r2": float(r2_score(truth, pred)) if truth.size >= 2 else float("nan"),
        "bias": float(np.mean(residual)),
    }


def pinball_loss(y: Iterable[float], q_pred: Iterable[float], quantile: float) -> float:
    """Mean pinball (quantile) loss for one quantile level."""
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must be in (0, 1), got {quantile!r}")
    truth = _prepare_numeric(y, "y")
    pred = _prepare_numeric(q_pred, "q_pred")
    _require_same_size(truth, pred)
    delta = truth - pred
    from kalibrium._numba_kernels import get_kernels

    kernels = get_kernels()
    if kernels is not None:
        return float(
            kernels["pinball_loss_nb"](
                np.ascontiguousarray(truth, dtype=np.float64),
                np.ascontiguousarray(pred, dtype=np.float64),
                float(quantile),
            )
        )
    return float(np.mean(np.maximum(quantile * delta, (quantile - 1.0) * delta)))


def winkler_score(
    y: Iterable[float],
    lo: Iterable[float],
    hi: Iterable[float],
    alpha: float,
    *,
    tol: float = 0.0,
) -> float:
    """Mean Winkler (interval) score; lower is better.

    Args:
        y: Observed targets.
        lo: Lower interval bounds.
        hi: Upper interval bounds.
        alpha: Miscoverage level in (0, 1).
        tol: Numerical tolerance allowed for ``lo <= hi`` crossings.

    Returns:
        Mean Winkler interval score.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol!r}")
    truth = _prepare_numeric(y, "y")
    lower = _prepare_numeric(lo, "lo")
    upper = _prepare_numeric(hi, "hi")
    _require_same_size(truth, lower, upper)
    if np.any(lower > upper + tol):
        raise ValueError("every lower bound must be <= its upper bound")
    from kalibrium._numba_kernels import get_kernels

    kernels = get_kernels()
    if kernels is not None:
        return float(
            kernels["winkler_score_nb"](
                np.ascontiguousarray(truth, dtype=np.float64),
                np.ascontiguousarray(lower, dtype=np.float64),
                np.ascontiguousarray(upper, dtype=np.float64),
                float(alpha),
            )
        )
    below = np.maximum(lower - truth, 0.0)
    above = np.maximum(truth - upper, 0.0)
    score = (upper - lower) + (2.0 / alpha) * (below + above)
    return float(np.mean(score))


# ---------------------------------------------------------------------------
# uncertainty
# ---------------------------------------------------------------------------
def bootstrap_ci(
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap of one scalar metric.

    Resamples the paired rows with replacement (i.i.d. bootstrap), then takes the
    ``alpha / 2`` and ``1 - alpha / 2`` percentiles of the finite replicates.

    Args:
        metric_fn: ``(y_true, y_pred) -> float``; must return a scalar, not a dict.

    Returns:
        ``(point, lower, upper)``; ``lower`` and ``upper`` are NaN when no finite
        replicate was produced.
    """
    truth = _prepare_array(y_true, "y_true")
    pred = _prepare_array(y_pred, "y_pred")
    _require_same_size(truth, pred)
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    _validate_alpha(alpha)
    point = _call_metric(metric_fn, truth, pred)
    rng = np.random.default_rng(seed)
    n = truth.size
    replicates = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        draw = rng.integers(0, n, n)
        replicates[index] = _call_metric(metric_fn, truth[draw], pred[draw])
    finite = replicates[np.isfinite(replicates)]
    if finite.size == 0:
        return point, float("nan"), float("nan")
    lower, upper = np.percentile(
        finite, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    )
    return point, float(lower), float(upper)


def group_bootstrap_ci(
    groups: Iterable[Any],
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Cluster bootstrap of a paired metric by resampling whole groups.

    Purpose: keep autocorrelation inside days/episodes instead of treating
    15-minute rows as independent samples. Logic: precompute group -> row
    indices, draw groups with replacement ``n_boot`` times, concatenate their
    rows and evaluate the metric on each pseudo-sample.

    Args:
        groups: Group identifier per row (for example a target date).
        y_true: Observed values.
        y_pred: Paired predictions.
        metric_fn: ``(y_true, y_pred) -> float`` scalar metric.
        n_boot: Number of bootstrap replicates.
        alpha: Two-sided error rate for the percentile interval.
        seed: Deterministic NumPy generator seed.

    Returns:
        ``(point, lower, upper)``; bounds are NaN when no replicate is finite.
    """
    truth = _prepare_array(y_true, "y_true")
    pred = _prepare_array(y_pred, "y_pred")
    group_values = _prepare_array(groups, "groups")
    _require_same_size(truth, pred, group_values)
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    _validate_alpha(alpha)
    point = _call_metric(metric_fn, truth, pred)
    index_by_group: dict[Any, int] = {}
    members: list[list[int]] = []
    for position, raw_group in enumerate(group_values):
        group = _unwrap(raw_group)
        try:
            code = index_by_group.setdefault(group, len(members))
        except TypeError as exc:
            raise ValueError("group labels must be hashable scalars") from exc
        if code == len(members):
            members.append([])
        members[code].append(position)
    if not members:
        raise ValueError("groups is empty")
    arrays = [np.asarray(indices, dtype=np.int64) for indices in members]
    rng = np.random.default_rng(seed)
    replicates = np.empty(n_boot, dtype=float)
    n_groups = len(arrays)
    for replicate in range(n_boot):
        chosen = rng.integers(0, n_groups, n_groups)
        draw = np.concatenate([arrays[index] for index in chosen])
        replicates[replicate] = _call_metric(metric_fn, truth[draw], pred[draw])
    finite = replicates[np.isfinite(replicates)]
    if finite.size == 0:
        return point, float("nan"), float("nan")
    lower, upper = np.percentile(
        finite, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    )
    return point, float(lower), float(upper)


def wilson_interval(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Args:
        successes: Correct count, ``0 <= successes <= n``.
        n: Number of trials.
        alpha: Two-sided error rate.

    Returns:
        ``(lower, upper)`` clipped to ``[0, 1]``. ``n == 0`` yields the vacuous
        interval ``(0.0, 1.0)``.
    """
    _validate_alpha(alpha)
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if successes < 0 or successes > n:
        raise ValueError(f"successes must be in [0, {n}], got {successes}")
    if n == 0:
        return 0.0, 1.0
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    proportion = successes / n
    denominator = 1.0 + z * z / n
    centre = (proportion + z * z / (2.0 * n)) / denominator
    half = (
        z
        * np.sqrt(proportion * (1.0 - proportion) / n + z * z / (4.0 * n * n))
        / denominator
    )
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


# ---------------------------------------------------------------------------
# grouped report and store bridge
# ---------------------------------------------------------------------------
def metrics_by_group(
    df: pl.DataFrame,
    group_col: str,
    y_true_col: str,
    y_pred_col: str,
    labels: Sequence[Any] | None = None,
    ci: bool = True,
) -> pl.DataFrame:
    """Per-group classification report with Wilson confidence intervals.

    Group values are kept as found; missing values become ``"(missing)"``.
    Groups with zero rows (unused categorical levels) are skipped. When
    ``labels`` is given it fixes the macro-average universe; otherwise each group
    is scored on its own observed labels.
    """
    missing_columns = [
        c for c in (group_col, y_true_col, y_pred_col) if c not in df.columns
    ]
    if missing_columns:
        raise KeyError(f"missing columns {missing_columns} in frame {list(df.columns)}")
    frame = df.select([group_col, y_true_col, y_pred_col]).with_columns(
        _group_keys(df[group_col]).alias("_group")
    )
    rows: list[dict[str, Any]] = []
    for (group,), chunk in frame.group_by("_group", maintain_order=True):
        truth = chunk[y_true_col].to_numpy()
        pred = chunk[y_pred_col].to_numpy()
        n = int(truth.size)
        if n == 0:
            continue
        metrics = classification_metrics(truth, pred, labels=labels)
        correct = round(metrics["accuracy"] * n)
        lower, upper = (
            wilson_interval(correct, n) if ci else (float("nan"), float("nan"))
        )
        rows.append(
            {
                "group": group,
                "n": n,
                "accuracy": metrics["accuracy"],
                "accuracy_lo": lower,
                "accuracy_hi": upper,
                "balanced_accuracy": metrics["balanced_accuracy"],
                "f1_macro": metrics["f1_macro"],
                "qwk": metrics.get("qwk", float("nan")),
                "mae_ordinal": metrics.get("mae_ordinal", float("nan")),
                "within_1_accuracy": metrics.get("within_1_accuracy", float("nan")),
            }
        )
    columns = [
        "group",
        "n",
        "accuracy",
        "accuracy_lo",
        "accuracy_hi",
        "balanced_accuracy",
        "f1_macro",
        "qwk",
        "mae_ordinal",
        "within_1_accuracy",
    ]
    if not rows:
        return pl.DataFrame(
            schema={
                "group": pl.String,
                "n": pl.Int64,
                "accuracy": pl.Float64,
                "accuracy_lo": pl.Float64,
                "accuracy_hi": pl.Float64,
                "balanced_accuracy": pl.Float64,
                "f1_macro": pl.Float64,
                "qwk": pl.Float64,
                "mae_ordinal": pl.Float64,
                "within_1_accuracy": pl.Float64,
            }
        )
    columns_data: dict[str, pl.Series] = {}
    for column in columns:
        values = [row[column] for row in rows]
        try:
            columns_data[column] = pl.Series(column, values)
        except (TypeError, pl.exceptions.PolarsError):
            columns_data[column] = pl.Series(column, values, dtype=pl.Object)
    result = pl.DataFrame(columns_data)
    sort_keys = [str(value) for value in result["group"].to_list()]
    return (
        result.with_columns(pl.Series("_sort_key", sort_keys))
        .sort("_sort_key", maintain_order=True)
        .drop("_sort_key")
    )


def to_metric_values(
    metrics: Mapping[str, Any],
    split: str = "",
    group: str = "",
    step: int = 0,
) -> list[MetricValue]:
    """Convert a metrics dict to :class:`MetricValue` rows ready for the store.

    Non-numeric entries (tables, nested dicts) are skipped; NaN and infinity are
    stored as ``None`` so leaderboards never compare against a phantom number.
    """
    values: list[MetricValue] = []
    for key, raw in metrics.items():
        if raw is None:
            values.append(
                MetricValue(key=key, value=None, split=split, group=group, step=step)
            )
            continue
        if isinstance(raw, bool) or not isinstance(
            raw, (int, float, np.integer, np.floating)
        ):
            continue
        number = float(raw)
        values.append(
            MetricValue(
                key=key,
                value=number if np.isfinite(number) else None,
                split=split,
                group=group,
                step=step,
            )
        )
    return values


# ---------------------------------------------------------------------------
# label handling helpers
# ---------------------------------------------------------------------------
def _prepare_pair(
    y_true: Iterable[Any], y_pred: Iterable[Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Validate two label arrays and return them as 1-D object arrays."""
    truth = _prepare_array(y_true, "y_true")
    pred = _prepare_array(y_pred, "y_pred")
    _require_same_size(truth, pred)
    return truth, pred


def _prepare_array(values: Iterable[Any], name: str) -> np.ndarray:
    """Flatten to a 1-D object array of plain Python scalars, rejecting missing values."""
    if isinstance(values, np.ndarray):
        array = values
    elif isinstance(values, pl.Series):
        array = values.to_numpy()
    else:
        array = np.asarray(list(values), dtype=object)
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {array.shape}")
    array = np.asarray([_unwrap(value) for value in array], dtype=object)
    if array.size == 0:
        raise ValueError(f"{name} is empty")
    missing = np.asarray([_is_missing(value) for value in array], dtype=bool)
    if bool(np.any(missing)):
        raise ValueError(f"{name} contains {int(np.sum(missing))} missing label(s)")
    return array


def _prepare_numeric(values: Iterable[float], name: str) -> np.ndarray:
    """Flatten to a 1-D float array and reject non-finite values."""
    if isinstance(values, np.ndarray):
        array = np.asarray(values, dtype=float)
    elif isinstance(values, pl.Series):
        array = np.asarray(values.to_list(), dtype=float)
    else:
        array = np.asarray(list(values), dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {array.shape}")
    if array.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _require_same_size(*arrays: np.ndarray) -> None:
    """Raise when the arrays do not share their length."""
    sizes = {array.size for array in arrays}
    if len(sizes) != 1:
        raise ValueError(f"arrays must share their length, got {sorted(sizes)}")


def _require_labels(labels: Sequence[Any]) -> list[Any]:
    """Return the class order as a non-empty list of plain scalars."""
    order = [_unwrap(label) for label in labels]
    if not order:
        raise ValueError("labels must not be empty")
    if len({_label_key(label) for label in order}) != len(order):
        raise ValueError(f"labels contain duplicates: {order}")
    return order


def _resolve_labels(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[Any] | None,
) -> list[Any]:
    """Explicit order first (with extras appended), else numeric-aware sort of the union."""
    if labels is None:
        return _sorted_labels(np.concatenate([y_true, y_pred]))
    order = _require_labels(labels)
    known = {_label_key(label) for label in order}
    for value in np.concatenate([y_true, y_pred]):
        key = _label_key(value)
        if key not in known:
            known.add(key)
            order.append(_unwrap(value))
    return order


def _sorted_labels(values: Iterable[Any]) -> list[Any]:
    """Unique labels, numerically ordered when possible, alphabetically otherwise."""
    unique: dict[str, Any] = {}
    for value in values:
        unique.setdefault(_label_key(value), _unwrap(value))
    labels = list(unique.values())
    numeric = _numeric_labels(labels)
    if numeric is not None:
        positions = np.argsort(numeric, kind="stable")
        return [labels[int(position)] for position in positions]
    return sorted(labels, key=_label_key)


def _to_codes(values: np.ndarray, order: Sequence[Any]) -> np.ndarray:
    """Map labels to their position in ``order`` (the class code used by sklearn)."""
    index = {_label_key(label): position for position, label in enumerate(order)}
    codes = np.empty(values.size, dtype=np.int64)
    unknown: list[Any] = []
    for position, value in enumerate(values):
        key = _label_key(value)
        code = index.get(key)
        if code is None:
            unknown.append(value)
            continue
        codes[position] = code
    if unknown:
        raise ValueError(
            f"labels absent from the class order {list(order)}: {sorted(map(str, set(unknown)))[:5]}"
        )
    return codes


def _numeric_labels(order: Sequence[Any]) -> np.ndarray | None:
    """Numeric value of every label, or ``None`` when one label is not numeric-like."""
    try:
        return np.asarray([float(label) for label in order], dtype=float)
    except (TypeError, ValueError):
        return None


def _is_missing(value: Any) -> bool:
    """Return True for None, NaN and NaT-like values."""
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    if isinstance(value, np.datetime64):
        return bool(np.isnat(value))
    return False


def _unwrap(value: Any) -> Any:
    """Unwrap numpy scalars to plain Python values."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _label_key(value: Any) -> str:
    """Canonical comparison key so ``1``, ``1.0`` and ``"1"`` are one class."""
    plain = _unwrap(value)
    if isinstance(plain, float) and plain.is_integer():
        return str(int(plain))
    return str(plain)


def _group_keys(series: pl.Series) -> pl.Series:
    """Group column as a series, missing values named ``"(missing)"``."""
    values = [
        "(missing)" if _is_missing(value) else _unwrap(value)
        for value in series.to_list()
    ]
    name = series.name or "group"
    try:
        return pl.Series(name, values)
    except (TypeError, pl.exceptions.PolarsError):
        return pl.Series(name, values, dtype=pl.Object)


# ---------------------------------------------------------------------------
# scoring helpers
# ---------------------------------------------------------------------------
def _safe_balanced_accuracy(
    codes_true: np.ndarray,
    codes_pred: np.ndarray,
    accuracy: float,
) -> float:
    """Mean per-class recall over the classes present in ``y_true``.

    Computed here rather than with ``balanced_accuracy_score`` so that predicted
    labels absent from ``y_true`` stay silent instead of triggering sklearn's
    warning, and so that a single observed class falls back to accuracy.
    """
    true_classes = np.unique(codes_true)
    if true_classes.size < 2:
        return accuracy
    recalls = [
        float(np.mean(codes_pred[codes_true == code] == code)) for code in true_classes
    ]
    return float(np.mean(recalls))


def _safe_kappa(
    codes_true: np.ndarray,
    codes_pred: np.ndarray,
    present: np.ndarray,
    weights: str | None = None,
) -> float:
    """Cohen kappa, 0.0 when a single class makes it undefined."""
    if present.size < 2:
        return 0.0
    value = float(
        cohen_kappa_score(codes_true, codes_pred, labels=present, weights=weights)
    )
    return value if np.isfinite(value) else 0.0


def _ordinal_metrics(
    codes_true: np.ndarray,
    codes_pred: np.ndarray,
    present: np.ndarray,
    numeric: np.ndarray,
) -> dict[str, float]:
    """Quadratic weighted kappa, ordinal MAE and accuracy within one rank."""
    error = np.abs(numeric[codes_true] - numeric[codes_pred])
    return {
        "qwk": _safe_kappa(codes_true, codes_pred, present, weights="quadratic"),
        "mae_ordinal": float(np.mean(error)),
        "within_1_accuracy": float(np.mean(error <= 1.0 + 1e-9)),
    }


def _as_probability_matrix(
    proba: np.ndarray, codes: np.ndarray, n_classes: int
) -> np.ndarray:
    """Validate the probability matrix, clip negatives and renormalise the rows."""
    matrix = np.asarray(proba, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != n_classes:
        raise ValueError(f"proba must be (n, {n_classes}), got {matrix.shape}")
    if matrix.shape[0] != codes.size:
        raise ValueError(f"proba has {matrix.shape[0]} rows for {codes.size} labels")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("proba contains non-finite values")
    matrix = np.clip(matrix, 0.0, None)
    totals = matrix.sum(axis=1, keepdims=True)
    uniform = np.full_like(matrix, 1.0 / n_classes)
    return np.divide(matrix, totals, out=uniform, where=totals > 0)


def _macro_roc_auc(
    codes: np.ndarray, probabilities: np.ndarray, n_classes: int
) -> float:
    """Macro one-vs-rest ROC-AUC, skipping classes without both outcomes."""
    scores: list[float] = []
    for index in range(n_classes):
        positive = codes == index
        if positive.all() or not positive.any():
            continue
        scores.append(float(roc_auc_score(positive, probabilities[:, index])))
    return float(np.mean(scores)) if scores else float("nan")


def _call_metric(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Call ``metric_fn`` and coerce its result to a float."""
    result = metric_fn(y_true, y_pred)
    if isinstance(result, Mapping):
        raise TypeError(
            "metric_fn must return a scalar; pick a key from the metrics dict yourself"
        )
    return float(result)


def _validate_alpha(alpha: float) -> None:
    """Check a two-sided error rate."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
