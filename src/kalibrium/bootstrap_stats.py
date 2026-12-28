"""Bootstrap confidence intervals for classification metrics.

A run's split folder stores ``confusion.csv`` (rows = true labels, columns =
predicted labels, cells = counts). Those counts are a sufficient statistic for
the hard-label metrics. A non-parametric bootstrap resamples ``n`` rows with
replacement, which is equivalent to drawing cell counts from a multinomial with
the observed cell probabilities. Computing from the matrix keeps the cost
O(classes² × bootstraps) instead of O(rows × bootstraps), so a large test split
does not make a CI expensive.

The module never prints: it returns plain dicts that the CLI renders as TOON.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl

# Metrics recomputable from a confusion matrix. Probabilistic metrics (log loss,
# Brier, ROC-AUC, ECE) need the per-row probabilities, which are not stored in
# the confusion matrix, so they are deliberately not offered here.
SUPPORTED_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
    "cohen_kappa",
)


def confusion_from_split(
    run_dir: str | Path, split: str
) -> tuple[np.ndarray, list[str]] | None:
    """Load ``<run_dir>/<split>/confusion.csv`` as (matrix, labels).

    Returns ``None`` when the run predates the confusion writer or the split
    folder is missing; the caller then reports that the CI is unavailable.
    """
    path = Path(run_dir) / split / "confusion.csv"
    if not path.is_file():
        return None
    frame = pl.read_csv(path)
    if frame.width < 2:
        return None
    labels = [str(label) for label in frame[:, 0].to_list()]
    matrix = frame.select(frame.columns[1:]).to_numpy().astype(float, copy=False)
    if matrix.size == 0:
        return None
    return matrix, labels


def metrics_from_confusion(
    matrix: np.ndarray, labels: Sequence[str]
) -> dict[str, float]:
    """Hard-label metrics from a confusion matrix.

    Mirrors ``kalibrium.metrics.classification_metrics`` for the keys in
    ``SUPPORTED_METRICS``: same label universe (present in truth OR prediction),
    same zero-division policy, same balanced-accuracy and kappa fallbacks.
    """
    cells = np.asarray(matrix, dtype=float)
    total = float(cells.sum())
    if total <= 0:
        return {}
    row = cells.sum(axis=1)
    col = cells.sum(axis=0)
    tp = np.diag(cells)
    fp = col - tp
    fn = row - tp
    present = np.flatnonzero((row > 0) | (col > 0))
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(
        2 * tp,
        2 * tp + fp + fn,
        out=np.zeros_like(tp),
        where=(2 * tp + fp + fn) > 0,
    )
    accuracy = float(tp.sum() / total)
    support = row[present].sum()
    true_classes = np.flatnonzero(row > 0)
    if present.size < 2:
        kappa = 0.0
    else:
        expected = float(np.dot(row, col) / (total * total))
        kappa = (accuracy - expected) / (1 - expected) if expected < 1 else 0.0
    return {
        "n": total,
        "accuracy": accuracy,
        "precision_macro": float(precision[present].mean()) if present.size else 0.0,
        "recall_macro": float(recall[present].mean()) if present.size else 0.0,
        "f1_macro": float(f1[present].mean()) if present.size else 0.0,
        "f1_weighted": float(np.dot(f1[present], row[present]) / support)
        if support > 0
        else 0.0,
        "balanced_accuracy": float(recall[true_classes].mean())
        if true_classes.size >= 2
        else accuracy,
        "cohen_kappa": float(kappa),
    }


def bootstrap_ci(
    matrix: np.ndarray,
    labels: Sequence[str],
    metric: str,
    *,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Return a percentile bootstrap interval for one confusion-based metric."""
    if metric not in SUPPORTED_METRICS:
        return None
    values = metrics_from_confusion(matrix, labels)
    if not values:
        return None
    cells = np.asarray(matrix, dtype=float)
    total = float(cells.sum())
    probabilities = (cells / total).ravel()
    rng = np.random.default_rng(seed)
    from kalibrium._numba_kernels import METRIC_CODES, get_kernels

    kernels = get_kernels()
    metric_code = METRIC_CODES.get(metric)
    if kernels is not None and metric_code is not None:
        resamples = rng.multinomial(int(total), probabilities, size=n_boot).astype(
            np.float64
        )
        resamples = np.ascontiguousarray(resamples.reshape((n_boot, *cells.shape)))
        draws = kernels["confusion_metric_batch_nb"](resamples, metric_code)
    else:
        draws = np.empty(n_boot, dtype=float)
        for index in range(n_boot):
            resample = rng.multinomial(int(total), probabilities).reshape(cells.shape)
            draws[index] = metrics_from_confusion(resample, labels)[metric]
    lower, upper = np.percentile(draws, [(1 - level) * 50, (1 + level) * 50])
    return {
        "value": values[metric],
        "lo": float(lower),
        "hi": float(upper),
        "level": level,
        "n_boot": n_boot,
        "n_rows": int(total),
        "seed": seed,
    }
