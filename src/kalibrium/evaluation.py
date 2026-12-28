"""Per-split evaluation: metrics, confusion, calibration and the split folder.

A training run produces two different stories: how well the model fits the
rows it saw (``train``) and how well it generalises (``test``).  This module
never mixes them.  :func:`evaluate_split` writes one folder per split::

    results/<run>/test/
      metrics.json      classification, ordinal and probabilistic metrics
      confusion.csv     the count matrix, labels as index and columns
      recall.csv        diagonal / row total
      precision.csv     diagonal / column total
      per_class.csv     support, precision, recall, F1 per class
      reliability.csv   calibration curve (when probabilities are given)
      calibration.json  ECE, MCE, Brier, log loss (when probabilities are given)
      groups.csv        per-group table (when a group column is given)

The caller decides which split it writes; the CLI and ``RunHandle`` always pass
``split="test"`` for the generalisation story.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["evaluate_split", "split_metrics_frame", "toon_text"]

_ERROR_SUMMARY_SCHEMA = {
    "column": pl.String,
    "value": pl.String,
    "n_errors": pl.Int64,
    "n_rows": pl.Int64,
    "error_rate": pl.Float64,
    "error_types": pl.String,
}


def toon_text(payload: Any) -> str:
    """Encode a payload as TOON, after making every value JSON-safe."""
    from kalibrium._toon import toon_encode

    return (
        toon_encode(json.loads(json.dumps(payload, default=str, ensure_ascii=False)))
        + "\n"
    )


def _confusion_rows(matrix: np.ndarray, labels: Sequence[str]) -> list[dict[str, Any]]:
    """Flatten the matrix into the agent-readable ``true,pred,count`` table."""
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    rows: list[dict[str, Any]] = []
    for row, true_label in enumerate(labels):
        for column, pred_label in enumerate(labels):
            count = float(matrix[row, column])
            if count <= 0:
                continue
            rows.append(
                {
                    "true": str(true_label),
                    "pred": str(pred_label),
                    "count": int(count),
                    "row_share": float(count / support[row]) if support[row] else 0.0,
                    "col_share": float(count / predicted[column])
                    if predicted[column]
                    else 0.0,
                }
            )
    return rows


def _error_summary(
    errors: pl.DataFrame,
    frame: pl.DataFrame | None,
    carried: Sequence[str],
) -> pl.DataFrame:
    """Error count and rate per value of each carried column (month, stage...)."""
    if frame is None or errors.is_empty():
        return pl.DataFrame(schema=_ERROR_SUMMARY_SCHEMA)
    rows: list[dict[str, Any]] = []
    for column in carried:
        values = frame[column].cast(pl.String).fill_null("nan")
        # An id or a free-text column has as many values as rows: a per-value
        # summary would be noise. Only low-cardinality context is summarised.
        if values.n_unique() > 30:
            continue
        value_counts = values.value_counts()
        totals = {str(key): int(count) for key, count in value_counts.iter_rows()}
        keyed_errors = errors.with_columns(
            errors[column].cast(pl.String).fill_null("nan").alias("_error_key")
        )
        for (value,), block in keyed_errors.group_by("_error_key", maintain_order=True):
            total = int(totals.get(str(value), 0))
            error_types = block["error_type"].unique().sort().to_list()
            rows.append(
                {
                    "column": column,
                    "value": str(value),
                    "n_errors": int(block.height),
                    "n_rows": total,
                    "error_rate": float(block.height / total) if total else None,
                    "error_types": ", ".join(str(item) for item in error_types),
                }
            )
    if not rows:
        return pl.DataFrame(schema=_ERROR_SUMMARY_SCHEMA)
    return pl.DataFrame(rows).sort(["column", "n_errors"], descending=[False, True])


def _classification_errors(
    truth: pl.Series,
    prediction: pl.Series,
    *,
    abstain_label: str,
    proba: np.ndarray | None,
    classes: Sequence[Any],
    frame: pl.DataFrame | None,
    carry_columns: Sequence[str],
) -> tuple[pl.DataFrame, list[str]]:
    """One row per failure: carried columns, truth, prediction, type, confidence."""
    mask = truth.to_numpy() != prediction.to_numpy()
    positions = np.flatnonzero(mask)
    carried: list[str] = []
    if frame is not None:
        carried = [column for column in carry_columns if column in frame.columns]
    index_list = positions.tolist()
    truth_values = truth.gather(index_list)
    prediction_values = prediction.gather(index_list)
    columns: dict[str, pl.Series] = {
        "row_index": pl.Series("row_index", positions, dtype=pl.Int64)
    }
    if frame is not None:
        for column in carried:
            columns[column] = frame[column].gather(index_list).alias(column)
    columns["y_true"] = truth_values.alias("y_true")
    columns["y_pred"] = prediction_values.alias("y_pred")
    columns["error_type"] = pl.Series(
        "error_type",
        [
            "false_abstain"
            if str(pred) == abstain_label and str(true) != abstain_label
            else "missed_abstain"
            if str(true) == abstain_label and str(pred) != abstain_label
            else "wrong_label"
            for true, pred in zip(
                truth_values.to_list(), prediction_values.to_list(), strict=True
            )
        ],
        dtype=pl.String,
    )
    if proba is not None:
        matrix = np.nan_to_num(np.asarray(proba, dtype=float)[positions], nan=0.0)
        ordered = np.sort(matrix, axis=1)
        columns["confidence"] = pl.Series("confidence", matrix.max(axis=1))
        columns["margin"] = pl.Series(
            "margin",
            ordered[:, -1] - ordered[:, -2] if matrix.shape[1] > 1 else ordered[:, -1],
        )
        for index, label in enumerate(classes):
            columns[f"p_{label}"] = pl.Series(f"p_{label}", matrix[:, index])
    return pl.DataFrame(columns), carried


def _confusion_frames(
    matrix: np.ndarray, labels: Sequence[str]
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    label_list = list(labels)
    counts = pl.DataFrame(
        {
            "": pl.Series("", label_list, dtype=pl.String),
            **{
                str(label): pl.Series(str(label), matrix[:, index].astype(float))
                for index, label in enumerate(label_list)
            },
        }
    )
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    recall = np.divide(
        np.diag(matrix),
        support,
        out=np.zeros(len(labels), dtype=float),
        where=support > 0,
    )
    precision = np.divide(
        np.diag(matrix),
        predicted,
        out=np.zeros(len(labels), dtype=float),
        where=predicted > 0,
    )
    recall_frame = pl.DataFrame({"label": label_list, "recall": recall})
    precision_frame = pl.DataFrame({"label": label_list, "precision": precision})
    return counts, recall_frame, precision_frame


def evaluate_split(
    directory: str | Path,
    *,
    split: str,
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    proba: Any = None,
    classes: Sequence[Any] | None = None,
    proba_classes: Sequence[Any] | None = None,
    group: Sequence[Any] | None = None,
    task: str = "classification",
    n_bins: int = 15,
    rows: pl.DataFrame | None = None,
    carry_columns: Sequence[str] | None = None,
    abstain_label: str = "ND",
) -> dict[str, Any]:
    """Score one split and write its proof folder.

    Args:
        directory: Destination, normally ``experiments/<exp>/results/<run>/<split>``.
        split: ``train``, ``valid`` or ``test``; stored and never inferred.
        y_true: Ground truth labels (or values for regression).
        y_pred: Predicted labels (or values).
        proba: Optional ``(n_rows, n_classes)`` probability matrix.
        classes: Class order matching the probability columns.
        proba_classes: Labels of the probability columns when they are a subset
            of ``classes`` (for example 1-4 when the label set also holds ND).
            Defaults to ``classes``.
        group: Optional per-row group used for the per-group table.
        task: ``classification`` or ``regression``.
        n_bins: Reliability bins.
        rows: Optional source frame, aligned row for row with ``y_true``. It
            lets the errors CSV carry the id, the month and the text of each
            failure so a human can read the case.
        carry_columns: Columns of ``rows`` copied into ``errors.csv`` (id,
            date/month, stage, text...). No column is carried by default.
        abstain_label: The label that means "no answer" (``ND``), used to type
            errors as ``missed_abstain`` / ``false_abstain``.

    Returns:
        ``{"split", "directory", "metrics", "files", "toon"}``.
    """
    from kalibrium import calibration
    from kalibrium import metrics as metric_ops

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    truth = pl.Series("truth", list(y_true))
    prediction = pl.Series("prediction", list(y_pred))
    if truth.is_empty():
        raise ValueError("cannot evaluate an empty split")
    if rows is not None and rows.height != len(truth):
        raise ValueError(
            f"rows has {rows.height} rows but the split has {len(truth)} predictions"
        )
    files: dict[str, str] = {}

    if task == "regression":
        truth_float = truth.cast(pl.Float64).to_numpy()
        prediction_float = prediction.cast(pl.Float64).to_numpy()
        values = metric_ops.regression_metrics(truth_float, prediction_float)
        residual = truth_float - prediction_float
        order = np.argsort(-np.abs(residual))
        error_columns: dict[str, pl.Series] = {
            "row_index": pl.Series("row_index", order, dtype=pl.Int64)
        }
        carried = (
            [column for column in (carry_columns or []) if column in rows.columns]
            if rows is not None
            else []
        )
        if rows is not None:
            for column in carried:
                error_columns[column] = rows[column].gather(order.tolist())
        error_columns.update(
            {
                "y_true": pl.Series("y_true", truth_float[order]),
                "y_pred": pl.Series("y_pred", prediction_float[order]),
                "residual": pl.Series("residual", residual[order]),
                "abs_error": pl.Series("abs_error", np.abs(residual)[order]),
                "error_type": pl.Series(
                    "error_type", ["residual"] * len(truth), dtype=pl.String
                ),
            }
        )
        errors = pl.DataFrame(error_columns)
        errors.write_csv(target / "errors.csv")
        files["errors"] = "errors.csv"
        payload: dict[str, Any] = {
            "split": split,
            "task": task,
            "n": int(len(truth)),
            "metrics": values,
            "errors": {"n": int(len(errors)), "file": "errors.csv"},
        }
        (target / "metrics.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (target / "report.toon").write_text(toon_text(payload), encoding="utf-8")
        files.update({"metrics": "metrics.json", "toon": "report.toon"})
        return {
            "split": split,
            "directory": str(target),
            "metrics": values,
            "files": files,
            "toon": payload,
        }

    label_list = [
        str(value)
        for value in (
            classes or sorted(set(truth.to_list()) | set(prediction.to_list()))
        )
    ]
    truth = truth.cast(pl.String).fill_null("nan")
    prediction = prediction.cast(pl.String).fill_null("nan")
    matrix_proba: np.ndarray | None = None
    proba_labels = [str(value) for value in (proba_classes or label_list)]
    if proba is not None:
        matrix_proba = np.asarray(proba, dtype=float)
        if matrix_proba.ndim != 2 or matrix_proba.shape[1] != len(proba_labels):
            raise ValueError(
                f"proba must be (n, {len(proba_labels)}); got {matrix_proba.shape}"
            )
    values = metric_ops.classification_metrics(
        truth.to_numpy(), prediction.to_numpy(), labels=label_list
    )
    matrix = metric_ops.confusion(
        truth.to_numpy(), prediction.to_numpy(), labels=label_list
    )
    counts, recall, precision = _confusion_frames(
        np.asarray(matrix, dtype=float), label_list
    )
    counts.write_csv(target / "confusion.csv")
    recall.write_csv(target / "recall.csv")
    precision.write_csv(target / "precision.csv")
    files.update(
        {
            "confusion": "confusion.csv",
            "recall": "recall.csv",
            "precision": "precision.csv",
        }
    )

    per_class = metric_ops.per_class_metrics(
        truth.to_numpy(), prediction.to_numpy(), label_list
    )
    per_class.write_csv(target / "per_class.csv")
    files["per_class"] = "per_class.csv"

    payload = {
        "split": split,
        "task": task,
        "n": int(len(truth)),
        "classes": label_list,
        "metrics": values,
        "confusion": {
            str(pred_label): {
                str(true_label): float(matrix[true_index, pred_index])
                for true_index, true_label in enumerate(label_list)
            }
            for pred_index, pred_label in enumerate(label_list)
        },
        "confusion_rows": _confusion_rows(np.asarray(matrix, dtype=float), label_list),
        "per_class": per_class.to_dicts(),
    }
    if matrix_proba is not None:
        truth_array = truth.to_numpy()
        known = np.isin(truth_array, proba_labels)
        known = known & np.isfinite(matrix_proba).all(axis=1)
        if not known.any():
            raise ValueError(
                f"no ground-truth label belongs to proba_classes {proba_labels}"
            )
        values.update(
            metric_ops.probabilistic_metrics(
                truth_array[known], matrix_proba[known], proba_labels
            )
        )
        report = calibration.calibration_report(
            truth_array[known], matrix_proba[known], proba_labels, n_bins=n_bins
        )
        curve = calibration.reliability_curve(
            truth_array[known], matrix_proba[known], proba_labels, n_bins=n_bins
        )
        curve.write_csv(target / "reliability.csv")
        (target / "calibration.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        payload["calibration"] = {**report, "n": int(known.sum())}
        payload["reliability"] = curve.to_dicts()
        files.update(
            {"reliability": "reliability.csv", "calibration": "calibration.json"}
        )

    errors, carried = _classification_errors(
        truth,
        prediction,
        abstain_label=abstain_label,
        proba=matrix_proba,
        classes=proba_labels,
        frame=rows,
        carry_columns=carry_columns or [],
    )
    errors.write_csv(target / "errors.csv")
    summary = _error_summary(errors, rows, carried)
    summary.write_csv(target / "errors_summary.csv")
    files.update({"errors": "errors.csv", "errors_summary": "errors_summary.csv"})
    payload["errors"] = {
        "n": int(len(errors)),
        "file": "errors.csv",
        "summary_file": "errors_summary.csv",
        "by_column": summary.to_dicts(),
        "counts_by_type": {
            str(key): int(value)
            for key, value in errors["error_type"].value_counts().iter_rows()
        },
    }

    if group is not None:
        frame = pl.DataFrame(
            {
                "group": list(group),
                "y_true": truth.to_list(),
                "y_pred": prediction.to_list(),
            }
        )
        grouped = metric_ops.metrics_by_group(
            frame, "group", "y_true", "y_pred", labels=label_list
        )
        grouped.write_csv(target / "groups.csv")
        payload["by_group"] = grouped.to_dicts()
        files["groups"] = "groups.csv"

    (target / "metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    (target / "report.toon").write_text(toon_text(payload), encoding="utf-8")
    files.update({"metrics": "metrics.json", "toon": "report.toon"})
    return {
        "split": split,
        "directory": str(target),
        "metrics": values,
        "files": files,
        "toon": payload,
    }


def split_metrics_frame(summary: dict[str, Any]) -> pl.DataFrame:
    """Flatten one :func:`evaluate_split` result into a metric table row."""
    flat = {"split": summary["split"], "n": summary["metrics"].get("n", 0)}
    flat.update(
        {
            key: value
            for key, value in summary["metrics"].items()
            if isinstance(value, (int, float))
        }
    )
    return pl.DataFrame([flat])


def build_run_toon(store: Any, run_ref: str) -> Path:
    """Rebuild ``toon/run.toon`` for a run that predates the TOON reports.

    It reads the store (every metric with its split and group) and the CSV
    tables the run already wrote (confusion, per class, groups), so an old run
    becomes as readable as a new one without retraining.
    """
    run_id = store.resolve_run_id(run_ref)
    detail = store.get_run(run_id)
    if not detail.run_dir:
        raise ValueError(f"run {run_id[:8]} has no results folder")
    run_dir = store.abs(detail.run_dir)
    tables: dict[str, list[dict[str, Any]]] = {}
    if run_dir.is_dir():
        for path in sorted(run_dir.rglob("*.csv")):
            if path.name.startswith("predictions"):
                continue
            try:
                frame = pl.read_csv(path)
            except (OSError, ValueError, pl.exceptions.PolarsError):
                continue
            tables[path.relative_to(run_dir).as_posix()] = frame.to_dicts()

    latest: dict[str, dict[str, float]] = {}
    groups: dict[str, dict[str, float]] = {}
    for metric in store.all_metrics(run_id):
        value = metric.get("value")
        if value is None:
            continue
        split = str(metric.get("split") or "run")
        key = str(metric.get("key"))
        group = str(metric.get("grp") or "")
        if group:
            groups.setdefault(f"{split}/{group}", {})[key] = float(value)
        else:
            latest.setdefault(split, {})[key] = float(value)

    payload = {
        "run": {
            "id": detail.id,
            "name": detail.name,
            "experiment": detail.experiment,
            "kind": detail.kind,
            "status": str(detail.status),
            "seed": detail.seed,
            "config": None if detail.config is None else detail.config.ref,
            "datasets": {
                role: version.ref for role, version in detail.datasets.items()
            },
            "params": dict(detail.params),
            "tags": dict(detail.tags),
            "run_dir": detail.run_dir,
        },
        "splits": {
            split: {"metrics": values} for split, values in sorted(latest.items())
        },
        "groups": groups,
        "tables": tables,
    }
    toon_dir = run_dir / "toon"
    toon_dir.mkdir(parents=True, exist_ok=True)
    target = toon_dir / "run.toon"
    target.write_text(toon_text(payload), encoding="utf-8")
    for split, values in payload["splits"].items():
        (toon_dir / f"{split}.toon").write_text(
            toon_text({"split": split, **values}), encoding="utf-8"
        )
    return target
