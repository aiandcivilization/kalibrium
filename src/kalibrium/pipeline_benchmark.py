"""Benchmark a multi-stage cascade instead of a single model.

A production pipeline is often a chain of stages where the first stage that
claims a row decides it: a rule that abstains, a regex decoder that reads an
explicit note, a gate that flags unusable text, then an ML model for the rest.
Scoring only the final model hides which stage made each error.

This module has three layers:

* :class:`StageOutput` / :class:`Stage` / :class:`FunctionStage` define a stage;
  :class:`CascadePipeline` runs the chain and records ``pred``, ``stage`` and
  ``stage_order`` for every row (first claiming stage wins).
* :func:`from_predictions` canonicalises a pipeline whose outputs already exist
  (a production table) into the same schema.
* :class:`PipelineBenchmark` scores the whole cascade and every stage, then
  :class:`PipelineReport` logs and saves the result.

Labels are compared on their canonical string key, so ``1``, ``1.0`` and ``"1"``
are one class, exactly like :mod:`kalibrium.metrics`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import polars as pl
import yaml
from kalibrium.metrics import (
    classification_metrics,
    confusion,
    wilson_interval,
)
from kalibrium.metrics import (
    to_metric_values as metrics_to_values,
)
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from kalibrium.ontology import MetricValue

UNCLAIMED_STAGE = "unclaimed"
"""Stage name given to rows that no stage claims."""

_ERROR_TYPES = ("wrong_label", "false_abstain", "missed_abstain")
_RESERVED_COLUMNS = frozenset({"pred", "stage", "stage_order", "stage_kind"})
_GROUP_STAGE_COLUMNS = [
    "group_col",
    "group",
    "stage",
    "n",
    "share",
    "accuracy",
    "accuracy_lo",
    "accuracy_hi",
]
_CONFIDENCE_COLUMNS = [
    "confidence",
    "n",
    "share",
    "accuracy",
    "accuracy_lo",
    "accuracy_hi",
    "coverage",
    "abstention_rate",
    "top_stage",
    "top_stage_share",
]
_ERROR_COLUMNS = [
    "row_id",
    "stage",
    "stage_order",
    "y_true",
    "pred",
    "error_type",
    "stage_kind",
]
_COUNTERFACTUAL_COLUMNS = [
    "stage",
    "n",
    "share",
    "current_accuracy",
    "global_accuracy",
    "oracle_accuracy",
    "removal_accuracy",
    "delta_oracle",
    "delta_removal",
]


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------
@dataclass
class StageOutput:
    """What one stage returns for the whole frame.

    Attributes:
        mask_claimed: Boolean array, one entry per input row. Only rows that
            this stage decides and that no earlier stage claimed are kept.
        prediction: Label per row (a scalar is broadcast). Values outside the
            claimed mask are ignored.
        proba: Optional class probabilities as a ``DataFrame`` or a mapping
            ``class -> values``; each column becomes ``p_<class>``.
        info: Optional per-row review columns, for example
            ``{"detection_rule": rules}``.
    """

    mask_claimed: np.ndarray | Sequence[bool]
    prediction: np.ndarray | Sequence[Any] | Any
    proba: pl.DataFrame | Mapping[str, Any] | None = None
    info: dict[str, Any] | None = None


@runtime_checkable
class Stage(Protocol):
    """Anything with a name, a kind and a ``decide`` method."""

    name: str
    kind: str

    def decide(self, df: pl.DataFrame) -> StageOutput:
        """Claim a subset of ``df`` rows and predict a label for each."""
        ...


@dataclass
class FunctionStage:
    """Wrap a plain ``df -> StageOutput`` (or tuple) function as a stage.

    The function may return a :class:`StageOutput`, ``(mask, prediction)`` or
    ``(mask, prediction, proba)``.
    """

    name: str
    kind: str
    fn: Callable[[pl.DataFrame], Any]

    def decide(self, df: pl.DataFrame) -> StageOutput:
        result = self.fn(df)
        if isinstance(result, StageOutput):
            return result
        if isinstance(result, tuple):
            if len(result) == 2:
                return StageOutput(result[0], result[1])
            if len(result) == 3:
                return StageOutput(result[0], result[1], result[2])
        raise TypeError(
            f"stage {self.name!r} returned {type(result).__name__}; "
            "expected StageOutput or a 2/3-tuple"
        )


@dataclass
class CascadePipeline:
    """Run stages in order; the first stage that claims a row decides it.

    Args:
        stages: Ordered stages.
        abstain_label: Label used for rows no stage claims.
    """

    stages: Sequence[Stage]
    abstain_label: str = "ND"

    UNCLAIMED = UNCLAIMED_STAGE

    def __post_init__(self) -> None:
        names = [stage.name for stage in self.stages]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate stage names: {duplicates}")

    def run(self, df: pl.DataFrame) -> pl.DataFrame:
        """Decide every row and return the pipeline output frame.

        Returns:
            A frame in the same row order as ``df`` with ``pred``, ``stage``,
            ``stage_order`` (0 for unclaimed), ``stage_kind``, optional
            ``p_<class>`` columns and one column per stage info key.
        """
        n_rows = len(df)
        pred = np.full(n_rows, self.abstain_label, dtype=object)
        stage = np.full(n_rows, self.UNCLAIMED, dtype=object)
        order = np.zeros(n_rows, dtype=np.int64)
        kind = np.full(n_rows, "unclaimed", dtype=object)
        claimed = np.zeros(n_rows, dtype=bool)
        probabilities: dict[str, np.ndarray] = {}
        info_columns: dict[str, np.ndarray] = {}
        taken: set[str] = set(_RESERVED_COLUMNS)

        for position, current in enumerate(self.stages, start=1):
            mask, values, proba, info = _validated_output(
                current.decide(df), n_rows, current.name
            )
            mask = mask & ~claimed
            if not mask.any():
                continue
            pred[mask] = values[mask]
            stage[mask] = current.name
            order[mask] = position
            kind[mask] = current.kind
            claimed |= mask
            for class_label, column in _proba_items(proba, n_rows, current.name):
                target = probabilities.setdefault(
                    f"p_{class_label}", np.full(n_rows, np.nan, dtype=float)
                )
                target[mask] = column[mask]
            for key, column in _info_items(info, n_rows, current.name):
                name = _info_column_name(key, current.name, taken)
                values_array = np.full(n_rows, None, dtype=object)
                values_array[mask] = column[mask]
                info_columns[name] = values_array

        columns: dict[str, Any] = {
            "pred": _series_from_array("pred", pred),
            "stage": _series_from_array("stage", stage),
            "stage_order": _series_from_array("stage_order", order),
            "stage_kind": _series_from_array("stage_kind", kind),
            **probabilities,
        }
        for name, values_array in info_columns.items():
            columns[name] = _series_from_array(name, values_array)
        return pl.DataFrame(columns)


def from_predictions(
    df: pl.DataFrame,
    pred_col: str,
    stage_col: str,
    proba_cols: Sequence[str] | Mapping[str, str] | None = None,
    *,
    stage_order: Sequence[str] | Mapping[str, int] | None = None,
    abstain_label: str = "ND",
) -> pl.DataFrame:
    """Canonicalise an existing pipeline output table for benchmarking.

    Missing predictions become ``abstain_label``; missing stages become
    ``"unclaimed"``. Every input column is kept, so the labelled columns
    (truth, period, confidence, comments) remain available for grouping and
    review.

    Args:
        df: Production table with one row per scored example.
        pred_col: Existing prediction column (NaN means abstention).
        stage_col: Existing deciding-stage column.
        proba_cols: Optional mapping ``class -> column``, or a sequence of
            columns holding ``p_<class>`` / ``proba_<class>`` / ``<class>``.
        stage_order: Pipeline order, as names or as ``name -> rank`` mapping.
            Defaults to the order of first appearance.
        abstain_label: Label written where the prediction is missing.

    Returns:
        A copy of ``df`` with ``pred``, ``stage``, ``stage_order`` and
        ``p_<class>`` columns added.
    """
    for column in (pred_col, stage_col):
        if column not in df.columns:
            raise KeyError(f"missing column {column!r} in frame {list(df.columns)}")

    frame = df.clone()
    stage_names = [
        UNCLAIMED_STAGE if _is_missing(value) else str(value)
        for value in df[stage_col].to_list()
    ]
    frame = frame.with_columns(pl.Series("stage", stage_names))
    frame = frame.with_columns(
        pl.Series("pred", _canonical_series(df[pred_col], fill=abstain_label))
    )
    ranking = _stage_ranking(stage_names, stage_order)
    frame = frame.with_columns(
        pl.Series("stage_order", [ranking[name] for name in stage_names])
    )

    for class_label, column in _proba_column_map(proba_cols).items():
        if column not in df.columns:
            raise KeyError(f"missing probability column {column!r}")
        frame = frame.with_columns(
            df[column].cast(pl.Float64).alias(f"p_{class_label}")
        )
    return frame


# ---------------------------------------------------------------------------
# report models
# ---------------------------------------------------------------------------
class GlobalStats(BaseModel):
    """Whole-cascade scores, with abstention treated as its own class."""

    model_config = ConfigDict(extra="forbid")

    n: int
    accuracy: float
    accuracy_lo: float
    accuracy_hi: float
    coverage: float
    covered_n: int
    accuracy_covered: float | None
    abstention_precision: float | None
    abstention_recall: float | None
    abstention_f1: float | None
    metrics: dict[str, float]


class StageStats(BaseModel):
    """Scores and error attribution for one deciding stage."""

    model_config = ConfigDict(extra="forbid")

    stage: str
    order: int
    kind: str
    n: int
    share: float
    accuracy: float
    accuracy_lo: float
    accuracy_hi: float
    f1_macro: float | None
    within_1_accuracy: float | None
    abstain_rate: float
    errors: int
    error_share: float
    confusion: list[list[int]]
    oracle_accuracy: float
    removal_accuracy: float | None
    delta_oracle: float
    delta_removal: float | None


class PipelineReport(BaseModel):
    """Full cascade evaluation: global, per stage, per group, errors."""

    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    n_rows: int
    classes: list[str]
    abstain_label: str
    group_cols: list[str] = Field(default_factory=list)
    confidence_col: str | None = None
    ordinal: bool = True
    alpha: float = 0.05
    global_: GlobalStats = Field(alias="global")
    stages: list[StageStats] = Field(default_factory=list)
    counterfactual: pl.DataFrame = Field(default_factory=pl.DataFrame, exclude=True)
    group_stage: pl.DataFrame = Field(default_factory=pl.DataFrame, exclude=True)
    by_confidence: pl.DataFrame = Field(default_factory=pl.DataFrame, exclude=True)
    errors: pl.DataFrame = Field(default_factory=pl.DataFrame, exclude=True)

    def stage(self, name: str) -> StageStats:
        """Return the stats of one stage, raising when it is absent."""
        for entry in self.stages:
            if entry.stage == name:
                return entry
        raise KeyError(
            f"unknown stage {name!r}; known: {[s.stage for s in self.stages]}"
        )

    def to_metric_values(self, split: str = "", step: int = 0) -> list[MetricValue]:
        """Flatten the report into store-ready :class:`MetricValue` rows.

        Naming: global keys stay bare (``accuracy``), a stage metric is
        ``stage=<name>/accuracy`` and a grouped metric carries
        ``group="<column>=<value>"``. Confidence levels use
        ``confidence=<level>/accuracy``.
        """
        values = metrics_to_values(self.global_.metrics, split=split, step=step)
        values += metrics_to_values(
            {
                "accuracy_lo": self.global_.accuracy_lo,
                "accuracy_hi": self.global_.accuracy_hi,
                "coverage": self.global_.coverage,
                "accuracy_covered": self.global_.accuracy_covered,
                "abstention_precision": self.global_.abstention_precision,
                "abstention_recall": self.global_.abstention_recall,
                "abstention_f1": self.global_.abstention_f1,
            },
            split=split,
            step=step,
        )

        for entry in self.stages:
            block = {
                "n": entry.n,
                "share": entry.share,
                "accuracy": entry.accuracy,
                "accuracy_lo": entry.accuracy_lo,
                "accuracy_hi": entry.accuracy_hi,
                "f1_macro": entry.f1_macro,
                "within_1_accuracy": entry.within_1_accuracy,
                "abstain_rate": entry.abstain_rate,
                "errors": entry.errors,
                "error_share": entry.error_share,
                "oracle_accuracy": entry.oracle_accuracy,
                "removal_accuracy": entry.removal_accuracy,
                "delta_oracle": entry.delta_oracle,
                "delta_removal": entry.delta_removal,
            }
            prefixed = {
                f"stage={entry.stage}/{key}": value for key, value in block.items()
            }
            values += metrics_to_values(prefixed, split=split, step=step)

        for row in self.group_stage.iter_rows(named=True):
            group = f"{row['group_col']}={row['group']}"
            prefix = "" if row["stage"] == "all" else f"stage={row['stage']}/"
            values += metrics_to_values(
                {
                    f"{prefix}accuracy": row["accuracy"],
                    f"{prefix}accuracy_lo": row["accuracy_lo"],
                    f"{prefix}accuracy_hi": row["accuracy_hi"],
                    f"{prefix}n": row["n"],
                    f"{prefix}share": row["share"],
                },
                split=split,
                step=step,
                group=group,
            )

        for row in self.by_confidence.iter_rows(named=True):
            prefix = f"confidence={row['confidence']}/"
            values += metrics_to_values(
                {
                    f"{prefix}n": row["n"],
                    f"{prefix}share": row["share"],
                    f"{prefix}accuracy": row["accuracy"],
                    f"{prefix}accuracy_lo": row["accuracy_lo"],
                    f"{prefix}accuracy_hi": row["accuracy_hi"],
                    f"{prefix}coverage": row["coverage"],
                    f"{prefix}abstention_rate": row["abstention_rate"],
                },
                split=split,
                step=step,
            )
        return values

    def save(self, directory: str | Path) -> list[Path]:
        """Write CSV tables plus ``report.yaml``; return the written paths."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []

        stage_rows = [
            entry.model_dump(mode="json", exclude={"confusion"})
            for entry in self.stages
        ]
        written.append(_write_csv(pl.DataFrame(stage_rows), target / "stages.csv"))
        # The nested metrics mapping is flattened to its Python text form so the
        # CSV keeps the single-cell representation that pandas wrote.
        global_row = {
            key: str(value) if isinstance(value, (Mapping, list, tuple)) else value
            for key, value in self.global_.model_dump(mode="json").items()
        }
        written.append(
            _write_csv(
                pl.DataFrame([global_row]),
                target / "global.csv",
            )
        )
        written.append(_write_csv(self.counterfactual, target / "counterfactual.csv"))
        written.append(_write_csv(self.group_stage, target / "group_stage.csv"))
        written.append(_write_csv(self.by_confidence, target / "by_confidence.csv"))
        written.append(_write_csv(self.errors, target / "errors.csv"))

        used: set[str] = set()
        for entry in self.stages:
            slug = _unique_slug(entry.stage, used)
            # Polars has no row index: carry the former index as the first column.
            confusion_columns: dict[str, Any] = {"true\\pred": list(self.classes)}
            for column_index, class_label in enumerate(self.classes):
                confusion_columns[str(class_label)] = [
                    int(row[column_index]) for row in entry.confusion
                ]
            frame = pl.DataFrame(confusion_columns)
            written.append(_write_csv(frame, target / f"confusion_{slug}.csv"))

        payload = {
            "n_rows": self.n_rows,
            "classes": self.classes,
            "abstain_label": self.abstain_label,
            "group_cols": self.group_cols,
            "confidence_col": self.confidence_col,
            "ordinal": self.ordinal,
            "alpha": self.alpha,
            "global": self.global_.model_dump(mode="json"),
            "stages": stage_rows,
            "counterfactual": _records(self.counterfactual),
            "group_stage": _records(self.group_stage),
            "by_confidence": _records(self.by_confidence),
            "errors": _records(self.errors),
        }
        report_path = target / "report.yaml"
        report_path.write_text(
            yaml.safe_dump(_plain(payload), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        written.append(report_path)
        return written


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------
@dataclass
class PipelineBenchmark:
    """Score a cascade and attribute every success and error to its stage.

    Args:
        classes: Label universe in display order; the abstain label is appended
            when missing. Every label is canonicalised to a string.
        abstain_label: The abstention label (``"ND"`` by default).
        group_cols: Columns to break down, typically ``("period_month",)``.
        confidence_col: Optional human label confidence column.
        ordinal: Compute within-1 accuracy on numeric rows when true.
        fallback_col: Column holding the prediction a stage's rows would get
            from the next stage, or a mapping ``stage -> column``. Without it,
            the removal counterfactual is left as ``None``.
        alpha: Two-sided error rate of the Wilson intervals.
        stage_kinds: Optional ``stage -> kind`` mapping.
        info_cols: Review columns copied into the error table. Defaults to every
            non-reserved input column.
    """

    classes: Sequence[Any]
    abstain_label: str = "ND"
    group_cols: Sequence[str] = ()
    confidence_col: str | None = None
    ordinal: bool = True
    fallback_col: str | Mapping[str, str] | None = None
    alpha: float = 0.05
    stage_kinds: Mapping[str, str] | None = None
    info_cols: Sequence[str] | None = None

    def __post_init__(self) -> None:
        self.abstain_label = _canonical(self.abstain_label)
        labels = [_canonical(label) for label in self.classes]
        if not labels:
            raise ValueError("classes must not be empty")
        if self.abstain_label not in labels:
            labels.append(self.abstain_label)
        if len(set(labels)) != len(labels):
            raise ValueError(
                f"classes contain duplicates after canonicalisation: {labels}"
            )
        self.classes = labels
        self.group_cols = tuple(str(column) for column in self.group_cols)
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha!r}")

    # -- public ------------------------------------------------------------
    def evaluate(self, results_df: pl.DataFrame, y_true_col: str) -> PipelineReport:
        """Score the cascade in ``results_df`` against ``y_true_col``."""
        duplicated = sorted(
            {
                column
                for column in results_df.columns
                if results_df.columns.count(column) > 1
            }
        )
        if duplicated:
            raise ValueError(
                "results_df has duplicated column names "
                f"{sorted(set(duplicated))}; rename them before evaluating "
                "(a stage info column and an input column often collide)"
            )
        required = ("pred", "stage", y_true_col)
        missing = [column for column in required if column not in results_df.columns]
        if missing:
            raise KeyError(
                f"missing columns {missing} in frame {list(results_df.columns)}"
            )
        for column in (*self.group_cols, self.confidence_col):
            if column is not None and column not in results_df.columns:
                raise KeyError(f"missing grouping column {column!r}")

        truth = _canonical_series(results_df[y_true_col], fill=None)
        if any(value is None for value in truth):
            count = sum(value is None for value in truth)
            raise ValueError(
                f"{y_true_col} contains {count} missing ground-truth label(s)"
            )
        pred = _canonical_series(results_df["pred"], fill=self.abstain_label)
        stage = np.asarray(
            _canonical_series(results_df["stage"], fill=UNCLAIMED_STAGE), dtype=object
        )
        truth_array = np.asarray(truth, dtype=object)
        pred_array = np.asarray(pred, dtype=object)
        n_rows = len(results_df)
        labels = _effective_labels(self.classes, truth, pred)

        order = _row_orders(results_df, stage)
        stage_kind = _stage_kind_series(results_df, stage, self.stage_kinds)
        present = _ordered_stages(stage, order)
        global_errors = int(np.sum(truth_array != pred_array))
        group_arrays = {
            column: _display_series(results_df[column]) for column in self.group_cols
        }
        confidence_array = (
            _display_series(results_df[self.confidence_col])
            if self.confidence_col is not None
            else None
        )

        global_stats = self._global_stats(truth, pred, labels)
        stage_entries: list[StageStats] = []
        masks: dict[str, np.ndarray] = {}
        baseline = global_stats.accuracy
        for name in present:
            mask = stage == name
            masks[name] = mask
            stage_entries.append(
                self._stage_stats(
                    name=name,
                    mask=mask,
                    order=int(np.min(order[mask])),
                    kind=_first_kind(stage_kind[mask]),
                    truth=truth_array[mask],
                    pred=pred_array[mask],
                    labels=labels,
                    n_rows=n_rows,
                    global_errors=global_errors,
                    baseline=baseline,
                )
            )

        counterfactual = self._counterfactual(
            results_df=results_df,
            truth=truth_array,
            pred=pred_array,
            masks=masks,
            baseline=baseline,
            n_rows=n_rows,
        )
        removal = {
            row["stage"]: row["removal_accuracy"]
            for row in counterfactual.iter_rows(named=True)
        }
        for entry in stage_entries:
            removed = removal.get(entry.stage)
            entry.removal_accuracy = removed
            entry.delta_removal = (
                None
                if removed is None or not np.isfinite(removed)
                else removed - baseline
            )

        group_stage = self._group_stage_frame(
            stage, truth_array, pred_array, order, group_arrays
        )
        by_confidence = self._confidence_frame(
            stage, truth_array, pred_array, order, confidence_array
        )
        errors = self._error_frame(
            results_df, y_true_col, truth, pred, stage, order, stage_kind
        )

        return PipelineReport(
            n_rows=n_rows,
            classes=labels,
            abstain_label=self.abstain_label,
            group_cols=list(self.group_cols),
            confidence_col=self.confidence_col,
            ordinal=self.ordinal,
            alpha=self.alpha,
            global_=global_stats,
            stages=stage_entries,
            counterfactual=counterfactual,
            group_stage=group_stage,
            by_confidence=by_confidence,
            errors=errors,
        )

    # -- blocks ------------------------------------------------------------
    def _global_stats(
        self, truth: list[str | None], pred: list[str | None], labels: list[str]
    ) -> GlobalStats:
        truth_array = np.asarray(truth, dtype=object)
        pred_array = np.asarray(pred, dtype=object)
        metrics = classification_metrics(truth_array, pred_array, labels=labels)
        n_rows = int(truth_array.size)
        correct = int(np.sum(truth_array == pred_array))
        low, high = wilson_interval(correct, n_rows, self.alpha)

        covered = pred_array != self.abstain_label
        covered_n = int(np.sum(covered))
        accuracy_covered = (
            float(np.mean(truth_array[covered] == pred_array[covered]))
            if covered_n
            else None
        )
        predicted_abstain = pred_array == self.abstain_label
        true_abstain = truth_array == self.abstain_label
        true_positive = int(np.sum(predicted_abstain & true_abstain))
        precision = (
            true_positive / int(np.sum(predicted_abstain))
            if predicted_abstain.any()
            else None
        )
        recall = (
            true_positive / int(np.sum(true_abstain)) if true_abstain.any() else None
        )
        f1 = _f1(precision, recall)
        return GlobalStats(
            n=n_rows,
            accuracy=float(metrics["accuracy"]),
            accuracy_lo=low,
            accuracy_hi=high,
            coverage=covered_n / n_rows if n_rows else 0.0,
            covered_n=covered_n,
            accuracy_covered=accuracy_covered,
            abstention_precision=precision,
            abstention_recall=recall,
            abstention_f1=f1,
            metrics={key: float(value) for key, value in metrics.items()},
        )

    def _stage_stats(
        self,
        *,
        name: str,
        mask: np.ndarray,
        order: int,
        kind: str,
        truth: np.ndarray,
        pred: np.ndarray,
        labels: list[str],
        n_rows: int,
        global_errors: int,
        baseline: float,
    ) -> StageStats:
        n_stage = int(mask.sum())
        errors = int(np.sum(truth != pred))
        correct = n_stage - errors
        accuracy = correct / n_stage if n_stage else 0.0
        low, high = (
            wilson_interval(correct, n_stage, self.alpha) if n_stage else (0.0, 1.0)
        )
        block = classification_metrics(truth, pred, labels=labels) if n_stage else {}
        oracle_accuracy = baseline + errors / n_rows if n_rows else baseline
        return StageStats(
            stage=name,
            order=order,
            kind=kind,
            n=n_stage,
            share=n_stage / n_rows if n_rows else 0.0,
            accuracy=accuracy,
            accuracy_lo=low,
            accuracy_hi=high,
            f1_macro=float(block["f1_macro"]) if n_stage >= 2 else None,
            within_1_accuracy=_within_1(truth, pred) if self.ordinal else None,
            abstain_rate=(
                float(np.mean(pred == self.abstain_label)) if n_stage else 0.0
            ),
            errors=errors,
            error_share=errors / global_errors if global_errors else 0.0,
            confusion=confusion(truth, pred, labels=labels).astype(int).tolist(),
            oracle_accuracy=oracle_accuracy,
            removal_accuracy=None,
            delta_oracle=oracle_accuracy - baseline,
            delta_removal=None,
        )

    def _counterfactual(
        self,
        *,
        results_df: pl.DataFrame,
        truth: np.ndarray,
        pred: np.ndarray,
        masks: Mapping[str, np.ndarray],
        baseline: float,
        n_rows: int,
    ) -> pl.DataFrame:
        rows: list[dict[str, Any]] = []
        for name, mask in masks.items():
            oracle_pred = pred.copy()
            oracle_pred[mask] = truth[mask]
            oracle_accuracy = float(np.mean(oracle_pred == truth))
            removal_accuracy = self._removal_accuracy(
                results_df, name, mask, truth, pred
            )
            current = float(np.mean(pred[mask] == truth[mask])) if mask.any() else 0.0
            rows.append(
                {
                    "stage": name,
                    "n": int(mask.sum()),
                    "share": float(mask.mean()) if n_rows else 0.0,
                    "current_accuracy": current,
                    "global_accuracy": baseline,
                    "oracle_accuracy": oracle_accuracy,
                    "removal_accuracy": removal_accuracy,
                    "delta_oracle": oracle_accuracy - baseline,
                    "delta_removal": (
                        None
                        if removal_accuracy is None
                        else removal_accuracy - baseline
                    ),
                }
            )
        return _rows_frame(rows, _COUNTERFACTUAL_COLUMNS)

    def _removal_accuracy(
        self,
        results_df: pl.DataFrame,
        stage: str,
        mask: np.ndarray,
        truth: np.ndarray,
        pred: np.ndarray,
    ) -> float | None:
        column = self._fallback_column(stage)
        if column is None or column not in results_df.columns:
            return None
        fallback = _canonical_series(results_df[column], fill=self.abstain_label)
        fallback_array = np.asarray(fallback, dtype=object)
        removed = pred.copy()
        removed[mask] = fallback_array[mask]
        return float(np.mean(removed == truth))

    def _fallback_column(self, stage: str) -> str | None:
        if self.fallback_col is None:
            return None
        if isinstance(self.fallback_col, Mapping):
            column = self.fallback_col.get(stage)
            return None if column is None else str(column)
        return str(self.fallback_col)

    def _group_stage_frame(
        self,
        stage: np.ndarray,
        truth: np.ndarray,
        pred: np.ndarray,
        order: np.ndarray,
        group_arrays: Mapping[str, np.ndarray],
    ) -> pl.DataFrame:
        if not self.group_cols:
            return _rows_frame([], _GROUP_STAGE_COLUMNS)
        present = _ordered_stages(stage, order)
        rows: list[dict[str, Any]] = []
        for group_col in self.group_cols:
            values = group_arrays[group_col]
            for group in sorted(set(np.asarray(values).tolist()), key=str):
                in_group = values == group
                n_group = int(in_group.sum())
                if n_group == 0:
                    continue
                correct = int(np.sum(truth[in_group] == pred[in_group]))
                low, high = wilson_interval(correct, n_group, self.alpha)
                rows.append(
                    {
                        "group_col": group_col,
                        "group": group,
                        "stage": "all",
                        "n": n_group,
                        "share": 1.0,
                        "accuracy": correct / n_group,
                        "accuracy_lo": low,
                        "accuracy_hi": high,
                    }
                )
                for name in present:
                    in_stage = in_group & (stage == name)
                    n_stage = int(in_stage.sum())
                    if n_stage == 0:
                        continue
                    stage_correct = int(np.sum(truth[in_stage] == pred[in_stage]))
                    stage_low, stage_high = wilson_interval(
                        stage_correct, n_stage, self.alpha
                    )
                    rows.append(
                        {
                            "group_col": group_col,
                            "group": group,
                            "stage": name,
                            "n": n_stage,
                            "share": n_stage / n_group,
                            "accuracy": stage_correct / n_stage,
                            "accuracy_lo": stage_low,
                            "accuracy_hi": stage_high,
                        }
                    )
        return _rows_frame(rows, _GROUP_STAGE_COLUMNS)

    def _confidence_frame(
        self,
        stage: np.ndarray,
        truth: np.ndarray,
        pred: np.ndarray,
        order: np.ndarray,
        levels: np.ndarray | None,
    ) -> pl.DataFrame:
        if self.confidence_col is None or levels is None:
            return _rows_frame([], _CONFIDENCE_COLUMNS)
        present_stages = _ordered_stages(stage, order)
        rows: list[dict[str, Any]] = []
        n_rows = len(levels)
        for level in _level_order(levels):
            in_level = levels == level
            n_level = int(in_level.sum())
            if n_level == 0:
                continue
            correct = int(np.sum(truth[in_level] == pred[in_level]))
            low, high = wilson_interval(correct, n_level, self.alpha)
            covered = pred[in_level] != self.abstain_label
            counts = {
                name: int(np.sum(in_level & (stage == name))) for name in present_stages
            }
            top_stage = max(counts, key=lambda name: (counts[name], name))
            rows.append(
                {
                    "confidence": level,
                    "n": n_level,
                    "share": n_level / n_rows,
                    "accuracy": correct / n_level,
                    "accuracy_lo": low,
                    "accuracy_hi": high,
                    "coverage": float(np.mean(covered)),
                    "abstention_rate": 1.0 - float(np.mean(covered)),
                    "top_stage": top_stage,
                    "top_stage_share": counts[top_stage] / n_level,
                }
            )
        return _rows_frame(rows, _CONFIDENCE_COLUMNS)

    def _error_frame(
        self,
        results_df: pl.DataFrame,
        y_true_col: str,
        truth: list[str | None],
        pred: list[str | None],
        stage: np.ndarray,
        order: np.ndarray,
        stage_kind: np.ndarray,
    ) -> pl.DataFrame:
        truth_array = np.asarray(truth, dtype=object)
        pred_array = np.asarray(pred, dtype=object)
        wrong = truth_array != pred_array
        if not wrong.any():
            return _rows_frame([], _ERROR_COLUMNS)

        excluded = set(_RESERVED_COLUMNS) | {y_true_col, self.confidence_col}
        excluded.update(self.group_cols)
        for stage_name in np.unique(stage):
            column = self._fallback_column(str(stage_name))
            if column is not None:
                excluded.add(column)
        candidates = [
            column
            for column in results_df.columns
            if column not in excluded and not str(column).startswith("p_")
        ]
        if self.info_cols is not None:
            candidates = [
                column for column in self.info_cols if column in results_df.columns
            ]

        # Polars has no row index: row_id is the zero-based row position.
        indices = np.flatnonzero(wrong)
        frame_columns: dict[str, Any] = {
            "row_id": indices.astype(np.int64),
            "stage": stage[indices].tolist(),
            "stage_order": order[indices],
            "y_true": truth_array[indices].tolist(),
            "pred": pred_array[indices].tolist(),
        }
        if self.confidence_col is not None:
            frame_columns["confidence"] = results_df[self.confidence_col].gather(
                indices
            )
        frame_columns["error_type"] = _error_types(
            truth_array[indices], pred_array[indices], self.abstain_label
        ).tolist()
        frame_columns["stage_kind"] = stage_kind[indices].tolist()
        for column in self.group_cols:
            frame_columns[column] = results_df[column].gather(indices)
        for column in candidates:
            frame_columns[column] = results_df[column].gather(indices)
        return pl.DataFrame(frame_columns)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _canonical(value: Any) -> str:
    """Canonical string key of one label."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value).strip()


def _is_missing(value: Any) -> bool:
    """Return true for null/NaN/NaT scalars without requiring pandas."""
    if value is None:
        return True
    if isinstance(value, (str, bytes)):
        return False
    try:
        result = np.isnat(value)
        if isinstance(result, (bool, np.bool_)):
            return bool(result)
    except (TypeError, ValueError):
        pass
    try:
        result = np.isnan(value)
        if isinstance(result, (bool, np.bool_)):
            return bool(result)
    except (TypeError, ValueError):
        pass
    return False


def _canonical_series(series: pl.Series, fill: str | None) -> list[str | None]:
    """Canonical labels; missing values become ``fill`` (or stay ``None``)."""
    values: list[str | None] = []
    for value in series.to_list():
        if _is_missing(value):
            values.append(fill)
        else:
            values.append(_canonical(value))
    return values


def _display_series(series: pl.Series) -> np.ndarray:
    """Group/confidence values as strings, missing values named ``(missing)``."""
    return np.asarray(
        [
            "(missing)" if _is_missing(value) else str(value)
            for value in series.to_list()
        ],
        dtype=object,
    )


def _effective_labels(
    classes: Sequence[str], truth: Sequence[str | None], pred: Sequence[str | None]
) -> list[str]:
    labels = list(classes)
    known = set(labels)
    for value in list(truth) + list(pred):
        if value is not None and value not in known:
            known.add(value)
            labels.append(value)
    return labels


def _row_orders(results_df: pl.DataFrame, stage: np.ndarray) -> np.ndarray:
    """Per-row stage order, deriving it from appearance when absent."""
    if "stage_order" in results_df.columns:
        numeric = results_df["stage_order"].cast(pl.Float64, strict=False)
        numeric = numeric.fill_null(0.0).fill_nan(0.0)
        return numeric.cast(pl.Int64).to_numpy().astype(np.int64)
    ranking = _stage_ranking(list(stage), None)
    return np.asarray([ranking[name] for name in stage], dtype=np.int64)


def _stage_ranking(
    stages: Sequence[str],
    stage_order: Sequence[str] | Mapping[str, int] | None,
) -> dict[str, int]:
    appearance: dict[str, int] = {}
    for name in stages:
        appearance.setdefault(name, len(appearance) + 1)
    if stage_order is None:
        return appearance
    if isinstance(stage_order, Mapping):
        explicit = {str(name): int(rank) for name, rank in stage_order.items()}
    else:
        explicit = {str(name): index + 1 for index, name in enumerate(stage_order)}
    ranking = dict(appearance)
    for name, rank in explicit.items():
        ranking.setdefault(name, rank)
        ranking[name] = rank
    highest = max(ranking.values(), default=0)
    for name in appearance:
        if name not in explicit:
            highest += 1
            ranking[name] = highest
    return ranking


def _ordered_stages(stage: np.ndarray, order: np.ndarray) -> list[str]:
    """Observed stages in pipeline order, unclaimed last."""
    observed: dict[str, int] = {}
    for name, rank in zip(stage, order, strict=False):
        observed[name] = min(observed.get(name, int(rank)), int(rank))
    return sorted(
        observed,
        key=lambda name: (name == UNCLAIMED_STAGE, observed[name], name),
    )


def _stage_kind_series(
    results_df: pl.DataFrame,
    stage: np.ndarray,
    mapping: Mapping[str, str] | None,
) -> np.ndarray:
    if "stage_kind" in results_df.columns:
        values = results_df["stage_kind"].to_list()
        return np.asarray(
            ["unknown" if _is_missing(value) else str(value) for value in values],
            dtype=object,
        )
    mapping = mapping or {}
    return np.asarray(
        [
            mapping.get(name, "unclaimed" if name == UNCLAIMED_STAGE else "unknown")
            for name in stage
        ],
        dtype=object,
    )


def _first_kind(values: np.ndarray) -> str:
    for value in values:
        if value:
            return str(value)
    return "unknown"


def _within_1(truth: np.ndarray, pred: np.ndarray) -> float | None:
    """Share of numeric predictions within one rank of the truth."""
    pairs = [
        (float(actual), float(guess))
        for actual, guess in zip(truth, pred, strict=False)
        if _is_number(actual) and _is_number(guess)
    ]
    if not pairs:
        return None
    return float(
        np.mean([abs(actual - guess) <= 1.0 + 1e-9 for actual, guess in pairs])
    )


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _error_types(truth: np.ndarray, pred: np.ndarray, abstain_label: str) -> np.ndarray:
    kinds = np.full(truth.size, "wrong_label", dtype=object)
    kinds[(pred == abstain_label) & (truth != abstain_label)] = "false_abstain"
    kinds[(pred != abstain_label) & (truth == abstain_label)] = "missed_abstain"
    return kinds


def _level_order(values: np.ndarray) -> list[str]:
    present = sorted(set(np.asarray(values).tolist()), key=str)
    preferred = ["high", "medium", "low"]
    if set(present) <= set(preferred):
        return [level for level in preferred if level in present]
    return present


def _validated_output(
    output: Any, n_rows: int, stage_name: str
) -> tuple[np.ndarray, np.ndarray, Any, Mapping[str, Any] | None]:
    if not isinstance(output, StageOutput):
        raise TypeError(
            f"stage {stage_name!r} returned {type(output).__name__}, expected StageOutput"
        )
    mask = _as_row_array(output.mask_claimed, n_rows, f"{stage_name}.mask_claimed")
    mask = np.asarray(mask, dtype=bool)
    values = _as_row_array(output.prediction, n_rows, f"{stage_name}.prediction")
    return mask, values, output.proba, output.info


def _as_row_array(values: Any, n_rows: int, name: str) -> np.ndarray:
    """Coerce values to a length-``n_rows`` object array; scalars broadcast."""
    if isinstance(values, pl.Series):
        array = np.asarray(values.to_list(), dtype=object)
    elif isinstance(values, np.ndarray):
        array = values
    elif values is None or isinstance(values, (str, bytes)) or np.isscalar(values):
        return np.full(n_rows, values, dtype=object)
    else:
        array = np.asarray(list(values), dtype=object)
    if array.ndim != 1 or array.size != n_rows:
        raise ValueError(f"{name} must hold {n_rows} values, got shape {array.shape}")
    return array


def _proba_items(
    proba: Any, n_rows: int, stage_name: str
) -> list[tuple[str, np.ndarray]]:
    if proba is None:
        return []
    if isinstance(proba, pl.DataFrame):
        items = [
            (
                str(class_label),
                proba[class_label].cast(pl.Float64).to_numpy().astype(float),
            )
            for class_label in proba.columns
        ]
    elif isinstance(proba, Mapping):
        items = [
            (
                str(class_label),
                np.asarray(
                    _as_row_array(values, n_rows, f"{stage_name}.proba[{class_label}]"),
                    dtype=float,
                ),
            )
            for class_label, values in proba.items()
        ]
    else:
        raise TypeError(
            f"stage {stage_name!r} proba must be a DataFrame or a mapping, "
            f"got {type(proba).__name__}"
        )
    for class_label, values in items:
        if values.size != n_rows:
            raise ValueError(
                f"stage {stage_name!r} proba[{class_label}] holds {values.size} rows, "
                f"expected {n_rows}"
            )
    return items


def _info_items(
    info: Mapping[str, Any] | None, n_rows: int, stage_name: str
) -> list[tuple[str, np.ndarray]]:
    if not info:
        return []
    return [
        (str(key), _as_row_array(value, n_rows, f"{stage_name}.info[{key}]"))
        for key, value in info.items()
    ]


def _info_column_name(key: str, stage_name: str, taken: set[str]) -> str:
    name = key
    if name in taken or name.startswith("p_") or not name:
        name = f"{stage_name}__{key or 'info'}"
    candidate = name
    suffix = 2
    while candidate in taken:
        candidate = f"{name}__{suffix}"
        suffix += 1
    taken.add(candidate)
    return candidate


def _proba_column_map(
    proba_cols: Sequence[str] | Mapping[str, str] | None,
) -> dict[str, str]:
    if proba_cols is None:
        return {}
    if isinstance(proba_cols, Mapping):
        return {
            str(class_label): str(column) for class_label, column in proba_cols.items()
        }
    mapping: dict[str, str] = {}
    for column in proba_cols:
        label = str(column)
        if label.startswith("p_"):
            label = label[2:]
        elif label.startswith("proba_"):
            label = label[6:]
        mapping[label] = str(column)
    return mapping


def _series_from_array(name: str, values: np.ndarray) -> pl.Series:
    """Infer a clean Polars dtype, falling back to Object only for mixed values."""
    items = values.tolist()
    try:
        return pl.Series(name, items)
    except (TypeError, ValueError):
        return pl.Series(name, items, dtype=pl.Object)


def _rows_frame(
    rows: Sequence[Mapping[str, Any]], columns: Sequence[str]
) -> pl.DataFrame:
    """Build a flat frame with a fixed column list, even when it is empty."""
    if not rows:
        return pl.DataFrame(
            {column: pl.Series(column, [], dtype=pl.Null) for column in columns}
        )
    return pl.DataFrame(
        [{column: row.get(column) for column in columns} for row in rows]
    )


def _csv_frame(frame: pl.DataFrame) -> pl.DataFrame:
    """Stringify Object columns so the CSV writer accepts mixed-type cells."""
    object_columns = [
        name for name, dtype in frame.schema.items() if dtype == pl.Object
    ]
    if not object_columns:
        return frame
    return frame.with_columns(
        [
            pl.col(name)
            .map_elements(
                lambda value: None if value is None else str(value),
                return_dtype=pl.String,
            )
            .alias(name)
            for name in object_columns
        ]
    )


def _write_csv(frame: pl.DataFrame, path: Path) -> Path:
    _csv_frame(frame).write_csv(path)
    return path


def _records(frame: pl.DataFrame) -> list[dict[str, Any]]:
    return [] if frame.is_empty() else frame.to_dicts()


def _unique_slug(name: str, used: set[str]) -> str:
    slug = "".join(
        character if character.isalnum() else "_" for character in name
    ).strip("_")
    slug = slug or "stage"
    candidate = slug
    suffix = 2
    while candidate in used:
        candidate = f"{slug}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _plain(value: Any) -> Any:
    """JSON/YAML-safe copy: NaN becomes null, numpy scalars become Python."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value
