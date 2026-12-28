"""Text and multi-label primitives shared by NLP studies.

The module is deliberately free of model runtimes: it imports polars, numpy and
scikit-learn only. Tokenizers, torch and SentenceTransformers stay in the
project's training script, so an NLP study can reuse the same label contract,
text cleaning rules and metrics as any other study.

Terms used below:

- **label schema**: the ordered label universe of one task. The order is the
  model's output order; every multi-hot vector follows it.
- **multi-label row**: a comma-separated string (``"A, B"``) or a sequence of
  labels (``["A", "B"]``).

Example:
    >>> schema = LabelSchema.from_mapping({"b": 1, "a": 0})
    >>> schema.labels
    ('a', 'b')
    >>> schema.encode("b, a").tolist()
    [1, 1]
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
from kalibrium.datasets import read_table
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

UNKNOWN_POLICIES = ("drop", "keep", "error")
STRATIFY_MODES = ("primary", "combo", "none")

_DEFAULT_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("_x000D_\n_x000D_\n", " "),
    ("\n", " "),
    ("\r", " "),
    ("\t", " "),
)

_WHITESPACE = re.compile(r"\s+")


def _is_missing_scalar(value: Any) -> bool:
    """Return True for None or a NaN scalar."""
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    return False


# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LabelSchema:
    """An ordered, validated universe of labels and its encoders.

    Args:
        labels: Ordered label names. The order defines multi-hot positions.

    Raises:
        ValueError: When the schema is empty, holds a blank name or a duplicate.
    """

    labels: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.labels:
            raise ValueError("a LabelSchema needs at least one label")
        if any(not str(label).strip() for label in self.labels):
            raise ValueError("label names cannot be blank")
        if len(set(self.labels)) != len(self.labels):
            duplicates = sorted(
                label for label, count in Counter(self.labels).items() if count > 1
            )
            raise ValueError(f"duplicate labels in schema: {duplicates}")

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, Any] | Sequence[str],
        order: Literal["sorted", "declared"] = "sorted",
    ) -> LabelSchema:
        """Build a schema from a config mapping or a sequence.

        A mapping (``{label: id}``) is the shape used by the training configs;
        its numeric values are ignored because the code always derives ids from
        the order. A sequence keeps its declaration order.
        """
        if isinstance(mapping, Mapping):
            declared = [str(label) for label in mapping]
        elif isinstance(mapping, Sequence) and not isinstance(mapping, (str, bytes)):
            declared = [str(label) for label in mapping]
        else:
            raise TypeError(
                "mapping must be a mapping or a sequence of labels, "
                f"got {type(mapping).__name__}"
            )
        if order == "sorted":
            declared = sorted(declared)
        elif order != "declared":
            raise ValueError(f"order must be 'sorted' or 'declared', got {order!r}")
        return cls(tuple(declared))

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        key: str = "labels",
        order: Literal["sorted", "declared"] = "sorted",
    ) -> LabelSchema:
        """Read a schema from a YAML file under ``key`` (``labels`` by default)."""
        import yaml

        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping) or key not in payload:
            raise KeyError(f"{path}: no {key!r} block")
        return cls.from_mapping(payload[key], order=order)

    @property
    def size(self) -> int:
        """Number of labels in the schema."""
        return len(self.labels)

    @property
    def label_to_id(self) -> dict[str, int]:
        """Mapping from label name to its multi-hot position."""
        return {label: index for index, label in enumerate(self.labels)}

    @property
    def id_to_label(self) -> dict[int, str]:
        """Mapping from multi-hot position to label name."""
        return {index: label for index, label in enumerate(self.labels)}

    def parse(
        self,
        value: Any,
        unknown: Literal["drop", "keep", "error"] = "drop",
    ) -> tuple[str, ...]:
        """Normalize one row into a tuple of label names.

        Args:
            value: ``None``/``NaN``, a comma-separated string, or a sequence.
            unknown: ``drop`` ignores labels outside the schema, ``keep`` keeps
                them, ``error`` raises.

        Returns:
            Labels in declaration order, without duplicates.
        """
        if unknown not in UNKNOWN_POLICIES:
            raise ValueError(
                f"unknown must be one of {UNKNOWN_POLICIES}, got {unknown!r}"
            )
        raw = _as_label_sequence(value)
        seen: set[str] = set()
        kept: list[str] = []
        known = self.label_to_id
        for label in raw:
            label = str(label).strip()
            if not label or label in seen:
                continue
            if label not in known:
                if unknown == "drop":
                    continue
                if unknown == "error":
                    raise ValueError(f"label {label!r} is not in the schema")
            seen.add(label)
            kept.append(label)
        position = {label: index for index, label in enumerate(self.labels)}
        return tuple(sorted(kept, key=lambda label: position.get(label, self.size)))

    def encode(
        self,
        value: Any,
        unknown: Literal["drop", "keep", "error"] = "drop",
    ) -> np.ndarray:
        """Encode one row as a multi-hot ``int8`` vector of length ``size``."""
        vector = np.zeros(self.size, dtype=np.int8)
        for label in self.parse(value, unknown=unknown):
            index = self.label_to_id.get(label)
            if index is not None:
                vector[index] = 1
        return vector

    def encode_many(
        self,
        values: Iterable[Any],
        unknown: Literal["drop", "keep", "error"] = "drop",
    ) -> np.ndarray:
        """Encode many rows as a ``(n, size)`` multi-hot matrix."""
        rows = list(values)
        matrix = np.zeros((len(rows), self.size), dtype=np.int8)
        for row_index, value in enumerate(rows):
            for label in self.parse(value, unknown=unknown):
                index = self.label_to_id.get(label)
                if index is not None:
                    matrix[row_index, index] = 1
        return matrix

    def decode(self, vector: Sequence[float], threshold: float = 0.5) -> list[str]:
        """Decode one score vector into the labels above ``threshold``."""
        scores = np.asarray(vector, dtype=float).reshape(-1)
        if scores.size != self.size:
            raise ValueError(f"expected {self.size} scores, got {scores.size}")
        return [
            label
            for label, score in zip(self.labels, scores, strict=True)
            if score >= threshold
        ]

    def validate(
        self,
        values: Iterable[Any],
        unknown: Literal["drop", "keep", "error"] = "keep",
    ) -> dict[str, Any]:
        """Profile a column of multi-label rows against the schema.

        Returns counts, unknown labels, empty rows and multi-label rows. Use it
        before training: an unknown label silently dropped by the encoder is a
        data bug, not a modelling choice.
        """
        rows = list(values)
        counts: Counter[str] = Counter()
        unknown_counts: Counter[str] = Counter()
        empty = 0
        multi = 0
        known = self.label_to_id
        for value in rows:
            parsed = self.parse(value, unknown=unknown)
            if not parsed:
                empty += 1
            if len(parsed) > 1:
                multi += 1
            for label in parsed:
                counts[label] += 1
                if label not in known:
                    unknown_counts[label] += 1
        return {
            "n_rows": len(rows),
            "n_empty": empty,
            "n_multi_label": multi,
            "n_unknown": sum(unknown_counts.values()),
            "unknown_labels": dict(sorted(unknown_counts.items())),
            "label_counts": {label: counts[label] for label in self.labels},
        }


def _as_label_sequence(value: Any) -> list[Any]:
    """Normalize a scalar, a string or a sequence into a list of raw labels."""
    if value is None:
        return []
    if isinstance(value, str):
        return value.split(",")
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return list(value)
    if _is_missing_scalar(value):
        return []
    return [value]


# ---------------------------------------------------------------------------
# text
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TextCleaner:
    """Deterministic text normalization and length filtering.

    The defaults mirror the ARC training data contract: 20 to 512 characters
    after whitespace collapse. ``clean_frame`` applies the cleaner to a whole
    CSV-shaped frame and removes duplicate verbatims so the same text can never
    land on both sides of a split.

    Args:
        min_length: Minimum length kept by :meth:`keep`.
        max_length: Maximum length kept by :meth:`keep`.
        lowercase: Lowercase the cleaned text (off by default: keep the original
            casing for the model).
        replacements: Literal ``(old, new)`` pairs applied before whitespace
            collapse.
    """

    min_length: int = 20
    max_length: int = 512
    lowercase: bool = False
    replacements: tuple[tuple[str, str], ...] = _DEFAULT_REPLACEMENTS

    def __post_init__(self) -> None:
        if self.min_length < 0 or self.max_length < self.min_length:
            raise ValueError("expected 0 <= min_length <= max_length")

    def clean(self, text: Any) -> str:
        """Return the normalized text of one row (empty string for nulls)."""
        if _is_missing_scalar(text):
            return ""
        cleaned = str(text)
        for old, new in self.replacements:
            cleaned = cleaned.replace(old, new)
        cleaned = _WHITESPACE.sub(" ", cleaned).strip()
        return cleaned.lower() if self.lowercase else cleaned

    def keep(self, text: Any) -> bool:
        """Whether a row passes the length bounds after cleaning."""
        cleaned = self.clean(text)
        return self.min_length <= len(cleaned) <= self.max_length

    def transform(self, series: pl.Series) -> pl.Series:
        """Apply :meth:`clean` to a Series, preserving its name and length."""
        return series.map_elements(self.clean, return_dtype=pl.String, skip_nulls=False)

    def clean_frame(
        self,
        frame: pl.DataFrame,
        text_column: str = "text",
        label_column: str | None = "label",
        schema: LabelSchema | None = None,
        drop_duplicates: bool = True,
        unknown: Literal["drop", "keep", "error"] = "drop",
    ) -> pl.DataFrame:
        """Clean a text frame, filter by length and optionally deduplicate.

        Args:
            frame: Source frame.
            text_column: Column holding the verbatim.
            label_column: Column holding the label string. ``None`` keeps a
                text-only frame.
            schema: When given, labels outside the schema are reported through a
                ``ValueError`` if ``unknown="error"``, or ignored after encoding.
            drop_duplicates: Drop rows whose lowercased text was already seen.
            unknown: Policy passed to the schema encoder when both are given.

        Returns:
            A new frame with the cleaned text, filtered rows and, when a schema
            is given, an added ``__encoded__`` multi-hot column.
        """
        if text_column not in frame.columns:
            raise KeyError(f"text column {text_column!r} is absent")
        if label_column is not None and label_column not in frame.columns:
            raise KeyError(f"label column {label_column!r} is absent")

        cleaned = frame.clone()
        cleaned = cleaned.with_columns(
            self.transform(cleaned[text_column]).alias(text_column)
        )
        cleaned = cleaned.filter(
            pl.col(text_column)
            .str.len_chars()
            .is_between(self.min_length, self.max_length)
        )
        if label_column is not None:
            present = pl.col(label_column).is_not_null()
            if cleaned.schema[label_column].is_float():
                present = present & ~pl.col(label_column).is_nan()
            cleaned = cleaned.filter(present)
        if schema is not None and label_column is not None:
            encoded = [
                schema.encode(value, unknown=unknown).tolist()
                for value in cleaned[label_column].to_list()
            ]
            encoded_series = (
                pl.Series("__encoded__", encoded)
                if encoded
                else pl.Series("__encoded__", [], dtype=pl.List(pl.Int64))
            )
            cleaned = cleaned.with_columns(encoded_series)
        if drop_duplicates:
            cleaned = cleaned.filter(
                pl.col(text_column).str.to_lowercase().is_first_distinct()
            )
        return cleaned


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TextDataset:
    """A text frame bound to a label schema, with a ready-made split helper.

    Args:
        frame: Cleaned frame with one text column and one label column.
        schema: Ordered label universe.
        text_column: Name of the text column.
        label_column: Name of the label column (comma-separated multi-label).
    """

    frame: pl.DataFrame
    schema: LabelSchema
    text_column: str = "text"
    label_column: str = "label"
    cleaner: TextCleaner = field(default_factory=TextCleaner)

    def __post_init__(self) -> None:
        for column in (self.text_column, self.label_column):
            if column not in self.frame.columns:
                raise KeyError(f"column {column!r} is absent from the frame")

    @classmethod
    def from_frame(
        cls,
        frame: pl.DataFrame,
        schema: LabelSchema,
        text_column: str = "text",
        label_column: str = "label",
        cleaner: TextCleaner | None = None,
        drop_duplicates: bool = True,
    ) -> TextDataset:
        """Build a dataset from an already loaded frame."""
        effective = cleaner or TextCleaner()
        cleaned = effective.clean_frame(
            frame,
            text_column=text_column,
            label_column=label_column,
            schema=schema,
            drop_duplicates=drop_duplicates,
        )
        return cls(
            frame=cleaned,
            schema=schema,
            text_column=text_column,
            label_column=label_column,
            cleaner=effective,
        )

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        schema: LabelSchema,
        text_column: str = "text",
        label_column: str = "label",
        cleaner: TextCleaner | None = None,
        drop_duplicates: bool = True,
    ) -> TextDataset:
        """Read a CSV (or parquet) and build a cleaned dataset."""
        frame = read_table(path)
        return cls.from_frame(
            frame,
            schema,
            text_column=text_column,
            label_column=label_column,
            cleaner=cleaner,
            drop_duplicates=drop_duplicates,
        )

    @property
    def texts(self) -> list[str]:
        """Texts as a Python list, ready for a tokenizer or encoder."""
        return self.frame[self.text_column].cast(pl.String).to_list()

    @property
    def labels(self) -> list[tuple[str, ...]]:
        """Parsed label tuples, one per row."""
        return [
            self.schema.parse(value)
            for value in self.frame[self.label_column].to_list()
        ]

    @property
    def matrix(self) -> np.ndarray:
        """``(n, size)`` multi-hot int8 matrix in schema order."""
        return self.schema.encode_many(self.frame[self.label_column].to_list())

    @property
    def size(self) -> int:
        """Number of rows."""
        return self.frame.height

    def summary(self) -> dict[str, Any]:
        """Profile the dataset: rows, texts, label validation and duplicates."""
        profile = self.schema.validate(self.frame[self.label_column].to_list())
        profile["n_rows"] = self.size
        profile["n_labels"] = self.schema.size
        profile["n_duplicate_texts"] = int(
            (~self.frame[self.text_column].str.to_lowercase().is_first_distinct()).sum()
        )
        return profile

    def split(
        self,
        test_size: float = 0.1,
        valid_size: float = 0.0,
        seed: int = 42,
        stratify: Literal["primary", "combo", "none"] = "combo",
        min_combo_support: int = 10,
    ) -> dict[str, TextDataset]:
        """Split into ``train``/``valid``/``test`` without sharing a row.

        Stratification uses the full label combination when that combination has
        at least ``min_combo_support`` rows, and the primary (first) label
        otherwise. Singleton strata are folded into the largest stratum because
        scikit-learn needs at least two rows per class.

        Returns:
            Mapping with ``train``, ``valid`` (when ``valid_size > 0``) and
            ``test`` datasets.
        """
        if stratify not in STRATIFY_MODES:
            raise ValueError(f"stratify must be one of {STRATIFY_MODES}")
        if not 0 < test_size < 1 or not 0 <= valid_size < 1:
            raise ValueError("expected 0 < test_size < 1 and 0 <= valid_size < 1")
        if test_size + valid_size >= 1:
            raise ValueError("test_size + valid_size must stay below 1")

        frame = self.frame
        labels = frame[self.label_column]
        combo_counts = _combo_counts(labels, self.schema)
        if stratify == "none":
            keys: pl.Series | None = None
        else:
            keys = pl.Series(
                "keys",
                [
                    _stratify_key(value, self.schema, combo_counts, min_combo_support)
                    if stratify == "combo"
                    else (_primary_label(value, self.schema) or "unknown")
                    for value in labels.to_list()
                ],
            )
            keys = _fold_singletons(keys)

        train_valid_index, test_index = train_test_split(
            np.arange(frame.height),
            test_size=test_size,
            random_state=seed,
            stratify=None if keys is None else keys.to_numpy(),
        )
        train_valid = frame[train_valid_index]
        test = frame[test_index]
        parts: dict[str, TextDataset] = {
            "train": self._replace_frame(train_valid),
            "test": self._replace_frame(test),
        }
        if valid_size > 0:
            ratio = valid_size / (1.0 - test_size)
            if keys is None:
                keys_train_valid: pl.Series | None = None
            else:
                keys_train_valid = _fold_singletons(
                    pl.Series(
                        "keys",
                        [
                            _stratify_key(
                                value,
                                self.schema,
                                combo_counts,
                                min_combo_support,
                            )
                            for value in train_valid[self.label_column].to_list()
                        ],
                    )
                )
            train_index, valid_index = train_test_split(
                np.arange(train_valid.height),
                test_size=ratio,
                random_state=seed,
                stratify=None
                if keys_train_valid is None
                else keys_train_valid.to_numpy(),
            )
            train = train_valid[train_index]
            valid = train_valid[valid_index]
            parts["train"] = self._replace_frame(train)
            parts["valid"] = self._replace_frame(valid)
        return parts

    def _replace_frame(self, frame: pl.DataFrame) -> TextDataset:
        """Return a sibling dataset around another frame, keeping the settings."""
        return TextDataset(
            frame=frame,
            schema=self.schema,
            text_column=self.text_column,
            label_column=self.label_column,
            cleaner=self.cleaner,
        )


def _primary_label(value: Any, schema: LabelSchema) -> str | None:
    """Return the first label of a row after schema parsing."""
    parsed = schema.parse(value)
    return parsed[0] if parsed else None


def _combo_counts(labels: pl.Series, schema: LabelSchema) -> Counter[str]:
    """Count every full label combination once, for stratum support."""
    return Counter(
        " + ".join(sorted(schema.parse(value))) for value in labels.to_list()
    )


def _stratify_key(
    value: Any,
    schema: LabelSchema,
    combo_counts: Counter[str],
    min_combo_support: int,
) -> str:
    """Stratum key for one row: full combo when frequent, else primary label."""
    parsed = schema.parse(value)
    combo = " + ".join(sorted(parsed))
    if combo_counts[combo] >= min_combo_support:
        return combo
    return f"primary: {parsed[0]}" if parsed else "unknown"


def _fold_singletons(keys: pl.Series) -> pl.Series:
    """Fold every singleton stratum into the largest one, deterministically."""
    folded = keys.clone()
    while True:
        counts = Counter(folded.to_list())
        singleton = {key for key, count in counts.items() if count < 2}
        if not singleton:
            return folded
        largest = counts.most_common(1)[0][0]
        folded = pl.Series(
            "keys",
            [largest if key in singleton else key for key in folded.to_list()],
            dtype=pl.String,
        )


# ---------------------------------------------------------------------------
# embedding configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EmbeddingSpec:
    """Configuration of a sentence-embedding backbone, without loading it.

    The prompt defaults follow the official EmbeddingGemma syntax
    (``task: classification | query: ...``). Another model can override them or
    pass empty strings.

    Args:
        model_name: Hugging Face id or local path.
        max_seq_length: Tokenizer/backbone maximum length.
        task_prefix: Prefix shared by queries and categories.
        query_prefix: Prefix of a verbatim.
        category_prefix: Prefix of a label definition.
        trust_remote_code: Forwarded to the model loader.
    """

    model_name: str
    max_seq_length: int = 512
    task_prefix: str = "task: classification | "
    query_prefix: str = "query: "
    category_prefix: str = "category: "
    trust_remote_code: bool = True

    def query(self, text: str) -> str:
        """Prompt one verbatim for encoding."""
        return f"{self.task_prefix}{self.query_prefix}{text}"

    def category(self, label: str, definition: str | None = None) -> str:
        """Prompt one label (and its definition) for encoding."""
        body = f"{label}: {definition}" if definition else label
        return f"{self.task_prefix}{self.category_prefix}{body}"

    def to_dict(self) -> dict[str, Any]:
        """Plain mapping for a config or a run parameter log."""
        return {
            "model_name": self.model_name,
            "max_seq_length": self.max_seq_length,
            "task_prefix": self.task_prefix,
            "query_prefix": self.query_prefix,
            "category_prefix": self.category_prefix,
            "trust_remote_code": self.trust_remote_code,
        }


# ---------------------------------------------------------------------------
# multi-label metrics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MultiLabelReport:
    """Scores of one multi-label evaluation.

    Attributes:
        n: Number of evaluated rows.
        f1_micro: Micro-averaged F1.
        f1_macro: Macro-averaged F1.
        f1_weighted: Support-weighted F1.
        f1_samples: Per-row averaged F1.
        precision_micro: Micro-averaged precision.
        recall_micro: Micro-averaged recall.
        subset_accuracy: Share of rows whose full label set is exact.
        hamming_loss: Fraction of wrong label positions.
        per_class: One row per label with precision, recall, f1 and support.
    """

    n: int
    f1_micro: float
    f1_macro: float
    f1_weighted: float
    f1_samples: float
    precision_micro: float
    recall_micro: float
    subset_accuracy: float
    hamming_loss: float
    per_class: pl.DataFrame

    def to_dict(self) -> dict[str, float]:
        """Flatten the scalar scores into ``eval_*`` keys for a run log."""
        return {
            "eval_n": float(self.n),
            "eval_f1_micro": self.f1_micro,
            "eval_f1_macro": self.f1_macro,
            "eval_f1_weighted": self.f1_weighted,
            "eval_f1_samples": self.f1_samples,
            "eval_precision_micro": self.precision_micro,
            "eval_recall_micro": self.recall_micro,
            "eval_subset_accuracy": self.subset_accuracy,
            "eval_hamming_loss": self.hamming_loss,
        }


def multilabel_metrics(
    y_true: Any,
    y_pred: Any,
    labels: Sequence[str] | LabelSchema | None = None,
    threshold: float = 0.5,
) -> MultiLabelReport:
    """Score a multi-label classifier.

    Args:
        y_true: Label strings/lists, or a binary ``(n, k)`` matrix.
        y_pred: Label strings/lists, a binary matrix, or a score matrix.
        labels: Label names when the inputs are matrices, or the schema to encode
            strings. When ``None``, string inputs are encoded on the fly from the
            union of observed labels.
        threshold: Score above which a position counts as positive.

    Returns:
        A :class:`MultiLabelReport`.
    """
    schema = labels if isinstance(labels, LabelSchema) else None
    truth_matrix = _as_matrix_input(y_true)
    pred_matrix = _as_matrix_input(y_pred)
    if schema is not None:
        truth = truth_matrix if truth_matrix is not None else schema.encode_many(y_true)
        pred = pred_matrix if pred_matrix is not None else schema.encode_many(y_pred)
    elif truth_matrix is not None and pred_matrix is not None:
        truth, pred = truth_matrix, pred_matrix
    else:
        observed: set[str] = set()
        if truth_matrix is None:
            observed |= {label for row in _iter_rows(y_true) for label in row}
        if pred_matrix is None:
            observed |= {label for row in _iter_rows(y_pred) for label in row}
        schema = LabelSchema(tuple(sorted(observed)))
        truth = truth_matrix if truth_matrix is not None else schema.encode_many(y_true)
        pred = pred_matrix if pred_matrix is not None else schema.encode_many(y_pred)

    truth = np.asarray(truth, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if truth.shape != pred.shape:
        raise ValueError(
            f"truth and prediction shapes differ: {truth.shape} != {pred.shape}"
        )
    truth = (truth >= threshold).astype(np.int8)
    pred = (pred >= threshold).astype(np.int8)

    order = (
        schema.labels
        if schema is not None
        else tuple(str(index) for index in range(truth.shape[1]))
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, pred, average=None, zero_division=0
    )
    micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
        truth, pred, average="micro", zero_division=0
    )
    per_class = pl.DataFrame(
        {
            "label": list(order),
            "precision": precision.astype(float),
            "recall": recall.astype(float),
            "f1": f1.astype(float),
            "support": support.astype(int),
        }
    )
    return MultiLabelReport(
        n=int(truth.shape[0]),
        f1_micro=float(micro_f1),
        f1_macro=float(f1_score(truth, pred, average="macro", zero_division=0)),
        f1_weighted=float(f1_score(truth, pred, average="weighted", zero_division=0)),
        f1_samples=float(f1_score(truth, pred, average="samples", zero_division=0)),
        precision_micro=float(micro_precision),
        recall_micro=float(micro_recall),
        subset_accuracy=float(accuracy_score(truth, pred)),
        hamming_loss=float(hamming_loss(truth, pred)),
        per_class=per_class,
    )


def _iter_rows(values: Any) -> list[list[str]]:
    """Normalize string/label inputs into a list of label lists."""
    rows = []
    for value in values:
        rows.append(
            [
                str(label).strip()
                for label in _as_label_sequence(value)
                if str(label).strip()
            ]
        )
    return rows


def _as_matrix_input(values: Any) -> np.ndarray | None:
    """Return a 2-D numeric array when the input already is a matrix."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError):
        return None
    if array.ndim == 2 and array.dtype.kind in "biuf":
        return array.astype(float)
    return None


__all__ = [
    "EmbeddingSpec",
    "LabelSchema",
    "MultiLabelReport",
    "TextCleaner",
    "TextDataset",
    "multilabel_metrics",
]
