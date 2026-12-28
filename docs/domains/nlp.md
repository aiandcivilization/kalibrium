# NLP & Serving

> Text and multi-label NLP primitives, label hierarchies, and trained encoder inference.

- **Namespace:** `kalibrium.nlp`
- **Modules:** `2` · **Classes:** `6` · **Functions:** `2` · **Lines:** `1,321`

## Overview

| Module | Lines | Classes | Functions | Summary |
|---|---:|---:|---:|---|
| `ml_tool.nlp` | 840 | 5 | 1 | Text and multi-label primitives shared by NLP studies. |
| `ml_tool.serving` | 481 | 1 | 1 | Run inference with a trained sequence-classification encoder. |

## `ml_tool.nlp`

Text and multi-label primitives shared by NLP studies.

*Source:* `src/ml_tool/nlp.py` (840 lines)

### Classes

#### `class LabelSchema` — An ordered, validated universe of labels and its encoders.

- `from_mapping(mapping, order)`: Build a schema from a config mapping or a sequence.
- `from_yaml(path, key, order)`: Read a schema from a YAML file under ``key`` (``labels`` by default).
- `size()`: Number of labels in the schema.
- `label_to_id()`: Mapping from label name to its multi-hot position.
- `id_to_label()`: Mapping from multi-hot position to label name.
- `parse(value, unknown)`: Normalize one row into a tuple of label names.
- `encode(value, unknown)`: Encode one row as a multi-hot ``int8`` vector of length ``size``.
- `encode_many(values, unknown)`: Encode many rows as a ``(n, size)`` multi-hot matrix.
- `decode(vector, threshold)`: Decode one score vector into the labels above ``threshold``.
- `validate(values, unknown)`: Profile a column of multi-label rows against the schema.

#### `class TextCleaner` — Deterministic text normalization and length filtering.

- `clean(text)`: Return the normalized text of one row (empty string for nulls).
- `keep(text)`: Whether a row passes the length bounds after cleaning.
- `transform(series)`: Apply :meth:`clean` to a Series, preserving its name and length.
- `clean_frame(frame, text_column, label_column, schema, drop_duplicates, unknown)`: Clean a text frame, filter by length and optionally deduplicate.

#### `class TextDataset` — A text frame bound to a label schema, with a ready-made split helper.

- `from_frame(frame, schema, text_column, label_column, cleaner, drop_duplicates)`: Build a dataset from an already loaded frame.
- `from_csv(path, schema, text_column, label_column, cleaner, drop_duplicates)`: Read a CSV (or parquet) and build a cleaned dataset.
- `texts()`: Texts as a Python list, ready for a tokenizer or encoder.
- `labels()`: Parsed label tuples, one per row.
- `matrix()`: ``(n, size)`` multi-hot int8 matrix in schema order.
- `size()`: Number of rows.
- `summary()`: Profile the dataset: rows, texts, label validation and duplicates.
- `split(test_size, valid_size, seed, stratify, min_combo_support)`: Split into ``train``/``valid``/``test`` without sharing a row.

#### `class EmbeddingSpec` — Configuration of a sentence-embedding backbone, without loading it.

- `query(text)`: Prompt one verbatim for encoding.
- `category(label, definition)`: Prompt one label (and its definition) for encoding.
- `to_dict()`: Plain mapping for a config or a run parameter log.

#### `class MultiLabelReport` — Scores of one multi-label evaluation.

- `to_dict()`: Flatten the scalar scores into ``eval_*`` keys for a run log.

### Functions

- **`multilabel_metrics(y_true, y_pred, labels, threshold)`**: Score a multi-label classifier.

## `ml_tool.serving`

Run inference with a trained sequence-classification encoder.

*Source:* `src/ml_tool/serving.py` (481 lines)

### Classes

#### `class EncoderClassifier` — A sequence-classification checkpoint ready for high-speed inference.

- `get_params()`: Return active runtime and optimization parameters (sklearn-style).
- `load(checkpoint, *, device, local_files_only, base_model, num_labels, labels, attn_implement...)`: Load a full or LoRA checkpoint with optional merge, torchao & torch.compile.
- `predict_proba(texts, *, batch_size, max_length, sort_by_length)`: Sigmoid probabilities, one column per label, rows in input order.
- `binarize(proba, thresholds)`: Threshold the probability matrix into a 0/1 multi-label matrix.
- `predict(texts, *, thresholds, batch_size, max_length)`: Probabilities and the binarised matrix in one call.

### Functions

- **`load_thresholds(path)`**: Read a ``{label: threshold}`` JSON written by training, or return 0.5.

