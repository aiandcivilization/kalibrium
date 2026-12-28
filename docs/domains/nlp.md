# NLP & Serving

> Text and multi-label NLP primitives, label hierarchies, and trained encoder inference.

- **Namespace:** `kalibrium.nlp`
- **Modules:** `1` · **Classes:** `1` · **Functions:** `1` · **Lines:** `481`

## Overview

| Module | Lines | Classes | Functions | Summary |
|---|---:|---:|---:|---|
| `kalibrium.serving` | 481 | 1 | 1 | Run inference with a trained sequence-classification encoder. |

## `kalibrium.serving`

Run inference with a trained sequence-classification encoder.

*Source:* `src/kalibrium/serving.py` (481 lines)

### Classes

#### `class EncoderClassifier` — A sequence-classification checkpoint ready for high-speed inference.

- `get_params()`: Return active runtime and optimization parameters (sklearn-style).
- `load(checkpoint, *, device, local_files_only, base_model, num_labels, labels, attn_implement...)`: Load a full or LoRA checkpoint with optional merge, torchao & torch.compile.
- `predict_proba(texts, *, batch_size, max_length, sort_by_length)`: Sigmoid probabilities, one column per label, rows in input order.
- `binarize(proba, thresholds)`: Threshold the probability matrix into a 0/1 multi-label matrix.
- `predict(texts, *, thresholds, batch_size, max_length)`: Probabilities and the binarised matrix in one call.

### Functions

- **`load_thresholds(path)`**: Read a ``{label: threshold}`` JSON written by training, or return 0.5.

