# Critical Architecture & Modularity Audit

Snapshot of **41,674 lines** across `src/kalibrium/` and the new domain facade `src/kalibrium/`.

## What is already well designed

- **Clean optional-dependency isolation**: core stays slim (`numpy`, `polars`, `pyarrow`, `pydantic`, `pyyaml`, `scikit-learn`, `scipy`); PyTorch, Hugging Face, Numba, Matplotlib, `sage-importance`, and `tigramite` stay opt-in.
- **Modular new sub-package (`feature_selection/`)**: clean separation into `schemas.py`, `redundancy.py`, `mrmr.py`, `importance.py`, `causal.py`, `io.py`, and `pipeline.py` (every file 55–442 lines).
- **Coherent CLI slices** under `src/kalibrium/commands/`.
- **Unified GPU probe** (`acceleration.hardware_capabilities()`) works safely on CPU-only machines.

## Critical issues identified (refactoring roadmap)

### 1. Flat layout in `src/kalibrium/` (50+ modules at one level)
- **Impact**: hard for humans and agents to discover NLP, PyTorch losses, optimizers, HEBO HPO, and uncertainty helpers.
- **Step 1 (done, zero breaking changes)**: introduced 8 coherent domain namespaces under `src/kalibrium/` (`data`, `features`, `nlp`, `training`, `uncertainty`, `eval`, `viz`, `ops`) + complete per-domain documentation under `docs/domains/`.
- **Step 2 (next major version `0.5.0`)**: physically move `src/kalibrium/*.py` into the domain folders and keep `src/kalibrium/*.py` as thin deprecation re-export shims.

### 2. Oversized files (> 1,500 lines) — **resolved**

All four monoliths were split into cohesive sub-packages while keeping thin backward-compatible re-export facades at their original `kalibrium.*` paths:

| Legacy facade | Former lines | New sub-package |
|---|---:|---|
| `src/kalibrium/technique_hpo.py` | 2,899 | `src/kalibrium/hpo/` (`_base`, `kernels_numba`, `space`, `math_utils`, `gp`, `optimizer`) |
| `src/kalibrium/plots.py` | 2,425 | `src/kalibrium/viz_plots/` (`common`, `confusion`, `classification`, `calibration`, `comparison`) |
| `src/kalibrium/remote_colab.py` | 2,026 | `src/kalibrium/remote/` (`errors`, `driver`, `guards`, `bundle`, `transfer`, `runner`) |
| `src/kalibrium/plots_ml.py` | 1,686 | `src/kalibrium/viz_ml/` (`imbalance`, `overfitting`, `probabilistic`) |

### 3. Minor duplication & boundary cleanup candidates

- **`plot_style.py` (1,406 lines)** mixes theme tokens, typography helpers, and figure layout builders — split tokens from drawing helpers.
- **`technique_losses.py` (825 lines)** and **`techniques.py` (1,059 lines)** should register losses/optimizers/heads through one shared registry protocol instead of parallel factory dictionaries.
- **`multilabel_thresholds.py` (312 lines)** and **`thresholds.py` (432 lines)** can share a common `BaseThresholdOptimizer` protocol under `kalibrium.uncertainty`.
- **`_toon.py` (423 lines)** duplicates a small subset of formatting helpers for standalone portability; keep it isolated behind `kalibrium[cli]`.

## Rule going forward

- New features go into a **domain sub-package** (`<= 450 lines` per file) with typed dataclass/Pydantic schemas and lazy imports for heavy/GPL extras.
- Every public addition regenerates `docs/domains/*.md`, `docs/api-reference.md`, and `llms.txt` via `uv run scripts/generate_docs.py`.
