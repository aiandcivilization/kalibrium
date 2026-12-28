# 🚀 ml-tool

> Lean, scikit-learn-style ML toolkit and study CLI: leakage-safe splits, dataset/config versioning, calibration, conformal prediction, time-series features, Numba-accelerated feature selection, and automatic GPU probing.

---

## 🧭 Table of Contents
- [🏗️ Architecture](#-architecture)
- [📁 Project Layout](#-project-layout)
- [⚡ Quickstart](#-quickstart)
- [🧩 Core Capabilities](#-core-capabilities)
- [🧪 Tests & Docs Generation](#-tests--docs-generation)
- [📚 Documentation (`docs/` & Agents)](#-documentation-docs--agents)

---

## 🏗️ Architecture

```mermaid
flowchart LR
    Data[(Polars / Arrow / DuckDB)] --> FS[feature_selection<br/>Redundancy · mRMR · Grouped Perm]
    Data --> TS[timeseries<br/>Leakage-safe lags & rolling]
    Data --> SP[splits<br/>Purged chronological CV]
    FS --> TR[Model / Trainer]
    TS --> TR
    SP --> TR
    HW[acceleration<br/>Auto GPU / MPS / Numba probe] --> TR
    TR --> CAL[calibration & conformal<br/>CQR · Temperature · Isotonic]
    CAL --> EV[evaluation & plots<br/>Winkler · Pinball · Bootstrap SE]
```

---

## 📁 Project Layout

| Path | Responsibility |
|---|---|
| `src/ml_tool/feature_selection/` | Modular 3-stage pipeline: `RedundancyPruner` (Spearman + Numba Chatterjee's ξ), `MRMRSelector`, `GroupedPermutationImportance`, lazy `SageImportanceAdapter` & `TigramiteCausalSelector`, Polars/DuckDB loader |
| `src/ml_tool/timeseries.py` | Leakage-aware `TimeSeriesFeatureSpec` (lags, rolling, expanding, EWMA, calendar, Fourier) + leakage audit |
| `src/ml_tool/acceleration.py` | Zero-crash `hardware_capabilities()` (`cuda` / `mps` / `cpu`, VRAM, BF16/FP8, `numba`/`polars`/`duckdb`), attention & kernel helpers |
| `src/ml_tool/calibration.py` · `conformal.py` · `probabilistic.py` | Probability calibration, split/CQR conformal intervals, quantile crossing repair, QRA |
| `src/ml_tool/splits.py` · `evaluation.py` · `bootstrap_stats.py` | Purged temporal splits, metric bundles, paired bootstrap SE |
| `src/ml_tool/commands/` · `cli.py` | Optional `ml-cli` Typer interface (TOON output) |
| `scripts/generate_docs.py` | AST generator for `docs/api-reference.md` and `llms.txt` |
| `docs/` | Detailed module guides and auto-generated API reference |

---

## ⚡ Quickstart

Core install stays lightweight (`numpy`, `polars`, `pyarrow`, `pydantic`, `pyyaml`, `scikit-learn`, `scipy` — no PyTorch required):

```bash
# Core library
uv add "ml-tool @ git+https://github.com/aiandcivilization/ml-tool.git"

# Optional extras (pick only what you need)
uv add "ml-tool[cli]"                # ml-cli (Typer + TOON)
uv add "ml-tool[plots]"              # Matplotlib + Numba parallel acceleration
uv add "ml-tool[feature-selection]"  # sage-importance (MIT)
uv add "ml-tool[causal]"             # tigramite PCMCI / PCMCI+ (GPL-3)
uv add "ml-tool[train]"              # PyTorch, Transformers, PEFT, Accelerate
uv add "ml-tool[hub]"                # Hugging Face Hub publishing
```

### 1. Auto-detect GPU / accelerators (CPU-safe)

```python
from ml_tool.acceleration import hardware_capabilities

print(hardware_capabilities())
# {'device': 'cpu', 'cuda_available': False, 'mps_available': False,
#  'backends': {'torch': False, 'numba': True, 'polars': True, ...}}
```

### 2. Feature redundancy, mRMR & grouped importance

```python
import polars as pl
from ml_tool.feature_selection import (
    FeatureAuditPipeline,
    MRMRSelector,
    RedundancyPruner,
    load_sample_matrix,
)

lf = pl.scan_parquet("features.parquet")
X, y, cols = load_sample_matrix(lf, ["ghi", "gti", "cloud_cover", "hour"], "target", max_samples=3000)

report = FeatureAuditPipeline(
    pruner=RedundancyPruner(method="hybrid", threshold=0.85),  # Spearman + Numba Chatterjee's xi
    selector=MRMRSelector(k=3, method="mid", task="regression"),
).run(X, y, feature_names=cols)

print(report.kept_features)
```

---

## 🧩 Core Capabilities

- **Feature Selection & Causality**: Numba-parallel Chatterjee's ξ (`O(n log n)` non-monotonic redundancy), GPL-free mRMR, cluster-grouped block permutation importance for any loss (Winkler, pinball, MAE), optional SAGE & PCMCI adapters.
- **Time-Series Engineering**: Strict `t - horizon` feature specs with leakage auditing.
- **Uncertainty & Evaluation**: Calibration, CQR conformal intervals, quantile averaging, purged splits, paired bootstrap standard errors.
- **Hardware Probing**: Automatic `cuda` / `mps` / `cpu` detection and VRAM-based batch-size estimation.
- **Study Tracking (`ml-cli`)**: SQLite-backed dataset/config versioning, runs, checkpoints, and reproducible comparisons.

---

## 🧪 Tests & Docs Generation

```bash
uv run pytest
uv run ruff check src tests
uv run scripts/generate_docs.py   # regenerates docs/api-reference.md and llms.txt
```

---

## 📚 Documentation (`docs/` & Agents)

| Document | Description |
|---|---|
| [`docs/feature-selection.md`](docs/feature-selection.md) | 3-stage feature selection pipeline, blind-spot fixes, Polars/DuckDB loading, references |
| [`docs/api-reference.md`](docs/api-reference.md) | Auto-generated API reference for every module, class, and function |
| [`llms.txt`](llms.txt) | Compact machine-readable index for AI agents |
| [`AGENTS.md`](AGENTS.md) | Repository conventions for coding agents |
| [`LICENSE`](LICENSE) | MIT License |
