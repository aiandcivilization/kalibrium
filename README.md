# 🚀 Kalibrium

[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-4f46e5?style=flat-square&logo=materialformkdocs&logoColor=white)](https://aiandcivilization.github.io/kalibrium/)
[![License: MIT](https://img.shields.io/badge/license-MIT-10b981?style=flat-square)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab?style=flat-square&logo=python&logoColor=white)](pyproject.toml)

> Lean, scikit-learn-style ML toolkit: leakage-safe splits, calibration, conformal prediction, time-series features, Numba-accelerated feature selection, and automatic GPU probing.

📖 **Live Documentation:** [https://aiandcivilization.github.io/kalibrium/](https://aiandcivilization.github.io/kalibrium/)  
🤖 **Agent Index:** [`llms.txt`](llms.txt) · [`AGENTS.md`](AGENTS.md)

---

## 🧭 Table of Contents
- [🏗️ Architecture](#-architecture)
- [📁 Project Layout](#-project-layout)
- [⚡ Quickstart](#-quickstart)
- [🧩 Core Capabilities](#-core-capabilities)
- [🧪 Tests & Docs Generation](#-tests--docs-generation)
- [📚 Documentation](#-documentation)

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
| `src/kalibrium/` | Public `kalibrium` facade (backward-compatible with `ml_tool`) |
| `src/ml_tool/feature_selection/` | 3-stage pipeline: `RedundancyPruner` (Spearman + Numba Chatterjee's ξ), `MRMRSelector`, `GroupedPermutationImportance`, lazy `SageImportanceAdapter` & `TigramiteCausalSelector`, Polars/DuckDB loader |
| `src/ml_tool/timeseries.py` | Leakage-aware `TimeSeriesFeatureSpec` (lags, rolling, expanding, EWMA, calendar, Fourier) + leakage audit |
| `src/ml_tool/acceleration.py` | Zero-crash `hardware_capabilities()` (`cuda` / `mps` / `cpu`, VRAM, BF16/FP8, `numba`/`polars`/`duckdb`) |
| `src/ml_tool/calibration.py` · `conformal.py` · `probabilistic.py` | Probability calibration, split/CQR conformal intervals, quantile crossing repair, QRA |
| `src/ml_tool/splits.py` · `evaluation.py` · `bootstrap_stats.py` | Purged temporal splits, metric bundles, paired bootstrap SE |
| `src/ml_tool/commands/` · `cli.py` | Optional `kalibrium` / `ml-cli` Typer interface (TOON output) |
| `scripts/generate_docs.py` | AST generator for `docs/api-reference.md` and `llms.txt` |
| `mkdocs.yml` · `.github/workflows/docs.yml` | MkDocs Material site deployed automatically to GitHub Pages |

---

## ⚡ Quickstart

Core install stays lightweight (`numpy`, `polars`, `pyarrow`, `pydantic`, `pyyaml`, `scikit-learn`, `scipy` — no PyTorch required):

```bash
# Core library
uv add "kalibrium @ git+https://github.com/aiandcivilization/kalibrium.git"

# Optional extras (pick only what you need)
uv add "kalibrium[cli]"                # kalibrium / ml-cli (Typer + TOON)
uv add "kalibrium[plots]"              # Matplotlib + Numba parallel acceleration
uv add "kalibrium[feature-selection]"  # sage-importance (MIT)
uv add "kalibrium[causal]"             # tigramite PCMCI / PCMCI+ (GPL-3)
uv add "kalibrium[train]"              # PyTorch, Transformers, PEFT, Accelerate
uv add "kalibrium[hub]"                # Hugging Face Hub publishing
```

### 1. Auto-detect GPU / accelerators (CPU-safe)

```python
from kalibrium.acceleration import hardware_capabilities

print(hardware_capabilities())
# {'device': 'cpu', 'cuda_available': False, 'mps_available': False,
#  'backends': {'torch': False, 'numba': True, 'polars': True, ...}}
```

### 2. Feature redundancy, mRMR & grouped importance

```python
import polars as pl
from kalibrium.feature_selection import (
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

- **Feature Selection & Causality**: Numba-parallel Chatterjee's ξ (`O(n log n)` non-monotonic redundancy, 16.4× faster than pure NumPy), GPL-free mRMR, cluster-grouped block permutation importance for any loss (Winkler, pinball, MAE), optional SAGE & PCMCI adapters.
- **Time-Series Engineering**: Strict `t - horizon` feature specs with leakage auditing.
- **Uncertainty & Evaluation**: Calibration, CQR conformal intervals, quantile averaging, purged splits, paired bootstrap standard errors.
- **Hardware Probing**: Automatic `cuda` / `mps` / `cpu` detection and VRAM-based batch-size estimation.
- **Study Tracking (`kalibrium` / `ml-cli`)**: SQLite-backed dataset/config versioning, runs, checkpoints, and reproducible comparisons.

---

## 🧪 Tests & Docs Generation

```bash
uv run pytest
uv run ruff check src tests
uv run scripts/generate_docs.py   # regenerates docs/api-reference.md and llms.txt
uv run --extra docs mkdocs serve  # preview docs site locally
```

---

## 📚 Documentation

| Document | Description |
|---|---|
| **[Live Docs Site (GitHub Pages)](https://aiandcivilization.github.io/kalibrium/)** | Searchable MkDocs Material site (dark/light mode, Mermaid diagrams) |
| [`docs/feature-selection.md`](docs/feature-selection.md) | 3-stage feature selection pipeline, blind-spot fixes, Polars/DuckDB loading, references |
| [`docs/api-reference.md`](docs/api-reference.md) | Auto-generated API reference for every module, class, and function |
| [`llms.txt`](llms.txt) | Compact machine-readable index for AI agents |
| [`AGENTS.md`](AGENTS.md) | Repository conventions for coding agents |
| [`LICENSE`](LICENSE) | MIT License |
