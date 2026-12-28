# Kalibrium

> Modular ML toolkit (**41,000+ lines** across 9 domains): data versioning, purged splits, time-series engineering, Numba-accelerated feature selection, NLP & encoder serving, PyTorch losses/optimizers/PEFT LoRA, Numba HEBO HPO, calibration & conformal prediction, GPU probing, and editorial diagnostic charts.

## Quick install

```bash
uv add "kalibrium @ git+https://github.com/aiandcivilization/kalibrium.git"
```

## Explore by domain

| Domain | Namespace | What's inside |
|---|---|---|
| **[Data & Splits](domains/data.md)** | `kalibrium.data` | Dataset/config versioning, purged temporal splits, SHA-256 hashing, SQLite store, ontology |
| **[Features & Time Series](domains/features.md)** | `kalibrium.features` | Chatterjee's ξ (Numba), mRMR, grouped permutation, SAGE, PCMCI, `TimeSeriesFeatureSpec`, regularization, imbalance |
| **[NLP & Serving](domains/nlp.md)** | `kalibrium.nlp` | Text / multi-label primitives, label hierarchies, trained encoder inference |
| **[Training, Losses & HPO](domains/training.md)** | `kalibrium.training` | Multi-label PyTorch losses, SOTA optimizers, heads/PEFT LoRA, HF Trainer helpers, Numba HEBO HPO, GPU auto-detection |
| **[Calibration & Conformal](domains/uncertainty.md)** | `kalibrium.uncertainty` | Temperature/Platt/isotonic calibration, split & CQR conformal intervals, QRA, thresholds, post-processing |
| **[Evaluation & Metrics](domains/eval.md)** | `kalibrium.eval` | Classification/ordinal/regression/probabilistic metrics, paired bootstrap SE, cascade benchmarks |
| **[Visualization](domains/viz.md)** | `kalibrium.viz` | Editorial matplotlib style engine, diagnostic plots & galleries |
| **[Tracking, Hub & Remote](domains/ops.md)** | `kalibrium.ops` | Run tracking, Hugging Face Hub publishing policy, Colab runner, scaffolding |
| **[CLI (`kalibrium` / `kalibrium`)](domains/cli.md)** | `kalibrium` / `kalibrium` | Typer CLI slices (TOON output) |

## Key guides

- **[Feature Selection & Causal Audit](feature-selection.md)**: replacing `O(d²)` PPS matrices with Spearman + Numba Chatterjee's ξ, mRMR, grouped block permutation importance, SAGE, and PCMCI.
- **[References & arXiv Papers](references.md)**: all 36 verified arXiv preprints and classic peer-reviewed foundations implemented across Kalibrium.
- **[Critical Architecture Audit](architecture-audit.md)**: honest review of oversized modules and the refactoring roadmap to `0.5.0`.
- **Agent index**: [`llms.txt`](https://github.com/aiandcivilization/kalibrium/blob/main/llms.txt) and [`AGENTS.md`](https://github.com/aiandcivilization/kalibrium/blob/main/AGENTS.md).
