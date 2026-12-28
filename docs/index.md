# Kalibrium

> Lean, scikit-learn-style ML toolkit for calibration, conformal prediction, leakage-safe time-series features, Numba-accelerated feature selection, and automatic GPU probing.

## Quick install

```bash
uv add "kalibrium @ git+https://github.com/aiandcivilization/kalibrium.git"
```

## Optional extras

| Extra | Adds |
|---|---|
| `cli` | `kalibrium` / `ml-cli` Typer interface (TOON output) |
| `plots` | Matplotlib + Numba parallel acceleration |
| `feature-selection` | `sage-importance` (MIT global Shapley importance) |
| `causal` | `tigramite` (GPL-3 PCMCI / PCMCI+ causal discovery) |
| `train` | PyTorch, Transformers, PEFT, Accelerate |
| `hub` | Hugging Face Hub dataset & checkpoint publishing |

## Where to go next

- **[Feature Selection & Causal Audit](feature-selection.md)**: replacing `O(d²)` PPS matrices with Spearman + Numba Chatterjee's ξ, mRMR, grouped block permutation importance, SAGE, and PCMCI.
- **[API Reference](api-reference.md)**: auto-generated module, class, and function reference from `src/`.
- **Agent index**: [`llms.txt`](https://github.com/aiandcivilization/kalibrium/blob/main/llms.txt) and [`AGENTS.md`](https://github.com/aiandcivilization/kalibrium/blob/main/AGENTS.md).
