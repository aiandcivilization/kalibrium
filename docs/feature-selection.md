# Feature Selection & Causal Audit (`kalibrium.feature_selection`)

Modular, class-based replacement for slow `O(d^2)` Predictive Power Score (PPS) matrices.

## Why not a PPS matrix?

1. **Speed**: full PPS fits `d * (d - 1)` decision trees (36,290 trees for 191 features).
2. **Interactions**: univariate scores miss synergistic pairs (e.g. XOR, `clear_sky_index * is_day`).
3. **Causality**: PPS measures association, not causal direction or confounders.
4. **Autocorrelation**: naive splits leak temporal persistence on time series.

## Three-stage pluggable pipeline

| Stage | Class | Purpose | Blind-spot fix |
|---|---|---|---|
| 1. Redundancy | `RedundancyPruner` | Clusters linear and non-monotonic duplicates | Uses `max(\|Spearman\|, xi(x,y), xi(y,x))` (Chatterjee 2021) accelerated with parallel Numba `@njit` (pure-NumPy fallback) |
| 2. Relevance / Redundancy | `MRMRSelector` | GPL-free MID/MIQ selection over `sklearn` MI | Chronological subsampling + `protected` features |
| 3. Model Importance | `GroupedPermutationImportance` / `SageImportanceAdapter` | Measures downstream loss delta (`Winkler`, `MAE`, `R²`) | Permutes correlated clusters together + temporal `block_size` + `mean ± SE` |
| 4. Causality *(optional)* | `TigramiteCausalSelector` | Lagged causal parents (PCMCI / PCMCI+) | Guards `max_vars` and forecast cutoff `min_lag` |

## Frame loading (Polars 2.x & DuckDB)

`load_sample_matrix(source, feature_cols, target_col, max_samples=5000, where=...)` pushes filtering and null removal down into `polars.LazyFrame` or `duckdb.DuckDBPyRelation` (zero-copy Arrow) before materializing a bounded matrix.

## Minimal example

```python
import polars as pl
from kalibrium.feature_selection import (
    FeatureAuditPipeline,
    GroupedPermutationImportance,
    MRMRSelector,
    RedundancyPruner,
    load_sample_matrix,
)

lf = pl.scan_parquet("features.parquet")
X, y, names = load_sample_matrix(
    lf, feature_cols=["x1", "x2", "x3"], target_col="y", max_samples=3000
)

report = FeatureAuditPipeline(
    pruner=RedundancyPruner(method="hybrid", threshold=0.85),
    selector=MRMRSelector(k=10, method="mid", task="regression"),
    importance=GroupedPermutationImportance(
        model.predict, loss_fn, greater_is_better=False, block_size=96, n_repeats=8
    ),
).run(X, y, feature_names=names, X_eval=X_val, y_eval=y_val)

print(report.kept_features, report.warnings)
```

## Optional extras

```bash
uv add "kalibrium[plots]"              # Numba parallel acceleration for Chatterjee's xi
uv add "kalibrium[feature-selection]"  # sage-importance (MIT)
uv add "kalibrium[causal]"             # tigramite PCMCI / PCMCI+ (GPL-3)
```

## References

- Chatterjee, S. (2021). *A New Coefficient of Correlation*, JASA.
- Peng, H. et al. (2005). *Feature Selection Based on Mutual Information (mRMR)*, IEEE TPAMI.
- Covert, I. et al. (2020). *Understanding Global Feature Contributions With Additive Importance Measures (SAGE)*, NeurIPS (`arXiv:2004.00668`).
- Runge, J. et al. (2019). *Detecting and quantifying causal associations in large nonlinear time series datasets (PCMCI)*, Science Advances.
- Zhang, E. et al. (2025). *Causal Feature Selection for Weather-Driven Residential Load Forecasting* (`arXiv:2511.20508`).
