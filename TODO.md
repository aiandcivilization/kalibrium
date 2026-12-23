# TODO — Standalone `ml-tool` Package

`ml-tool` lives only in this standalone repository
(`https://github.com/aiandcivilization/ml-tool`). The legacy copy under
`~/.god-tier-cli/tools/ml_tool/` was retired on 2026-12-23 and archived at
`~/.god-tier-cli/archive/ml_tool/`; never edit it.

---

## Completed

- [x] **Standalone extraction (v0.2.0–v0.3.1)**: decoupled `cli_common`
  through `src/ml_tool/_toon.py`; slim core dependencies and opt-in extras
  (`cli`, `plots`, `hub`, `train`, `accel`, `all`); lazy PEP 562 top-level
  API, `ThresholdOptimizer`, `MultilabelThresholdOptimizer`,
  `PostProcessingPipeline`, conformal `.fit()/.save()/.load()`,
  `acceleration.py` (attention backends, torchao, `BatchSizeEstimator`).
- [x] **Polars migration (v0.4.0)**: all tables use
  `polars[pyarrow]`; pandas is no longer a dependency.
- [x] **Time-series toolkit (v0.4.0)**:
  - `ml_tool.timeseries`: `TimeSeriesFeatureSpec`, leak-free lags and
    audit_feature_leakage.
  - `ml_tool.splits`: `TemporalSplitter` gap/embargo/calibration role,
    `WalkForwardSplitter`, `PurgedTimeSeriesSplitter`,
    `audit_temporal_split`.
  - `ml_tool.calibration`: `QuantileIsotonicCalibrator`.
  - `ml_tool.conformal`: CQR modes, `ConformalPIDRegressor`,
    `weighted_conformal_quantile`, `WeightedConformalRegressor`,
    `EnsembleConformalQuantileRegressor`.
  - CLI: `ml-cli split make/walk-forward/audit`, `ml-cli calibrate quantile`,
    `ml-cli conformal report --task regression`, `--group-col` metrics.
- [x] **Monorepo cleanup**: `tools/ml_tool/` archived; the standalone package
  is installed as the `ml-cli` uv tool; the `ml-cli` skill documents the
  standalone repository.

---

## Remaining TODO

- [ ] **Naming decision**: Keep `ml-tool` / `ml_tool` or rename before stabilizing `v1.0.0`.
- [ ] **Remote GPU runner cleanup (`src/ml_tool/remote_colab.py`)**: Replace legacy local-tarball `--no-deps` upload steps with direct `uv pip install --system --break-system-packages "ml-tool[plots,hub] @ git+https://github.com/aiandcivilization/ml-tool.git@<tag>"` (and generalize `--provider colab|modal`).
- [ ] **Downstream migration (`notes-catboost`)**: Switch `/home/yanis/autoresearch/notes-catboost/pyproject.toml` from the old local monorepo path to the standalone repository or a pinned tag.
- [ ] **Downstream migration (`flux` prod)**: Pin `ml-tool==0.4.0` (core only) for production calibration / thresholding / conformal / metrics.
- [ ] **Pytest/E2E cleanup**: Decide whether to keep `tests/` (fleet `code-testing` prefers E2E scripts while standalone library repos may use CI tests).
