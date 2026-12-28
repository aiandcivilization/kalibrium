# TODO — Standalone `kalibrium` Package

`kalibrium` lives only in this standalone repository
(`https://github.com/aiandcivilization/kalibrium`). The legacy copy under
`~/.god-tier-cli/tools/kalibrium/` was retired on 2026-12-23 and archived at
`~/.god-tier-cli/archive/kalibrium/`; never edit it.

---

## Completed

- [x] **Standalone extraction (v0.2.0–v0.3.1)**: decoupled `cli_common`
  through `src/kalibrium/_toon.py`; slim core dependencies and opt-in extras
  (`cli`, `plots`, `hub`, `train`, `accel`, `all`); lazy PEP 562 top-level
  API, `ThresholdOptimizer`, `MultilabelThresholdOptimizer`,
  `PostProcessingPipeline`, conformal `.fit()/.save()/.load()`,
  `acceleration.py` (attention backends, torchao, `BatchSizeEstimator`).
- [x] **Polars migration (v0.4.0)**: all tables use
  `polars[pyarrow]`; pandas is no longer a dependency.
- [x] **Time-series toolkit (v0.4.0)**:
  - `kalibrium.timeseries`: `TimeSeriesFeatureSpec`, leak-free lags and
    audit_feature_leakage.
  - `kalibrium.splits`: `TemporalSplitter` gap/embargo/calibration role,
    `WalkForwardSplitter`, `PurgedTimeSeriesSplitter`,
    `audit_temporal_split`.
  - `kalibrium.calibration`: `QuantileIsotonicCalibrator`.
  - `kalibrium.conformal`: CQR modes, `ConformalPIDRegressor`,
    `weighted_conformal_quantile`, `WeightedConformalRegressor`,
    `EnsembleConformalQuantileRegressor`.
  - CLI: `kalibrium split make/walk-forward/audit`, `kalibrium calibrate quantile`,
    `kalibrium conformal report --task regression`, `--group-col` metrics.
- [x] **Monorepo cleanup**: `tools/kalibrium/` archived; the standalone package
  is installed as the `kalibrium` uv tool; the `kalibrium` skill documents the
  standalone repository.

---

## Remaining TODO

- [ ] **Naming decision**: Keep `kalibrium` / `kalibrium` or rename before stabilizing `v1.0.0`.
- [ ] **Remote GPU runner cleanup (`src/kalibrium/remote_colab.py`)**: Replace legacy local-tarball `--no-deps` upload steps with direct `uv pip install --system --break-system-packages "kalibrium[plots,hub] @ git+https://github.com/aiandcivilization/kalibrium.git@<tag>"` (and generalize `--provider colab|modal`).
- [ ] **Downstream migration**: Switch downstream projects from the old local monorepo path to this standalone repository or a pinned tag.
- [ ] **Downstream migration (`flux` prod)**: Pin `kalibrium==0.4.0` (core only) for production calibration / thresholding / conformal / metrics.
- [ ] **Pytest/E2E cleanup**: Decide whether to keep `tests/` (fleet `code-testing` prefers E2E scripts while standalone library repos may use CI tests).
