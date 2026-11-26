# TODO — Standalone `ml-tool` Package Extraction & Handoff

Extracted from `~/.god-tier-cli/tools/ml_tool/` and refactored into a standalone
`scikit-learn` style Python library + opt-in `ml-cli` CLI (`v0.2.0`).

---

## Completed in `v0.2.0`

- [x] **P0 — Decoupled `../cli_common` monorepo dependency**:
  - Replaced `cli_common` imports across `cli.py`, `commands/shared.py`, `commands/reports.py`, `hub.py`, and `remote_colab.py` with self-contained [src/ml_tool/_toon.py](src/ml_tool/_toon.py) (`install_toon_help_patch` still delegates cleanly to `cli_common.toon_help` when running inside `god-tier-cli`).
- [x] **P1 — Dual `sklearn`-style library + optional extras in [pyproject.toml](pyproject.toml)**:
  - Slim core (`dependencies`): `numpy`, `pandas`, `pyarrow`, `pydantic`, `pyyaml`, `scikit-learn`, `scipy`.
  - Opt-in extras: `[cli]`, `[plots]`, `[hub]`, `[train]`, `[all]`, `requires-python = ">=3.12"`, removed rigid `==` constraints.
  - Added `ThresholdOptimizer`, `MultilabelThresholdOptimizer`, conformal `.fit()` / `.save()` / `.load()`, composable [PostProcessingPipeline](src/ml_tool/postprocess.py), and PEP 562 lazy top-level API in [src/ml_tool/__init__.py](src/ml_tool/__init__.py).
- [x] **P2 — Packaging & clean-venv E2E verification**:
  - Fixed `templates/.gitignore` wheel inclusion in `[tool.setuptools.package-data]`.
  - Verified `uv build --wheel` (83 files) + isolated venv E2E tests for both bare `core` wheel and `[cli,plots,hub]` (`ml-cli --help`, `technique list`, `init`, `status`) without `cli_common`.

---

## Remaining TODO

- [ ] **Naming decision**: Keep `ml-tool` / `ml_tool` or rename the distribution/package name (e.g. chosen mythology name) before stabilizing `v1.0.0`.
- [ ] **Remote GPU runner cleanup (`src/ml_tool/remote_colab.py`)**: Replace legacy local-tarball `--no-deps` upload steps with direct `uv pip install --system --break-system-packages "ml-tool[plots,hub] @ git+https://github.com/aiandcivilization/ml-tool.git@v0.2.0"` (and generalize `--provider colab|modal`).
- [ ] **Downstream migration (`notes-catboost`)**: Switch `/home/yanis/autoresearch/notes-catboost/pyproject.toml` from local `~/.god-tier-cli/tools/ml_tool` path to `aiandcivilization/ml-tool` (pinned tag `@v0.2.0` for Modal/prod reproducibility or local editable `-e /home/yanis/ml-tool` during active R&D).
- [ ] **Downstream migration (`flux` prod)**: Pin `ml-tool==0.2.0` (core only, zero CLI/plotting dependencies) for production calibration / thresholding / conformal / metrics.
- [ ] **Downstream cleanup (`~/.god-tier-cli`)**: Wire `ml-cli` dispatcher/deps to install `"ml-tool[cli,plots,hub] @ git+https://github.com/aiandcivilization/ml-tool.git@v0.2.0"` and archive/remove the legacy copy under `tools/ml_tool/` once parity is verified.
- [ ] **Pytest/E2E cleanup**: Decide whether to keep `tests/` (note fleet `code-testing` prefers E2E scripts while standalone library repos may use CI tests).
