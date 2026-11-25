# TODO — Standalone `ml-tool` Package Extraction & Handoff

Extracted verbatim from `~/.god-tier-cli/tools/ml_tool/` (`HEAD` clean tracked snapshot).
Next agent: turn this snapshot into an independent, cleanly installable Python library + CLI (`uv pip install git+https://github.com/aiandcivilization/ml-tool.git`).

---

## P0 — Remove monorepo `../cli_common` coupling (blocking external installs)

- [ ] **Decouple `cli-common` path dependency** in [pyproject.toml](pyproject.toml):
  - Currently declares `cli-common = { path = "../cli_common", editable = true }` under `[tool.uv.sources]`, which breaks `uv pip install git+...`, Docker builds, Colab/Modal workers, and production repos (previously worked around with `--no-deps`).
  - Audit the **only 5 files** importing `cli_common`:
    - `src/ml_tool/cli.py` (`install_toon_help_patch`)
    - `src/ml_tool/commands/shared.py` (`render_data_as_toon`)
    - `src/ml_tool/commands/reports.py` (`render_data_as_toon`)
    - `src/ml_tool/hub.py` (`toon_query`)
    - `src/ml_tool/remote_colab.py` (`toon_query`)
  - Either inline/vendor minimal zero-external-path TOON helpers in `src/ml_tool/_toon.py`, OR make `cli_common` an optional `[cli]` git dependency while guaranteeing **zero `cli_common` / `typer` imports in the core library path**.

## P1 — Dual "Library + CLI" packaging & lightweight extras (`sklearn`-style)

- [ ] **Split optional dependencies (`[project.optional-dependencies]`)** so production scoring/inference stays minimal while R&D/CLI stay full-featured:
  - Core (`dependencies`): `numpy`, `pandas`, `pyarrow`, `scipy`, `scikit-learn`, `pydantic>=2.7`, `pyyaml`.
  - `plots`: `matplotlib`, `numba>=0.68.1`.
  - `hub`: `huggingface_hub>=0.30`.
  - `cli`: `typer`, `python-toon` (plus whatever minimal TOON helper replaces `cli_common`).
  - `train`: `torch>=2.5`, `transformers>=4.51`, `peft>=0.15`, `accelerate>=1.0`, `datasets>=3.0` *(keep PyTorch/HF optional so GPU containers keep preinstalled CUDA torch)*.
  - Keep `[project.scripts] ml-cli = "ml_tool.cli:main"` working out of the box when `[cli]` is installed.
- [ ] **Expose a clean top-level Python API (`src/ml_tool/__init__.py`)**:
  - Export curated symbols (`Dataset`, `Tracker`, `RunHandle`, `EvaluationBatchMixin`, `TechniqueLossMixin`, `make_technique_trainer_class`, `calibration`, `conformal`, `metrics`, `serving`) with lazy imports for heavy/optional deps (`torch`, `matplotlib`, `huggingface_hub`).
- [ ] **Check `requires-python`** (`>=3.12,<3.15` vs `>=3.12`) so Python 3.13/3.14 consumers (e.g. `notes-catboost`) resolve without friction.
- [ ] **Decide final distribution/import name** (keep `ml-tool` / `ml_tool` or rename to chosen mythological name before tagging `v0.1.0`).

## P2 — Build, packaging & remote GPU workflow verification

- [ ] **Update `.gitignore` & lockfile**: keep `.venv/`, `__pycache__/`, `build/`, `dist/`, `.ruff_cache/`, `.pytest_cache/`, `*.egg-info/` ignored; decide whether to track `uv.lock`.
- [ ] **Verify wheel completeness (`uv build`)**: prove `sql/*.sql`, `templates/**/*`, `fonts/*.ttf`, `fonts/OFL.txt`, `vendor/**/LICENSE` are all bundled in the built `.whl`.
- [ ] **Clean-venv E2E smoke test** (from outside this directory, without `cli_common` on disk):
  - `uv venv /tmp/ml-smoke && uv pip install --python /tmp/ml-smoke/bin/python "/home/yanis/ml-tool[cli,hub,plots]"`
  - Verify `import ml_tool` (metrics, calibration, conformal, technique_trainer, Store, Dataset) AND `ml-cli --help` pass cleanly.
- [ ] **Update `remote_colab.py` / Modal guidance**: replace local tarball `--no-deps` push hacks with clean `uv pip install --system --break-system-packages "ml-tool[plots,hub] @ git+https://github.com/aiandcivilization/ml-tool.git@main"`.

## P3 — Downstream migration (after `v0.1.0` tag passes)

- [ ] Migrate `/home/yanis/autoresearch/notes-catboost/pyproject.toml` from local `../.god-tier-cli/tools/ml_tool` path to `aiandcivilization/ml-tool` (pinned tag/rev for prod/reproducibility or local editable `-e /home/yanis/ml-tool` during active dev).
- [ ] Migrate `/home/yanis/flux` production scoring/calibration dependencies to pinned `ml-tool==<tag>`.
- [ ] Update `~/.god-tier-cli` dispatcher/deps (`ml-cli`) to install `ml-tool[cli,hub,plots]` from this repo and deprecate `tools/ml_tool/` in the monorepo once parity is verified.
