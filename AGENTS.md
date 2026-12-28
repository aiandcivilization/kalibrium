# AGENTS.md — kalibrium

Machine-readable entrypoint for coding agents working in or consuming `kalibrium`.

- **Compact index**: [`llms.txt`](llms.txt)
- **Full API reference**: [`docs/api-reference.md`](docs/api-reference.md) (regenerate via `uv run scripts/generate_docs.py`)
- **Feature selection guide**: [`docs/feature-selection.md`](docs/feature-selection.md)
- **Hardware probe**: `from kalibrium.acceleration import hardware_capabilities` (auto-detects `cuda`, `mps`, `cpu`, `numba`, `polars`, `duckdb` without requiring `torch`)
- **Tests**: `uv run pytest`
- **Lint & types**: `uv run ruff check src tests`

## Rules

- Keep core dependencies slim (`numpy`, `polars`, `pyarrow`, `pydantic`, `pyyaml`, `scikit-learn`, `scipy`). Heavy or GPL libraries go in `[project.optional-dependencies]` with lazy imports.
- Never hardcode personal paths or credentials.
- After adding or modifying public modules/classes, re-run `uv run scripts/generate_docs.py` to keep `docs/api-reference.md` and `llms.txt` in sync.
