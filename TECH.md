# kalibrium — TECH.md

## Technology Matrix

| Layer | Technology | Version | Licence | Why this one |
|---|---|---|---|---|
| Language | Python | 3.13 (tool venv) | PSF-2.0 | The scientific stack below is the native Python stack; no rewrite of Polars/scikit-learn is sensible for a study manager. |
| CLI | Typer + `kalibrium._toon` | 0.27 / local | MIT | Self-contained TOON `--help` patch; delegates to `cli_common.toon_help` when present, otherwise works in a standalone install. Typer vendors its own Click, so no `click` dependency is declared. |
| Output | TOON (`python-toon`, `kalibrium._toon`) | 0.2 | MIT | Rule 1: one output format, no `--json`. JSON is storage and machine input only; the helper falls back to compact JSON only when `python-toon` is absent. |
| Store | SQLite (stdlib `sqlite3`), WAL | 3.x | Public domain | One file per project, transactional, no server, movable with the project because paths are stored relative to the root. |
| Tables | Polars + pyarrow (parquet) | 2.1 / 26.0 | MIT / Apache-2.0 | Parquet is columnar, typed and compact for the immutable dataset snapshots; CSV is the interchange format at the project edge. |
| Object model | Pydantic V2 | 2.14 | MIT | Frozen, validated version/checkpoint objects; `model_dump(mode="json")` feeds TOON without a hand-written serialiser. |
| Metrics | scikit-learn + scipy | 1.9 / 1.18 | BSD-3 | Agreement, ranking, calibration and isotonic primitives that would be a defect to re-implement. |
| Charts | matplotlib (Agg), no seaborn | 3.11 | PSF-based | Static PNGs, no browser and no JS runtime; the chart charter in `plots.py` keeps one visual contract across every study. |
| Config | PyYAML | 6.0 | MIT | The study config is YAML because it is read and edited by humans; snapshots are stored verbatim, so a config version is byte-identical to what produced the run. |
| Suggestion | rapidfuzz, difflib fallback | 3.14 / stdlib | MIT / PSF | `suggest "<goal>"` must work even in a bare install; rapidfuzz is a soft dependency imported lazily. |
| Hub | huggingface_hub (optional extra `hub`) | 2.4 | Apache-2.0 | The official client drives the same API as `hf`; it is opt-in so the core install stays lean and a lazy import names the exact enable command. |
| Remote compute | the fleet's `gpu-cli --provider colab`, as a subprocess | 0.1 | MIT (fleet) | `gpu-cli` owns sessions, authentication, transfer and compute-unit metering. `kalibrium` sequences it; re-implementing the Colab API would duplicate a protocol we do not control. |
| Run transport | one `.tar.gz` per run, `json` manifest + `sqlite3.backup()` | stdlib | PSF-2.0 | A single archive keeps the 500-file ceiling of recursive remote transfers out of the picture, and the manifest is the only file to read before deciding to merge. |

## Layer & Role

`kalibrium` is the domain library. Each module owns one concern and never imports
the CLI:

- `ontology.py` — frozen Pydantic objects (dataset version, config version, run,
  checkpoint, metric, result, diff summary); the vocabulary every other module
  speaks.
- `store.py` — the only SQLite access. Readers return ontology objects, writers
  take validated values. SQL lives in `sql/001_init.sql`; the short readers in
  `store.py` are deliberate one-liners.
- `hashing.py`, `datasets.py` — content addresses and immutable dataset
  versions, keyed or keyless diff, checkout.
- `splits.py` — the mechanics: explicit files, random (stratified/grouped),
  temporal, and k-fold (`KFoldSplitter`, `fold_frame`), plus `resolve_splits`
  which reads the `data:` block of a config.
- `dataset.py` — `Dataset`, the facade over `splits.py`: one frame plus its
  `key`/`target`/`time`/`group`, with `percentage()`, `temporal()` and
  `kfold()`. It refuses a key or a group in two roles, and a temporal draw whose
  groups span the whole timeline raises instead of emptying the train split.
- `configs.py` — YAML load, deep merge, dotted overrides, `extends` inheritance,
  diff on flattened keys, restore from a checkpoint.
- `tracking.py` — `Tracker`, `RunHandle`, checkpoint folders, aliases and
  relative symlinks. Never overwrites a run or checkpoint folder: a collision
  gets the next free `_N` suffix.
- `metrics.py`, `early_stopping.py`, `thresholds.py`, `multilabel_thresholds.py`,
  `calibration.py`, `conformal.py`, `imbalance.py`, `regularization.py`,
  `probabilistic.py` — the modelling, calibration, thresholding and scoring
  primitives, array-in / dict-or-DataFrame-out.
- `techniques.py`, `technique_losses.py`, `technique_modules.py`,
  `technique_optimizers.py`, `vendor/c_optim/` — the torch-lazy interchangeable
  technique registry and PyTorch factories (ASL, Adaptive ASL, ZLPR, DB-Loss,
  MSC, MSD/Cosine heads, Muon, Cautious AdamW + upstream `kyleliang919/C-Optim`
  `c-adamw`, AdEMAMix, Schedule-Free AdamW, SOAP, R-Drop), each citing its
  verified arXiv identifier and upstream repository.
- `plots.py`, `plots_gallery.py` — the chart charter and its end-to-end gallery.
- `hub.py` — Hugging Face Hub export/import: private-only push guard, dataset
  and checkpoint layouts, generated README cards, tags, digest verification and
  the artifact lineage row. `huggingface_hub` is imported lazily inside it.
- `checkpoint_publication.py` — the typed checkpoint release policy: standalone
  or Trainer-best selection, trainer-state filtering, deterministic manifests,
  optional same-run prune operations and `super_squash_history` finalization.
- `remote_colab.py` — the only module that knows Colab exists. Two halves:
  the portable run bundle (`export_run` / `import_run`, usable without Colab)
  and the remote run (`remote_run`, `status`, `logs`, `pull`, `stop`), which
  drives `gpu-cli --provider colab` as a subprocess and never re-implements the Colab API.
  `python -m kalibrium.remote_colab` is the entry point that runs *on* the
  runtime and answers `latest-run` / `export` against the pushed store.
- `scaffold.py` — the project layout, including the numbered `experiments/`
  folder.
- `cli.py` + `commands/` (`shared.py`, `study.py`, `data_config.py`, `runs.py`,
  `eval_metrics.py`, `plots.py`, `plot_renderers.py`, `hub_cmd.py`,
  `reports.py`) — modular Typer command slices, TOON rendering, exit codes and
  the error contract. They call the library; they compute nothing themselves.

The dispatcher (`god_tier_cli.cli.ml`) only routes to the tool; telemetry,
`inspect`, `show-config` and `show-env` are implemented once by `run_tool`.

## Strengths & Limitations

Strengths:

- Lineage is written by the run itself: resolved config text, dataset versions
  with digests, git sha and dirty flag, argv, host. A checkpoint folder plus the
  SQLite row reproduces the study months later.
- Dataset and config versions are immutable and content-addressed; re-committing
  identical content is a no-op, so a retried pipeline does not inflate history.
- One CLI covers the whole loop (scaffold → data → config → run → checkpoint →
  metrics → calibration → conformal → charts), so an agent never guesses a
  private script path.
- Charts are pure matplotlib PNGs with a fixed palette; they render headless and
  need no browser.
- Dataset versions and checkpoints travel to a private Hub repository with their
  content address in the path, a generated card and a commit-URL artifact row;
  a pull verifies the digest and the checkpoint manifest before registering.
- Checkpoint publication excludes optimizer/scheduler/RNG/scaler state by
  default and keeps `trainer_state.json` as provenance. `--include-resume-state`
  is the explicit resume opt-in. Clean releases are automatic: same-run
  superseded folders are pruned and Hub history is squashed by default;
  `--keep-superseded` and `--keep-history` are the explicit opt-outs.
- One run travels as one archive: the same bundle round-trips a run between two
  project stores on the same machine, and back from a Colab runtime, with the
  full metric history, the checkpoint folders and the config version. The
  importer verifies dataset digests instead of trusting a path, remaps the
  folders, and never duplicates a run it already holds.
- A remote run is the *real* project: the same `src/`, the same experiment
  folder, the same `.ml/ml.sqlite`, the same dataset parquet files and the same
  `kalibrium` wheel the local machine runs, so a Colab result is reproducible
  locally months later.

Limitations:

- Colab is an external Google service. The bundle guard (`etudes`/`flux` in the
  project path, a free-text column in a pushed dataset) requires an explicit
  `--confirm-no-client-data`; it is a guard rail, not an audit.
- A remote run needs one interactive OAuth authorization
  (`colab --auth=oauth2 usage`) before the first use; the tool refuses with the
  exact command instead of opening a browser itself.
- The runtime is capped at 12 h per session and background jobs are an Ultra
  feature on some accounts; the run must checkpoint, and `--timeout` kills the
  job rather than letting it overrun.
- `kalibrium` cannot read the remote log after a release: a `--detach` run must be
  pulled (or its log followed) before `colab stop`.
- The wheel is installed with `--no-deps` because its metadata names the
  path-installed `cli-common`; the dependency list is generated explicitly
  instead of relying on the wheel metadata.
- The remote store is a snapshot taken at push time. Two concurrent remote runs
  on the same session, or a local write during the run, are not merged: the
  imported run is the truth and local runs are untouched.

- SQLite is single-writer. Many concurrent trainers on one project serialize on
  the write lock; the store is designed for one machine, not a cluster.
- Dataset snapshots are full copies in parquet. There is no deduplication of
  unchanged row blocks across versions; a 50 GB dataset costs 50 GB per version.
- `kalibrium` does not train a model. It records, scores and plots; the model code
  stays in the project (`src/train.py`, `experiments/NN_*`).
- Conformal and calibration helpers assume an already-fitted model and a
  pre-computed probability matrix. They do not fit the base classifier.
- The Venn-Abers calibrator refits two isotonic regressions per test row: exact,
  but O(n_test × n_cal) and slow above a few thousand rows.
- The Hub commands need the optional `hub` extra (`uv sync --extra hub`); a
  bare install answers with the exact enable command instead of importing the
  package at startup.
- A dataset push sends the full parquet file, like the local version store; there
  is no chunked or incremental upload yet.

## Upgrade Triggers / Replacement Criteria

| Trigger | Action |
|---|---|
| A project needs multi-machine concurrent writes | Move the store to PostgreSQL behind the same `Store` interface; the ontology objects do not change. |
| Dataset versions exceed ~10× the raw data size | Add a content-defined chunk store (or Delta/Iceberg) and keep the version table as the pointer. |
| A single CSV diff exceeds memory | Stream the keyed diff with Polars lazy scans or DuckDB. |
| Charts must be interactive | Keep `plots.py` as the static export and add a thin Vega/Altair layer; do not fork the palette. |
| Venn-Abers on >10k rows becomes a bottleneck | Replace the per-row refit with the cross-fitting formulation, or cache the isotonic knots per unique calibrated score. |
| Another tool needs the same dataset-diff contract | Promote the diff engine to `cli_common`; a third copy is a defect. |
| Dataset versions must be shared across machines outside the Hub | Add a second backend behind the same `hub.py` contract; the private-only guard and the artifact row stay. |
| A dataset exceeds the Hub's per-file comfort zone | Split by version into chunked LFS files and keep the `.yaml` sidecar as the manifest; do not change the local store. |
| Runs must move between machines without a Hub | The run bundle already does; add a `--from`/`--to` remote (S3, GCS) behind `export_run`/`import_run` instead of a second archive format. |
| Colab gains a second provider (Kaggle, RunPod) | Keep `gpu-cli --provider colab` as the driver and add a provider module that exposes the same five operations (`new`, `push`, `exec`, `job`, `pull`); `remote_run` must not learn a second protocol. |
| A bundle outgrows one transfer | Chunk it, but keep `manifest.json` as the first member: the importer must still decide before extracting everything. |
| `python-toon` changes the array dialect | Upgrade `kalibrium._toon` first, then the tool; never hand-write a parser in the CLI. |

## Techs

No catalogued tech yet. When this tool adopts a technology, module, service or technique: `harness tech search "<problem>"` first, then `harness tech add <slug> ...`, then a row here.
