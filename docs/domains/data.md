# Data & Splits

> Datasets, YAML configs, purged chronological splits, hashing, SQLite store, and ontology.

- **Namespace:** `kalibrium.data`
- **Modules:** `10` · **Classes:** `29` · **Functions:** `47` · **Lines:** `5,125`

## Overview

| Module | Lines | Classes | Functions | Summary |
|---|---:|---:|---:|---|
| `kalibrium.dataset` | 387 | 2 | 1 | One dataset and the splits you can draw from it, in one object. |
| `kalibrium.datasets` | 839 | 0 | 8 | Dataset versions: content-addressed snapshots, loading, diff and checkout. |
| `kalibrium.configs` | 327 | 0 | 12 | YAML configuration versions: deep merge, dotted overrides, diff and restore. |
| `kalibrium.splits` | 1433 | 10 | 8 | Dataset splitting: explicit files, random holdout and temporal holdout. |
| `kalibrium.leakage_audit` | 584 | 3 | 0 | Unified dataset leakage, causality, temporality, and drift auditor. |
| `kalibrium.hashing` | 132 | 0 | 5 | Content hashing for datasets, files and configuration text. |
| `kalibrium.store` | 786 | 2 | 2 | SQLite store of an ML project (``.ml/ml.sqlite``) and project root discovery. |
| `kalibrium.ontology` | 200 | 12 | 0 | Pydantic V2 ontology of an ML project. |
| `kalibrium.layout` | 150 | 0 | 8 | Canonical experiment-centric project layout. |
| `kalibrium.migrate` | 287 | 0 | 3 | One-shot migration into the experiment-centric layout. |

## `kalibrium.dataset`

One dataset and the splits you can draw from it, in one object.

*Source:* `src/kalibrium/dataset.py` (387 lines)

### Classes

#### `class Fold` — One fold of a k-fold draw: the rows that train, the rows that score.

- `n_train()`
- `n_valid()`
- `to_dict()`

#### `class Dataset` — A frame plus the column roles every split method needs.

- `from_frame(frame, **kwargs)`: Wrap an in-memory frame.
- `from_file(path, columns, **kwargs)`: Read one CSV or parquet file, optionally projecting ``columns``.
- `from_store(store, ref, columns, **kwargs)`: Read one immutable dataset version (``name@v2``, ``name@digest``).
- `from_config(store, config)`: Build from the `data:` block of a resolved experiment config.
- `summary()`: Rows, period and target distribution, for a manifest.
- `holdout(method, *, test_size, valid_size, seed, stratify, group)`: One draw, by ``random`` or ``temporal``; returns ``{role: frame}``.
- `percentage(*, test_size, valid_size, seed, stratify, group)`: Random holdout by percentage, optionally stratified and grouped.
- `temporal(*, test_size, valid_size, keep_groups_together)`: Last share of the timeline becomes test, the share before it validation.
- `kfold(*, n_splits, shuffle, seed, stratify, group)`: K train/validation pairs, with the same guarantees as a holdout.
- `kfold_summaries(*, n_splits, shuffle, seed, stratify, group)`: Compute K-fold sizes and target shares without copying DataFrames.
- `iter_kfold(**kwargs)`: Iterator form, for a loop that should not hold every fold at once.
- `write(parts, directory)`: Write one parquet per role plus the manifest that pins the draw.

### Functions

- **`keep_groups_together_across(parts, group_col, key_col)`**: Move a straddling group into the later role: train -> valid -> test.

## `kalibrium.datasets`

Dataset versions: content-addressed snapshots, loading, diff and checkout.

*Source:* `src/kalibrium/datasets.py` (839 lines)

### Functions

- **`write_parquet_atomic(df, path, *, compression, statistics, row_group_size, dictionary_encoding)`**: Write a Parquet file atomically with Zstd compression and statistics.
- **`scan_table(path, columns)`**: Return a lazy scan over a Parquet or CSV/TSV file with column validation.
- **`read_table(path, columns)`**: Read a CSV (``;`` or ``,`` separator) or a parquet file.
- **`profile(df, target_column, date_column)`**: Profile a dataset for storage and for the dataset log.
- **`add_version(store, name, path, key_columns, target_column, date_column, message)`**: Commit a table as a new immutable dataset version.
- **`load(store, ref, columns)`**: Load a dataset version by ``name``, ``name@v2`` or ``name@<digest>``.
- **`checkout(store, ref, out_path)`**: Write one dataset version to a CSV or parquet file and return the path.
- **`diff(store, base_ref, head_ref, sample_rows)`**: Compare two dataset versions, git style.

## `kalibrium.configs`

YAML configuration versions: deep merge, dotted overrides, diff and restore.

*Source:* `src/kalibrium/configs.py` (327 lines)

### Functions

- **`load_yaml(path)`**: Read a YAML file and return its top-level mapping.
- **`loads_yaml(text)`**: Parse YAML text into a top-level mapping (empty text returns ``{}``).
- **`dump_yaml(config)`**: Serialise a mapping as block-style YAML, preserving insertion order.
- **`deep_merge(base, override)`**: Recursively merge ``override`` into ``base`` and return a new mapping.
- **`apply_overrides(config, overrides)`**: Apply dotted ``key=value`` overrides; values are parsed by ``yaml.safe_load``.
- **`resolve_inheritance(path)`**: Load a YAML file, resolving its top-level ``extends`` chain.
- **`load_layers(*paths)`**: Deep-merge layered config files in order (mother first, daughter last).
- **`flatten(config, prefix)`**: Return dotted ``a.b.c -> value`` keys; lists and scalars stay leaves.
- **`add(store, path_or_dict, name, message)`**: Snapshot a YAML file or a mapping as a config version.
- **`resolve_config(store, config, name)`**: Accept a path, a mapping, a config ref or a version and return the version.
- **`diff(store, a_ref, b_ref)`**: Diff two config versions on their flattened keys.
- **`restore(store, checkpoint_ref, out_path)`**: Write the config that produced a checkpoint and report its dataset refs.

## `kalibrium.splits`

Dataset splitting: explicit files, random holdout and temporal holdout.

*Source:* `src/kalibrium/splits.py` (1433 lines)

### Classes

#### `class SplitError` — A split that cannot be produced or that would leak rows.

#### `class SplitPlan` — Everything needed to reproduce one split, stored next to the run.

- `to_dict()`

#### `class ExplicitSplitter` — Two or three sources, one per role: the train and test files are distinct.

- `split(frame)`

#### `class RandomSplitter` — Random holdout of one frame, optionally stratified or grouped.

- `split(frame)`

#### `class TemporalSplitter` — Chronological holdout with optional gap/embargo and timestamp-aligned cuts.

- `split(frame)`: Return chronological train/calib/valid/test frames without overlap.

#### `class PurgedTimeSeriesSplitter` — Walk-forward CV that purges train rows whose label horizon overlaps valid.

- `folds(frame)`: Return chronological folds with leaking training rows removed.
- `split(frame)`: Return fold 0 as a plain holdout for API compatibility.

#### `class WalkForwardSplitter` — Expanding or rolling walk-forward folds for honest time-series validation.

- `folds(frame)`: Return one ``{"fold", "train", "valid"}`` frame pair per fold.
- `split(frame)`: Return fold 0 as a plain holdout for API compatibility.

#### `class KFoldSplitter` — K-fold cross-validation over one frame.

- `folds(frame)`: Return one ``{"train", "valid"}`` pair per fold.
- `fold_summaries(frame, *, target_col)`: Return fold sizes and target shares using vectorized NumPy without copying DataFrames.
- `split(frame)`: Fold 0 as a plain holdout, so a k-fold splitter drops into a holdout API.

#### `class MultilabelStratifiedKFoldSplitter` — Iterative stratification for multi-label datasets (Sechidis et al., 2011).

- `folds(frame)`
- `split(frame)`

#### `class PanelTimeSeriesSplitter` — Chronological purged splitter for multi-entity panel time series.

- `split(frame)`: Return chronological panel splits (plus optional ``test_unseen_groups``).

### Functions

- **`recommend_splitter(dataset_kind, *, time_col, group_col, stratify, label_cols, horizon, embargo, n_splits,...)`**: Return a leak-safe default splitter matching ``dataset_kind``.
- **`fold_frame(frame, *, n_splits, shuffle, seed, stratify, group_col, key_col)`**: Shortcut for :class:`KFoldSplitter`: one ``{"train", "valid"}`` per fold.
- **`split_frame(frame, method, test_size, valid_size, seed, stratify, group_col, time_col, key_col, cal...)`**: Split one frame with the named method.
- **`read_source(store, source)`**: Read one dataset ref (``name@v2``) or one CSV/parquet path.
- **`resolve_splits(store, config, *, validate_key)`**: Return ``train``/``valid``/``test`` frames from a resolved config.
- **`audit_temporal_split(parts, *, time_col, frame, min_gap, by_timestamp)`**: Audit chronological order and gap between split roles to catch leaks.
- **`describe_splits(parts)`**: One row per role: size, share, first and last index.
- **`write_splits(parts, directory, plan)`**: Write one parquet per role plus ``split.yaml`` into ``directory``.

## `kalibrium.leakage_audit`

Unified dataset leakage, causality, temporality, and drift auditor.

*Source:* `src/kalibrium/leakage_audit.py` (584 lines)

### Classes

#### `class LeakageFinding` — One leakage, causality, balance, or distribution-shift finding.

- `to_dict()`

#### `class LeakageReport` — Aggregated outcome from :class:`LeakageAuditor.audit`.

- `n_errors()`
- `n_warnings()`
- `raise_for_errors()`: Raise ``ValueError`` summarizing every blocking leakage error.
- `to_dict()`

#### `class LeakageAuditor` — Audit splits and features for leakage, causality violations, and drift.

- `audit(parts, *, source)`: Execute all applicable leakage, causality, and shift checks.

## `kalibrium.hashing`

Content hashing for datasets, files and configuration text.

*Source:* `src/kalibrium/hashing.py` (132 lines)

### Functions

- **`file_sha256(path)`**: Return the hexadecimal SHA-256 of a file, read in chunks.
- **`text_sha256(text)`**: Return the hexadecimal SHA-256 of UTF-8 text.
- **`schema_json(df)`**: Return a canonical JSON object mapping sorted column names to dtypes.
- **`row_hashes(df)`**: Return one uint64 hash per row, computed on sorted column names.
- **`dataset_digest(df)`**: Return a 12-hex-character, order-insensitive content digest.

## `kalibrium.store`

SQLite store of an ML project (``.ml/ml.sqlite``) and project root discovery.

*Source:* `src/kalibrium/store.py` (786 lines)

### Classes

#### `class ProjectNotFound`

#### `class Store` — Typed access to the project database. Every reader returns ontology objects.

- `create(root)`
- `open(start)`
- `connect()`
- `rel(path)`: Store paths relative to the project root so the project can move.
- `abs(path)`
- `get_or_create_dataset(name, key_columns, target_column, date_column, description)`
- `get_dataset(name)`
- `list_datasets()`
- `insert_dataset_version(values)`
- `find_dataset_version_by_digest(dataset_id, digest)`
- `get_dataset_version_by_id(version_id)`
- `resolve_dataset_ref(ref)`: ``name`` (latest), ``name@v3``, ``name@3``, ``name@<digest prefix>``, ``name@latest``.
- `list_dataset_versions(name)`
- `insert_config(name, sha256, yaml_text, source_path, message)`
- `resolve_config_ref(ref)`
- `get_config(config_id)`
- `list_configs()`
- `insert_run(values)`
- `set_run_status(run_id, status, ended_at)`: Close a run; ``ended_at`` keeps the remote timestamp when importing a bundle.
- `link_dataset(run_id, role, dataset_version_id)`
- `log_params(run_id, params)`
- `log_metrics(run_id, values)`
- `set_tag(run_id, key, value)`
- `system_run(experiment)`: Return the synthetic run that anchors artifacts no training run owns.
- `add_artifact(run_id, kind, path, sha256)`
- `add_checkpoint(run_id, path, step, monitor, score, sha256)`
- `set_alias(name, checkpoint_id)`
- `resolve_checkpoint(ref)`: An alias (``best``, ``prod``, ``<experiment>:best``), a numeric id, a run id or a path.
- `checkpoint_by_path(path)`: Return the checkpoint registered for a folder path, if any.
- `list_checkpoints(experiment)`
- `checkpoint_rows(experiment)`: Checkpoint rows joined with their run, for the CLI tables.
- `list_aliases()`: Alias names with the checkpoint and run they point at.
- `counts()`: Return the size of every table the ``status`` command reports.
- `list_runs(experiment, kind, limit)`
- `run_exists(run_id)`: Return whether a run id exists exactly (no prefix matching).
- `resolve_run_id(ref)`
- `get_run(ref)`
- `metric_table(keys, split, experiment)`
- `metric_history(run_id, key, split)`
- `all_metrics(run_id)`: Every logged metric value of a run, including the full step history.
- `artifact_rows(run_id)`: Artifacts registered against a run, oldest first.
- `migration_runs()`: Every run with the folder it currently points at.
- `update_run_dir(run_id, run_dir)`: Repoint a run at its new folder after a layout migration.
- `update_checkpoint_path(checkpoint_id, path)`: Repoint a checkpoint at its new folder after a layout migration.
- `rewrite_artifact_paths(old_prefix, new_prefix)`: Rewrite every artifact path that starts with ``old_prefix``.

### Functions

- **`now_iso()`**
- **`find_root(start)`**: Walk up from ``start`` until a folder holding ``.ml/`` is found.

## `kalibrium.ontology`

Pydantic V2 ontology of an ML project.

*Source:* `src/kalibrium/ontology.py` (200 lines)

### Classes

#### `class RunStatus`

#### `class RunKind`

#### `class DatasetRole`

#### `class ColumnSchema`

#### `class Dataset` — A named dataset of the project (train, test, benchmark...).

#### `class DatasetVersion` — One immutable, content-addressed snapshot of a dataset.

- `ref()`

#### `class ConfigVersion` — One immutable snapshot of a YAML config, deduplicated by sha256.

- `ref()`

#### `class MetricValue`

#### `class Checkpoint`

#### `class Run` — A training / evaluation / benchmark execution and all its lineage.

- `metric(key, split, group)`

#### `class Result` — The evaluation of one checkpoint on one dataset version (one split).

#### `class DiffSummary` — Git-like summary of the change between two dataset versions.

## `kalibrium.layout`

Canonical experiment-centric project layout.

*Source:* `src/kalibrium/layout.py` (150 lines)

### Functions

- **`safe_name(value)`**: Make an experiment name safe for a file or folder name.
- **`experiment_dir(root, experiment)`**: Return the folder of one experiment without creating it.
- **`ensure_experiment(root, experiment)`**: Create the experiment folder and its four sub-folders; idempotent.
- **`results_dir(root, experiment, create)`**: Return ``experiments/<experiment>/results``.
- **`checkpoints_dir(root, experiment, create)`**: Return ``experiments/<experiment>/checkpoints``.
- **`graphs_dir(root, experiment, create)`**: Return ``experiments/<experiment>/graphs``.
- **`exports_dir(root, experiment, create)`**: Return ``experiments/<experiment>/exports``.
- **`experiment_of(root, path)`**: Return the experiment owning ``path``, or ``None`` outside the tree.

## `kalibrium.migrate`

One-shot migration into the experiment-centric layout.

*Source:* `src/kalibrium/migrate.py` (287 lines)

### Functions

- **`parse_graph_map(values)`**: Parse ``section=experiment`` pairs for the figures migration.
- **`migrate_layout(store, *, graph_map, apply)`**: Move legacy runs, checkpoints and figures into experiment folders.
- **`metadata_count(directory)`**: Count real directories (never symlinks) in a legacy checkpoint root.

