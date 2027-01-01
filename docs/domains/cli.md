# CLI (`kalibrium` / `kalibrium`)

> Typer command slices and TOON output helpers.

- **Namespace:** `kalibrium`
- **Modules:** `10` · **Classes:** `1` · **Functions:** `57` · **Lines:** `4,921`

## Overview

| Module | Lines | Classes | Functions | Summary |
|---|---:|---:|---:|---|
| `kalibrium.cli` | 300 | 0 | 1 | Typer CLI entry point for ``kalibrium``. |
| `kalibrium.commands.data_config` | 382 | 0 | 11 | Dataset version and YAML config version commands. |
| `kalibrium.commands.eval_metrics` | 857 | 0 | 5 | Evaluation metrics, split reports, calibration and conformal prediction. |
| `kalibrium.commands.hub_cmd` | 257 | 0 | 8 | Hugging Face Hub dataset and checkpoint publishing commands. |
| `kalibrium.commands.plots` | 210 | 0 | 1 | Root ``kalibrium plot`` dispatcher command. |
| `kalibrium.commands.plot_renderers` | 403 | 0 | 0 | Chart-rendering handlers invoked by ``kalibrium plot``. |
| `kalibrium.commands.reports` | 587 | 0 | 8 | Diagnosis reports, interchangeable technique inspection, and inference. |
| `kalibrium.commands.runs` | 713 | 0 | 11 | Run and checkpoint lifecycle commands (incl. remote Colab execution). |
| `kalibrium.commands.shared` | 373 | 1 | 0 | Shared CLI helpers: TOON output, error classification, path and table validation. |
| `kalibrium.commands.study` | 839 | 0 | 12 | Project lifecycle, experiment folders, dataset splits, migration and suggest. |

## `kalibrium.cli`

Typer CLI entry point for ``kalibrium``.

*Source:* `src/kalibrium/cli.py` (300 lines)

### Functions

- **`main()`**: Run the CLI and return the process exit code.

## `kalibrium.commands.data_config`

Dataset version and YAML config version commands.

*Source:* `src/kalibrium/commands/data_config.py` (382 lines)

### Functions

- **`data_add(name, file, key, target, date, message)`**: Commit a table as a new immutable dataset version.
- **`data_list()`**: List every dataset with its version count.
- **`data_log(name)`**: Version history of one dataset.
- **`data_show(ref)`**: Schema and profile of one dataset version.
- **`data_diff(base_ref, head_ref, rows)`**: Compare two versions, git style, with a ``+``/``-``/``~`` sample.
- **`data_checkout(ref, out)`**: Write one dataset version to a file.
- **`config_add(file, name, message)`**: Snapshot a YAML config as an immutable version.
- **`config_list()`**: List every config version.
- **`config_show(ref)`**: Print one resolved config version.
- **`config_diff(a_ref, b_ref)`**: Diff two configs on their flattened keys.
- **`config_restore(checkpoint_ref, out)`**: Write the config that produced a checkpoint.

## `kalibrium.commands.eval_metrics`

Evaluation metrics, split reports, calibration and conformal prediction.

*Source:* `src/kalibrium/commands/eval_metrics.py` (857 lines)

### Functions

- **`metrics_compute(csv, true_col, pred_col, proba_cols, classes, proba_classes, group_col, carry_cols, run...)`**: Score a CSV of predictions, optionally logging into a run.
- **`metrics_compare(csv, true_col, pred_a, pred_b, classes, group_col, task, bootstrap, ci_level, seed)`**: Compare two prediction columns on the same rows with a paired bootstrap test.
- **`calibrate_report(csv, true_col, proba_cols, classes, bins, strategy)`**: Calibration report and reliability curve.
- **`calibrate_quantile(csv, true_col, pred_col, level, n_bins, calib_frac, calib_mode, seed)`**: Fit a monotone quantile recalibrator and report before/after metrics.
- **`conformal_report(csv, true_col, proba_cols, classes, task, lo_col, hi_col, calib_mode, levels, score, ca...)`**: Conformal coverage and set size (classification) or intervals (regression).

## `kalibrium.commands.hub_cmd`

Hugging Face Hub dataset and checkpoint publishing commands.

*Source:* `src/kalibrium/commands/hub_cmd.py` (257 lines)

### Functions

- **`hub_whoami()`**: Show the authenticated Hugging Face account, never the token.
- **`hub_probe()`**: Check Hub API reachability and token status without printing the token.
- **`hub_push_dataset(dataset_ref, repo, private, message, confirm_no_client_data)`**: Upload one immutable dataset version, its YAML sidecar and the dataset card.
- **`hub_push_ckpt(checkpoint_ref, repo, private, message, confirm_no_client_data, alias_branch, include_r...)`**: Upload one checkpoint folder, its metadata, a manifest and the model card.
- **`hub_pull_dataset(repo, name, version, register)`**: Download one dataset version, verify digest and file sha, optionally register it.
- **`hub_pull_ckpt(repo, folder, import_it, experiment, alias)`**: Download one checkpoint folder, verify its manifest, optionally import it.
- **`hub_list(repo, repo_type)`**: List datasets or checkpoints of one repository, with versions and dates.
- **`hub_tags(repo, repo_type)`**: List tags and branches of one Hugging Face Hub repository.

## `kalibrium.commands.plots`

Root ``kalibrium plot`` dispatcher command.

*Source:* `src/kalibrium/commands/plots.py` (210 lines)

### Functions

- **`register_plot_command(app)`**: Register the ``plot`` command on ``app``.

## `kalibrium.commands.plot_renderers`

Chart-rendering handlers invoked by ``kalibrium plot``.

*Source:* `src/kalibrium/commands/plot_renderers.py` (403 lines)

## `kalibrium.commands.reports`

Diagnosis reports, interchangeable technique inspection, and inference.

*Source:* `src/kalibrium/commands/reports.py` (587 lines)

### Functions

- **`imbalance_report(csv, target, model, task)`**: Diagnose class imbalance and order the remedies.
- **`proba_report(csv, true_col, quantile_cols, quantiles)`**: Quantile forecast report: pinball, CRPS, PIT, interval coverage.
- **`technique_list(kind)`**: List the interchangeable techniques of the registry.
- **`technique_probe()`**: Inspect local GPU compute capability, installed kernels (FA2/3/4, Liger, QuACK, torchao) and recommended backend.
- **`technique_batch_size(vram_gb, model, params_b, layers, hidden_size, max_length, target_effective_batch, dtyp...)`**: Estimate optimal train/valid/eval batch sizes & gradient accumulation for GPU speed.
- **`technique_params(target)`**: Inspect constructor parameters, types and defaults of a Python class in kalibrium.
- **`technique_show(slug, graph)`**: Show one technique: what it does, its defaults, and where the evidence lives.
- **`register_report_root(app)`**: Register root ``overfit`` and ``predict`` commands on ``app``.

## `kalibrium.commands.runs`

Run and checkpoint lifecycle commands (incl. remote Colab execution).

*Source:* `src/kalibrium/commands/runs.py` (713 lines)

### Functions

- **`run_log(name, experiment, kind, config, dataset, param, metric, split, seed, status, notes, tag)`**: Create and log a run directly from the CLI without inline Python over Tracker.
- **`run_list(experiment, kind, limit)`**: List runs, newest first.
- **`run_show(run)`**: Full detail of one run: params, datasets, config, metrics, checkpoints.
- **`run_compare(runs, metrics_keys, split, bootstrap, ci_level, seed)`**: Compare several runs on chosen metrics.
- **`run_report(run, split, build)`**: Print the TOON report an agent reads instead of the figures.
- **`run_export(run, out)`**: Export one run as a portable bundle.
- **`run_import(bundle)`**: Merge a run bundle into this project store.
- **`ckpt_list(experiment)`**: List checkpoints.
- **`ckpt_show(ref)`**: Detail of one checkpoint: folder, files, metrics, aliases, run.
- **`ckpt_alias(name, checkpoint_ref)`**: Point an alias name at a checkpoint.
- **`ckpt_import(path, experiment, alias, config)`**: Register an existing checkpoint folder as a finished run.

## `kalibrium.commands.shared`

Shared CLI helpers: TOON output, error classification, path and table validation.

*Source:* `src/kalibrium/commands/shared.py` (373 lines)

### Classes

#### `class CliError` — A failure with a known origin and a known next command.

## `kalibrium.commands.study`

Project lifecycle, experiment folders, dataset splits, migration and suggest.

*Source:* `src/kalibrium/commands/study.py` (839 lines)

### Functions

- **`experiment_new(name, hypothesis, primary_metric, extends)`**: Create one experiment folder: config, README, results, checkpoints, graphs.
- **`experiment_list()`**: List the experiment folders with run, checkpoint and graph counts.
- **`experiment_show(name)`**: Paths and counts of one experiment folder.
- **`experiment_clone(src, dst, hypothesis, idea, arxiv, set_override)`**: Clone an experiment's config.yaml into a new canonical folder without modifying the source.
- **`experiment_validate(config_path)`**: Resolve ``extends:`` chains and validate an experiment config against the typed contract.
- **`split_show(config)`**: Resolve the split of a config and print the size of each role.
- **`split_folds(source, n_splits, key_col, target, group_col, stratify, shuffle, seed)`**: Draw K train/validation folds and print their sizes and class mix.
- **`split_make(source, test_size, valid_size, calib_size, method, time_col, group_col, stratify, key_c...)`**: Split one source and write one parquet per role, leak-free for temporal.
- **`split_walk_forward(source, time_col, n_splits, gap, embargo, horizon, label_end_col, train_window, key_col)`**: Draw leak-free walk-forward or purged time-series folds.
- **`split_audit(config, time_col, min_gap)`**: Check split chronology, timestamps and purge gap for leakage.
- **`migrate_layout_command(graphs, apply)`**: Move legacy runs, checkpoints and figures into experiment folders.
- **`register_study_root(app, catalog_fn)`**: Register root study commands (``init``, ``status``, ``suggest``) on ``app``.

