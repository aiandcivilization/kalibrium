# Tracking, Hub & Remote

> SQLite run tracking, Hugging Face Hub publishing policy, checkpoint release, Google Colab runner, and project scaffolding.

- **Namespace:** `kalibrium.ops`
- **Modules:** `10` · **Classes:** `12` · **Functions:** `54` · **Lines:** `4,660`

## Overview

| Module | Lines | Classes | Functions | Summary |
|---|---:|---:|---:|---|
| `kalibrium.tracking` | 848 | 2 | 0 | Run tracking: runs, metrics, artifacts and checkpoints in a project store. |
| `kalibrium.hub` | 1195 | 3 | 11 | Hugging Face Hub export and import for an kalibrium project. |
| `kalibrium.checkpoint_publication` | 334 | 2 | 0 | Release policy for publishing one ML checkpoint to the Hugging Face Hub. |
| `kalibrium.remote.errors` | 213 | 2 | 0 | Shared imports, constants, and exception helpers for remote Colab runs. |
| `kalibrium.remote.driver` | 343 | 0 | 18 | Subprocess wrapper around ``gpu-cli --provider colab``. |
| `kalibrium.remote.guards` | 197 | 1 | 5 | Entrypoint planning, dataset resolution, and confidentiality guards. |
| `kalibrium.remote.bundle` | 279 | 1 | 5 | Wheel building, SQLite snapshotting, and tar bundle assembly. |
| `kalibrium.remote.transfer` | 442 | 0 | 2 | Idempotent run export/import between SQLite stores. |
| `kalibrium.remote.runner` | 672 | 1 | 12 | Remote state tracking, job polling, execution orchestration, and CLI entrypoint. |
| `kalibrium.scaffold` | 137 | 0 | 1 | Project scaffolding: canonical layout, study files and starter source. |

## `kalibrium.tracking`

Run tracking: runs, metrics, artifacts and checkpoints in a project store.

*Source:* `src/kalibrium/tracking.py` (848 lines)

### Classes

#### `class RunHandle` — Live handle on a run started by :class:`Tracker`.

- `log_params(params)`: Merge parameters into the run.
- `log_metric(key, value, step, split, group)`: Log one metric value at one step.
- `log_metrics(metrics, step, split, group)`: Log several metrics at the same step, split and group.
- `log_evaluation(split, y_true, y_pred, *, proba, classes, proba_classes, group, task, n_bins, figures, ...)`: Score one split, write its folder and its figures.
- `log_result(result)`: Log an evaluation result: metrics, per-group metrics, calibration and conformal blocks.
- `log_artifact(path, kind)`: Copy an artifact into the run folder and register it; return the stored path.
- `set_tag(key, value)`: Set a run tag.
- `save_checkpoint(files, step, monitor, score, mode, extra)`: Copy model files into a new checkpoint folder and register it.
- `finish(status)`: Close the run with a terminal status and write its summary files.

#### `class Tracker` — Entry point for recording runs and checkpoints in a project.

- `start_run(name, experiment, kind, config, datasets, params, seed, parent_checkpoint, notes)`: Open a new run and return its live handle.
- `import_checkpoint(path, experiment, alias, config_path, notes)`: Register an existing legacy checkpoint folder as a finished run.

## `kalibrium.hub`

Hugging Face Hub export and import for an kalibrium project.

*Source:* `src/kalibrium/hub.py` (1195 lines)

### Classes

#### `class HubUnavailableError` — Raised when the optional ``huggingface_hub`` extra is not installed.

#### `class GuardRefusedError` — Raised when the confidentiality guard refuses a push.

#### `class HubError` — Raised when the Hub API or a local precondition fails.

### Functions

- **`token_status()`**: Return ``(present, source)`` for the Hub token, never the value.
- **`has_hf_token_binding()`**: Return whether `kalibrium` has an HF_TOKEN vault binding, never any secret.
- **`token_setup()`**: Return ``(hint, next_command)`` for a missing Hub token.
- **`whoami()`**: Return the authenticated account, never the token.
- **`probe()`**: Check API reachability and token status; the error body is never sliced.
- **`push_dataset(store, dataset_ref, *, repo, private, message, confirm_no_client_data)`**: Upload one immutable dataset version plus its YAML sidecar and card.
- **`push_checkpoint(store, checkpoint_ref, *, repo, private, message, confirm_no_client_data, alias_branch,...)`**: Upload one checkpoint folder, its metadata and a generated model card.
- **`pull_dataset(store, repo, name, *, version, register)`**: Download one dataset version, verify digest and file sha, optionally register it.
- **`pull_checkpoint(store, repo, folder, *, import_it, experiment, alias)`**: Download one checkpoint folder, verify its manifest, optionally import it.
- **`list_repo(repo, repo_type)`**: List the datasets or checkpoints of one repository, grouped and dated.
- **`list_tags(repo, repo_type)`**: List tags and branches of one Hugging Face Hub repository.

## `kalibrium.checkpoint_publication`

Release policy for publishing one ML checkpoint to the Hugging Face Hub.

*Source:* `src/kalibrium/checkpoint_publication.py` (334 lines)

### Classes

#### `class CheckpointPublicationError` — Raised when a checkpoint cannot be selected or published safely.

#### `class CheckpointPublication` — A validated checkpoint and its explicit Hub release policy.

- `from_folder(source, destination_prefix, run_text, *, include_resume_state, prune_superseded, squash...)`: Validate and select the checkpoint before any Hub mutation.
- `payloads()`: Return publishable files, keeping Trainer provenance metadata.
- `manifest()`: Return the deterministic SHA-256 manifest for publishable files.
- `file_entries()`: Return the existing CLI output rows for files in this publication.
- `superseded_folders(existing_entries, run_id)`: Return same-run checkpoint folders superseded by this publication.
- `operations(hub_module, existing_entries, run_id)`: Build Hub add/delete operations for files, manifest and optional prune.
- `finalize_commit(api, repo_id, commit)`: Optionally squash history and return the authoritative head commit.

## `kalibrium.remote.errors`

Shared imports, constants, and exception helpers for remote Colab runs.

*Source:* `src/kalibrium/remote/errors.py` (213 lines)

### Classes

#### `class RemoteError` — A remote operation failed, with the layer that raised it and the next move.

#### `class GuardRefusedError` — The confidentiality guard refused to send client data to Google.

## `kalibrium.remote.driver`

Subprocess wrapper around ``gpu-cli --provider colab``.

*Source:* `src/kalibrium/remote/driver.py` (343 lines)

### Functions

- **`colab_binary()`**: Return the absolute path of ``gpu-cli``, or refuse with the fix.
- **`token_path()`**: Location of the OAuth token cached by the official client.
- **`auth_state()`**: Report whether an OAuth token is cached; the token value is never read.
- **`require_auth()`**: Refuse before provisioning anything when the account is not authorized.
- **`usage()`**: Read the compute-unit balance and the live burn rate.
- **`usage_safe()`**: Read the balance without aborting the run when the meter is unreachable.
- **`sessions()`**: List the sessions the account still holds.
- **`session_status(session, live)`**: Read one session; ``live`` probes the real hardware on the VM.
- **`stop_session(session)`**: Release a runtime and verify the server let it go.
- **`stop_safe(session)`**: Release a runtime without masking the failure that triggered the release.
- **`new_session(session, gpu, tpu, high_mem)`**: Provision a runtime; it meters credits until it is released.
- **`push_file(local, remote, session)`**: Upload one local file to the runtime.
- **`pull_file(remote, local, session)`**: Download one remote file to the local path.
- **`exec_shell(session, command, timeout)`**: Run a shell command on the runtime and return its stdout.
- **`job_start(session, name, command, cwd)`**: Launch the training as a background job that outlives the cell.
- **`job_status(session, name)`**: Read a job's state without its log (the log is a separate call).
- **`job_logs(session, name, lines)`**: Return the last lines of a job's log.
- **`job_stop(session, name)`**: Kill a background job that overran its deadline.

## `kalibrium.remote.guards`

Entrypoint planning, dataset resolution, and confidentiality guards.

*Source:* `src/kalibrium/remote/guards.py` (197 lines)

### Classes

#### `class EntryPlan` — What to run, where its config lives, and how to invoke it remotely.

- `remote_script()`: The script path as seen from the remote project root.

### Functions

- **`plan_entry(root, entry, experiment, config)`**: Resolve a script path or an experiment folder into a run plan.
- **`parse_dataset_args(value)`**: Parse ``train=synth@v1,valid=synth@v2`` into a role -> ref mapping.
- **`config_dataset_refs(config)`**: Read the ``data.<role>`` dataset references of a resolved config.
- **`resolve_versions(store, refs)`**: Resolve every dataset ref against the store, with a precise next command.
- **`guard_datasets(root, versions, confirm, next_command)`**: Refuse to send client-facing data to Google unless the caller asserts otherwise.

## `kalibrium.remote.bundle`

Wheel building, SQLite snapshotting, and tar bundle assembly.

*Source:* `src/kalibrium/remote/bundle.py` (279 lines)

### Classes

#### `class Bundle` — A built remote bundle, ready to be pushed.

### Functions

- **`tool_dir()`**: Return the source folder of ``kalibrium`` (the wheel must be built there).
- **`build_wheel(out_dir)`**: Build the ``kalibrium`` wheel with ``uv build`` and return it.
- **`build_requirements(root)`**: Merge the project and the wheel's own runtime dependencies, deduplicated.
- **`snapshot_sqlite(source, target)`**: Copy a live SQLite store through the backup API (WAL included).
- **`build_bundle(store, plan, versions, workspace)`**: Assemble the project payload, the datasets, the store and the wheel.

## `kalibrium.remote.transfer`

Idempotent run export/import between SQLite stores.

*Source:* `src/kalibrium/remote/transfer.py` (442 lines)

### Functions

- **`export_run(store, run_ref, out)`**: Write one run as a portable bundle (row, metrics, refs, checkpoints, artifacts).
- **`import_run(store, bundle)`**: Merge a run bundle into this store, idempotently, after verifying digests.

## `kalibrium.remote.runner`

Remote state tracking, job polling, execution orchestration, and CLI entrypoint.

*Source:* `src/kalibrium/remote/runner.py` (672 lines)

### Classes

#### `class RunOptions` — Options of ``kalibrium colab run``.

### Functions

- **`write_state(root, payload)`**: Record a remote session so a detached run can be found again.
- **`read_states(root)`**: Read every recorded remote session.
- **`find_state(root, ref)`**: Find a remote session by session name, job name or imported run id.
- **`latest_remote_run(session, project, experiment)`**: Read the run the job just wrote, from the remote store.
- **`wait_for_job(session, job, timeout)`**: Poll the job until it ends; a stalled job is killed, never waited out.
- **`remote_run(store, options)`**: Push the project, run it on Colab, pull the run back and merge it locally.
- **`render_datasets_arg(refs)`**: Render dataset refs back into the exact ``--datasets`` argument.
- **`status(store, ref, live)`**: Report a local run and the state of the Colab runtime that produced it.
- **`logs(store, ref, follow, lines)`**: Read a run's remote log; ``follow`` streams until the job ends.
- **`pull(store, ref, keep)`**: Collect a detached run: wait, export on the runtime, pull, import, release.
- **`stop(store, session)`**: Release a runtime by session name, and say whether the server let it go.
- **`latest_run_payload(store, experiment)`**: Return the newest run of one experiment, whatever its status.

## `kalibrium.scaffold`

Project scaffolding: canonical layout, study files and starter source.

*Source:* `src/kalibrium/scaffold.py` (137 lines)

### Functions

- **`init_project(path, name, datasets, task)`**: Create the canonical kalibrium project layout.

