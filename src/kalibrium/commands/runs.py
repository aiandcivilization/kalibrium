"""Run and checkpoint lifecycle commands (incl. remote Colab execution)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from kalibrium.commands.shared import (
    _emit,
    _fail,
    _metric_lower_is_better,
    _remote_call,
    _split_list,
    _store,
    _table,
)
from kalibrium.tracking import Tracker

run_app = typer.Typer(
    help="Runs: log, list, show, compare, report (TOON), export, import.",
    no_args_is_help=True,
)
ckpt_app = typer.Typer(
    help="Checkpoints: list, show, alias, import.", no_args_is_help=True
)


def _parse_kv_pairs(
    items: list[str] | None, *, flag: str, next_command: str
) -> dict[str, str]:
    """Parse repeatable ``key=value`` options at the CLI boundary."""
    parsed: dict[str, str] = {}
    for item in items or ():
        if "=" not in item:
            _fail(
                f"expected KEY=VALUE for {flag}, got {item!r}",
                next_command=next_command,
            )
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            _fail(
                f"empty key in {flag} {item!r}",
                next_command=next_command,
            )
        parsed[key] = value
    return parsed


@run_app.command("log")
def run_log(
    name: str = typer.Option(..., "--name", "-n", help="Run name"),
    experiment: str = typer.Option(..., "--experiment", "-e", help="Experiment name"),
    kind: str = typer.Option(
        "train", "--kind", help="train | evaluate | benchmark | inference"
    ),
    config: str = typer.Option(None, "--config", help="YAML config path or ref"),
    dataset: list[str] = typer.Option(
        None,
        "--dataset",
        "-d",
        help="Dataset ref or role=ref (repeatable; bare ref binds to train)",
    ),
    param: list[str] = typer.Option(
        None, "--param", "-p", help="Hyperparameter key=value (repeatable)"
    ),
    metric: list[str] = typer.Option(
        None, "--metric", "-m", help="Metric [split/]key=value (repeatable)"
    ),
    split: str = typer.Option(
        "test", "--split", help="Default split for --metric when unqualified"
    ),
    seed: int = typer.Option(None, "--seed", help="Random seed"),
    status: str = typer.Option(
        "finished", "--status", help="finished | failed | running"
    ),
    notes: str = typer.Option(None, "--notes", help="Free-text note"),
    tag: list[str] = typer.Option(None, "--tag", help="Run tag key=value (repeatable)"),
) -> None:
    """Create and log a run directly from the CLI without inline Python over Tracker.

    Outputs: status,run_id,name,experiment,kind,run_status,run_dir,params,metrics_logged,datasets
    """
    if status not in {"finished", "failed", "running"}:
        _fail(
            f"unknown --status {status!r}; expected finished, failed or running",
            next_command="kalibrium run log --help",
        )
    datasets_map: dict[str, str] = {}
    for item in dataset or ():
        if "=" in item:
            role, ref = item.split("=", 1)
            role = role.strip()
            ref = ref.strip()
            if not role or not ref:
                _fail(
                    f"invalid --dataset {item!r}; expected role=ref or ref",
                    next_command="kalibrium run log --help",
                )
            datasets_map[role] = ref
        else:
            datasets_map["train"] = item.strip()

    params_map = _parse_kv_pairs(
        param, flag="--param", next_command="kalibrium run log --help"
    )
    tags_map = _parse_kv_pairs(tag, flag="--tag", next_command="kalibrium run log --help")
    raw_metrics = _parse_kv_pairs(
        metric, flag="--metric", next_command="kalibrium run log --help"
    )
    metrics_by_split: dict[str, dict[str, float]] = {}
    for raw_key, raw_val in raw_metrics.items():
        try:
            value = float(raw_val)
        except ValueError:
            _fail(
                f"metric {raw_key!r} must be numeric, got {raw_val!r}",
                next_command="kalibrium run log --help",
            )
        if "/" in raw_key:
            metric_split, metric_key = raw_key.split("/", 1)
            metric_split = metric_split.strip() or split
            metric_key = metric_key.strip()
        else:
            metric_split, metric_key = split, raw_key
        metrics_by_split.setdefault(metric_split, {})[metric_key] = value

    tracker = Tracker()
    try:
        handle = tracker.start_run(
            name=name,
            experiment=experiment,
            kind=kind,
            config=config,
            datasets=datasets_map or None,
            params=params_map or None,
            seed=seed,
            notes=notes,
        )
    except (ValueError, KeyError, FileNotFoundError) as exc:
        _fail(
            str(exc).strip("'\""),
            next_command="kalibrium run log --help",
        )

    for tag_key, tag_val in tags_map.items():
        handle.set_tag(tag_key, tag_val)
    logged_count = 0
    for metric_split, values in metrics_by_split.items():
        handle.log_metrics(values, split=metric_split)
        logged_count += len(values)
    if status != "running":
        handle.finish(status)

    _emit(
        {
            "status": "ok",
            "run_id": handle.id,
            "name": handle.name,
            "experiment": handle.experiment,
            "kind": handle.kind,
            "run_status": status,
            "run_dir": str(handle.dir),
            "params": params_map,
            "metrics_logged": logged_count,
            "datasets": datasets_map,
        }
    )


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------
@run_app.command("list")
def run_list(
    experiment: str = typer.Option(None, "--experiment", help="Filter by experiment"),
    kind: str = typer.Option(
        None, "--kind", help="train | evaluate | benchmark | inference"
    ),
    limit: int = typer.Option(25, "--limit", help="Maximum rows"),
) -> None:
    """List runs, newest first.

    Outputs: rows[]{id,name,experiment,kind,status,started_at,config,datasets,checkpoints}
    """
    store = _store()
    rows = store.list_runs(experiment=experiment, kind=kind, limit=limit)
    _table(
        [
            "id",
            "name",
            "experiment",
            "kind",
            "status",
            "started_at",
            "config",
            "datasets",
            "checkpoints",
        ],
        rows,
    )


@run_app.command("show")
def run_show(run: str = typer.Argument(..., help="Run id prefix or name")) -> None:
    """Full detail of one run: params, datasets, config, metrics, checkpoints.

    Outputs: run,config,params,datasets,metrics,checkpoints,tags
    """
    store = _store()
    try:
        detail = store.get_run(run)
    except KeyError as exc:
        _fail(str(exc).strip("'\""), next_command="kalibrium run list")
    _emit(
        {
            "run": {
                "id": detail.id,
                "name": detail.name,
                "experiment": detail.experiment,
                "kind": detail.kind,
                "status": detail.status,
                "started_at": detail.started_at,
                "ended_at": detail.ended_at,
                "seed": detail.seed,
                "run_dir": detail.run_dir,
                "git_sha": detail.git_sha,
                "git_dirty": detail.git_dirty,
                "host": detail.host,
                "notes": detail.notes,
            },
            "config": detail.config.ref if detail.config else None,
            "params": detail.params,
            "datasets": {
                role: version.ref for role, version in detail.datasets.items()
            },
            "metrics": [
                {
                    "key": metric.key,
                    "split": metric.split,
                    "group": metric.group,
                    "step": metric.step,
                    "value": metric.value,
                }
                for metric in detail.metrics
            ],
            "checkpoints": [
                {
                    "id": checkpoint.id,
                    "step": checkpoint.step,
                    "monitor": checkpoint.monitor,
                    "score": checkpoint.score,
                    "aliases": checkpoint.aliases,
                    "path": checkpoint.path,
                }
                for checkpoint in detail.checkpoints
            ],
            "tags": detail.tags,
        }
    )


@run_app.command("compare")
def run_compare(
    runs: Annotated[list[str], typer.Argument(help="Two or more run refs")],
    metrics_keys: str = typer.Option(
        None, "--metrics", help="Metric keys, comma separated: `loss` or `test/loss`"
    ),
    split: str = typer.Option(None, "--split", help="Split filter"),
    bootstrap: int = typer.Option(
        0, "--bootstrap", help="Bootstrap resamples for metric CIs (0 = off)"
    ),
    ci_level: float = typer.Option(
        0.95, "--ci-level", help="Confidence level of the bootstrap interval"
    ),
    seed: int = typer.Option(42, "--seed", help="Bootstrap seed"),
) -> None:
    """Compare several runs on chosen metrics.

    With --bootstrap N, add a percentile CI to every confusion-based metric
    whose run has a saved confusion.csv (accuracy, balanced_accuracy,
    precision/recall/f1 macro, f1_weighted, cohen_kappa). The point value stays
    the one stored in the run; only lo/hi are resampled.

    Outputs: rows[]{run,name,experiment,metric,split,value,lo,hi},best,ci
    """
    if len(runs) < 2:
        _fail("run compare needs at least two runs", next_command="kalibrium run list")
    if bootstrap < 0:
        _fail("--bootstrap must be >= 0", next_command="kalibrium run compare --help")
    if not 0 < ci_level < 1:
        _fail("--ci-level must be in (0, 1)", next_command="kalibrium run compare --help")
    store = _store()
    details = []
    for ref in runs:
        try:
            details.append(store.get_run(ref))
        except KeyError as exc:
            _fail(str(exc).strip("'\""), next_command="kalibrium run list")

    wanted_tokens = _split_list(metrics_keys)
    # Accept both ``loss`` (combined with --split) and ``test/loss`` (the
    # split-qualified key that ``plot checkpoint-benchmark`` and ``ckpt show``
    # display), so the same key works everywhere.
    wanted_keys: set[str] = set()
    wanted_splits: set[str] = set()
    for token in wanted_tokens:
        head, separator, tail = token.partition("/")
        if separator and head and tail:
            wanted_splits.add(head)
            wanted_keys.add(tail)
        else:
            wanted_keys.add(token)

    rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    best: dict[str, dict[str, Any]] = {}
    for detail in details:
        for metric in detail.metrics:
            if metric.group:
                continue
            if wanted_keys and metric.key not in wanted_keys:
                continue
            if split is not None and metric.split != split:
                continue
            if wanted_splits and metric.split not in wanted_splits:
                continue
            row = {
                "run": detail.id[:8],
                "name": detail.name,
                "experiment": detail.experiment,
                "metric": metric.key,
                "split": metric.split,
                "value": metric.value,
            }
            rows.append(row)
            if bootstrap and detail.run_dir:
                from kalibrium import bootstrap_stats

                if metric.key in bootstrap_stats.SUPPORTED_METRICS:
                    confusion = bootstrap_stats.confusion_from_split(
                        store.abs(detail.run_dir), metric.split
                    )
                    if confusion is not None:
                        interval = bootstrap_stats.bootstrap_ci(
                            *confusion,
                            metric.key,
                            n_boot=bootstrap,
                            level=ci_level,
                            seed=seed,
                        )
                        if interval is not None:
                            row.update(
                                lo=interval["lo"],
                                hi=interval["hi"],
                                ci_level=interval["level"],
                                n_boot=interval["n_boot"],
                            )
                            ci_rows.append(
                                {
                                    "run": detail.id[:8],
                                    **interval,
                                    "metric": metric.key,
                                    "split": metric.split,
                                }
                            )
            if metric.value is None:
                continue
            lower = _metric_lower_is_better(metric.key)
            current = best.get(metric.key)
            if current is None or (
                metric.value < current["value"]
                if lower
                else metric.value > current["value"]
            ):
                best[metric.key] = {
                    "run": detail.id[:8],
                    "name": detail.name,
                    "value": metric.value,
                    "lower_is_better": lower,
                }
    if not rows:
        _fail(
            f"no metric matched {wanted_tokens or 'the runs'}; try `kalibrium run show {runs[0]}`",
            next_command=f"kalibrium run show {runs[0]}",
        )
    payload: dict[str, Any] = {"rows": rows, "best": best}
    if bootstrap:
        verdicts: list[dict[str, Any]] = []
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for item in ci_rows:
            grouped.setdefault((item["metric"], item["split"]), []).append(item)
        for (metric_key, split_name), items in grouped.items():
            if len(items) < 2:
                continue
            lower = _metric_lower_is_better(metric_key)
            ranked = sorted(items, key=lambda item: item["value"], reverse=not lower)
            leader = ranked[0]
            for other in ranked[1:]:
                overlap = not (leader["hi"] < other["lo"] or other["hi"] < leader["lo"])
                verdicts.append(
                    {
                        "metric": metric_key,
                        "split": split_name,
                        "best": leader["run"],
                        "other": other["run"],
                        "delta": leader["value"] - other["value"],
                        "intervals_overlap": overlap,
                        "verdict": "overlapping" if overlap else "separated",
                    }
                )
        payload["ci"] = {
            "enabled": True,
            "level": ci_level,
            "n_boot": bootstrap,
            "seed": seed,
            "intervals": ci_rows,
            "verdicts": verdicts,
            "note": "intervals need a saved confusion.csv for each run and split",
        }
    _emit(payload)


@run_app.command("report")
def run_report(
    run: Annotated[str, typer.Argument(help="Run id prefix, name or path fragment")],
    split: str = typer.Option(
        None, "--split", help="train | valid | test (default: the whole run)"
    ),
    build: bool = typer.Option(
        False,
        "--build",
        help="Rebuild the TOON report from the store and the run tables",
    ),
) -> None:
    """Print the TOON report an agent reads instead of the figures.

    Every run writes ``results/<run>/toon/run.toon`` with every split, and
    ``toon/<split>.toon`` with one split.  The payload carries the metrics, the
    confusion rows (true, pred, count, row share, column share), the per-class
    precision/recall/F1, the calibration block and the reliability bins.

    Outputs: TOON text (run.toon or <split>.toon)
    """
    store = _store()
    try:
        run_id = store.resolve_run_id(run)
        detail = store.get_run(run_id)
    except KeyError as exc:
        _fail(str(exc).strip("'\""), next_command="kalibrium run list")
    if not detail.run_dir:
        _fail(
            f"run {run_id[:8]} has no results folder",
            next_command=f"kalibrium run show {run_id[:8]}",
        )
    toon_dir = store.abs(detail.run_dir) / "toon"
    target = toon_dir / (f"{split}.toon" if split else "run.toon")
    if build or not target.is_file():
        from kalibrium import evaluation

        try:
            target = evaluation.build_run_toon(store, run_id)
        except (ValueError, OSError) as exc:
            _fail(str(exc), next_command=f"kalibrium run show {run_id[:8]}")
        if split:
            target = toon_dir / f"{split}.toon"
    if not target.is_file():
        _fail(
            f"no TOON report at {target}; the run logged no evaluation",
            next_command=f"kalibrium run show {run_id[:8]}",
        )
    sys.stdout.write(target.read_text(encoding="utf-8"))


@run_app.command("export")
def run_export(
    run: Annotated[str, typer.Argument(help="Run id prefix or name")],
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Bundle path (default runs/exports/<id>.tar.gz)"),
    ] = None,
) -> None:
    """Export one run as a portable bundle.

    The bundle holds the run row, its params, its full metric history, the
    dataset refs with their digests, the config version, the checkpoint folders
    with their aliases and the artifacts. Datasets travel as references only:
    the importer verifies each digest against its own store.

    Outputs: status,bundle,bytes,size,sha256,run,datasets,config,artifacts,next
    """
    from kalibrium import remote_colab

    store = _store()
    payload = _remote_call(remote_colab.export_run, store, run, out)
    _emit(payload)


@run_app.command("import")
def run_import(
    bundle: Annotated[
        Path, typer.Argument(help="Bundle written by `kalibrium run export`")
    ],
) -> None:
    """Merge a run bundle into this project store.

    Idempotent: importing the same bundle twice changes nothing. Refuses when a
    dataset digest of the bundle is absent locally, and remaps the run and
    checkpoint folders into this project.

    Outputs: status,bundle,bytes,sha256,run,config,datasets,checkpoints,aliases_set,aliases_skipped,artifacts_imported,artifacts_present,artifacts_missing,next
    """
    from kalibrium import remote_colab

    store = _store()
    payload = _remote_call(remote_colab.import_run, store, bundle)
    _emit(payload)


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------
@ckpt_app.command("list")
def ckpt_list(
    experiment: str = typer.Option(None, "--experiment", help="Filter by experiment"),
) -> None:
    """List checkpoints.

    Outputs: rows[]{id,experiment,run_id,step,monitor,score,aliases,path,created_at}
    """
    store = _store()
    rows = [
        {
            "id": row["id"],
            "experiment": row["experiment"],
            "run_id": row["run_id"][:8],
            "step": row["step"],
            "monitor": row["monitor"],
            "score": row["score"],
            "aliases": row["aliases"],
            "path": row["path"],
            "created_at": row["created_at"],
        }
        for row in store.checkpoint_rows(experiment)
    ]
    _table(
        [
            "id",
            "experiment",
            "run_id",
            "step",
            "monitor",
            "score",
            "aliases",
            "path",
            "created_at",
        ],
        rows,
    )


@ckpt_app.command("show")
def ckpt_show(
    ref: str = typer.Argument(..., help="Alias, id, run prefix or path"),
) -> None:
    """Detail of one checkpoint: folder, files, metrics, aliases, run.

    Outputs: checkpoint,run,folder,files,metrics
    """
    store = _store()
    try:
        checkpoint = store.resolve_checkpoint(ref)
        run = store.get_run(checkpoint.run_id)
    except KeyError as exc:
        _fail(str(exc).strip("'\""), next_command="kalibrium ckpt list")
    folder = store.abs(checkpoint.path)
    files = []
    if folder.is_dir():
        for item in sorted(path for path in folder.rglob("*") if path.is_file()):
            files.append(
                {
                    "name": item.relative_to(folder).as_posix(),
                    "bytes": item.stat().st_size,
                }
            )
    metrics_payload: Any = None
    metrics_file = folder / "metrics.json"
    if metrics_file.exists():
        import json

        try:
            metrics_payload = json.loads(metrics_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            metrics_payload = None
    _emit(
        {
            "checkpoint": {
                "id": checkpoint.id,
                "run_id": checkpoint.run_id,
                "step": checkpoint.step,
                "monitor": checkpoint.monitor,
                "score": checkpoint.score,
                "sha256": checkpoint.sha256,
                "aliases": checkpoint.aliases,
                "created_at": checkpoint.created_at,
            },
            "run": {
                "id": run.id,
                "name": run.name,
                "experiment": run.experiment,
                "kind": run.kind,
                "status": run.status,
                "datasets": {
                    role: version.ref for role, version in run.datasets.items()
                },
            },
            "folder": str(folder),
            "files": files,
            "metrics": metrics_payload,
        }
    )


@ckpt_app.command("alias")
def ckpt_alias(
    name: Annotated[str, typer.Argument(help="Alias name, e.g. prod")],
    checkpoint_ref: Annotated[str, typer.Argument(help="Checkpoint ref to point at")],
) -> None:
    """Point an alias name at a checkpoint.

    Outputs: alias,checkpoint_id,run_id,score,path
    """
    store = _store()
    try:
        checkpoint = store.resolve_checkpoint(checkpoint_ref)
    except KeyError as exc:
        _fail(str(exc).strip("'\""), next_command="kalibrium ckpt list")
    store.set_alias(name, checkpoint.id)
    _emit(
        {
            "status": "ok",
            "alias": name,
            "checkpoint_id": checkpoint.id,
            "run_id": checkpoint.run_id,
            "score": checkpoint.score,
            "path": str(store.abs(checkpoint.path)),
            "command": f"kalibrium ckpt show {name}",
        }
    )


@ckpt_app.command("import")
def ckpt_import(
    path: Annotated[Path, typer.Argument(help="Existing legacy checkpoint folder")],
    experiment: str = typer.Option(
        ..., "--experiment", help="Experiment to attach it to"
    ),
    alias: str = typer.Option(None, "--alias", help="Alias to create"),
    config: Annotated[
        Path | None, typer.Option("--config", help="Config used by the legacy run")
    ] = None,
) -> None:
    """Register an existing checkpoint folder as a finished run.

    Missing ``config.yaml``, ``run.yaml`` and ``metrics.json`` are created;
    existing files are never overwritten.

    Outputs: checkpoint_id,run_id,experiment,path,aliases,sha256,created_files
    """
    tracker = Tracker()
    folder = Path(path)
    if not folder.is_absolute() and not folder.exists():
        folder = tracker.root / folder
    if folder.is_dir():
        existing = tracker.store.checkpoint_by_path(tracker.store.rel(folder.resolve()))
        if existing is not None:
            _emit(
                {
                    "status": "unchanged",
                    "checkpoint_id": existing.id,
                    "run_id": existing.run_id,
                    "experiment": experiment,
                    "path": str(tracker.store.abs(existing.path)),
                    "aliases": existing.aliases,
                    "sha256": existing.sha256,
                    "created_files": [],
                    "command": f"kalibrium ckpt show {existing.id}",
                }
            )
            return
    before = {item.name for item in folder.iterdir()} if folder.is_dir() else set()
    try:
        checkpoint = tracker.import_checkpoint(
            folder, experiment, alias=alias, config_path=config
        )
    except (FileNotFoundError, ValueError) as exc:
        _fail(str(exc), origin="io", next_command="kalibrium ckpt import --help")
    after = {item.name for item in folder.iterdir()}
    _emit(
        {
            "status": "ok",
            "checkpoint_id": checkpoint.id,
            "run_id": checkpoint.run_id,
            "experiment": experiment,
            "path": str(tracker.store.abs(checkpoint.path)),
            "aliases": checkpoint.aliases,
            "sha256": checkpoint.sha256,
            "created_files": sorted(after - before),
            "command": f"kalibrium ckpt show {checkpoint.id}",
        }
    )
