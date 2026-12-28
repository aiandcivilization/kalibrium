"""Idempotent run export/import between SQLite stores."""

from __future__ import annotations

from kalibrium.remote.bundle import _copy_tree, _read_tar_member, _write_tar
from kalibrium.remote.errors import *  # noqa: F403


# ---------------------------------------------------------------------------
# run bundle: export
# ---------------------------------------------------------------------------
def export_run(
    store: Store, run_ref: str, out: str | Path | None = None
) -> dict[str, Any]:
    """Write one run as a portable bundle (row, metrics, refs, checkpoints, artifacts)."""
    run = store.get_run(run_ref)
    root = store.root
    target = (
        Path(out)
        if out
        else layout.exports_dir(root, run.experiment) / f"{run.id}.tar.gz"
    )
    if not target.is_absolute():
        target = root / target
    target.parent.mkdir(parents=True, exist_ok=True)

    run_dir = root / run.run_dir if run.run_dir else None
    if run_dir is not None and not run_dir.is_dir():
        run_dir = None

    payload: dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "format_version": BUNDLE_VERSION,
        "exported_at": now_iso(),
        "project": {"name": root.name, "root": str(root)},
        "run": {
            "id": run.id,
            "name": run.name,
            "experiment": run.experiment,
            "kind": str(run.kind),
            "status": str(run.status),
            "started_at": run.started_at.isoformat(),
            "ended_at": run.ended_at.isoformat() if run.ended_at else None,
            "git_sha": run.git_sha,
            "git_dirty": run.git_dirty,
            "argv": run.argv,
            "host": run.host,
            "seed": run.seed,
            "notes": run.notes,
            "parent_checkpoint_id": run.parent_checkpoint_id,
            "run_dir": _rel(root, run_dir) if run_dir else run.run_dir,
        },
        "config": None,
        "datasets": {
            role: {
                "name": version.dataset_name,
                "version": version.version,
                "digest": version.digest,
                "file_sha256": version.file_sha256,
                "n_rows": version.n_rows,
                "n_cols": version.n_cols,
                "path": version.path,
            }
            for role, version in run.datasets.items()
        },
        "params": run.params,
        "metrics": store.all_metrics(run.id),
        "tags": dict(run.tags),
        "checkpoints": [],
        "artifacts": store.artifact_rows(run.id),
    }
    if run.config is not None:
        payload["config"] = {
            "name": run.config.name,
            "version": run.config.version,
            "sha256": run.config.sha256,
            "yaml": run.config.yaml_text,
            "source_path": run.config.source_path,
            "message": run.config.message,
        }

    staging = Path(tempfile.mkdtemp(prefix="ml-export-"))
    try:
        if run_dir is not None:
            _copy_tree(run_dir, staging / "runs" / run_dir.name)
        for checkpoint in run.checkpoints:
            folder = root / checkpoint.path
            if not folder.is_dir():
                continue
            _copy_tree(folder, staging / "checkpoints" / folder.name)
            payload["checkpoints"].append(
                {
                    "id": checkpoint.id,
                    "folder": folder.name,
                    "path": checkpoint.path,
                    "step": checkpoint.step,
                    "monitor": checkpoint.monitor,
                    "score": checkpoint.score,
                    "sha256": checkpoint.sha256,
                    "aliases": list(checkpoint.aliases),
                }
            )
        (staging / "manifest.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        _write_tar(staging, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    archive_bytes = target.stat().st_size
    return {
        "status": "ok",
        "bundle": str(target),
        "bytes": archive_bytes,
        "size": _human_bytes(archive_bytes),
        "sha256": file_sha256(target),
        "run": {
            "id": run.id,
            "experiment": run.experiment,
            "status": str(run.status),
            "metrics": len(run.metrics),
            "metric_points": len(payload["metrics"]),
            "checkpoints": len(payload["checkpoints"]),
        },
        "datasets": {
            role: f"{version.dataset_name}@v{version.version}#{version.digest}"
            for role, version in run.datasets.items()
        },
        "config": None if run.config is None else run.config.ref,
        "artifacts": len(payload["artifacts"]),
        "next": f"kalibrium run import {target}",
    }


# ---------------------------------------------------------------------------
# run bundle: import
# ---------------------------------------------------------------------------
def _unique_directory(parent: Path, stem: str) -> Path:
    """Return ``parent/stem`` or the first free ``stem_N``; never reuse a folder."""
    counter = 1
    while True:
        candidate = parent / (stem if counter == 1 else f"{stem}_{counter}")
        if not candidate.exists():
            return candidate
        counter += 1


def _link_alias(root: Path, alias: str, target: Path) -> None:
    """Point ``experiments/<experiment>/checkpoints/<best|last>`` at a folder."""
    experiment, _, kind = alias.partition(":")
    if kind not in {"last", "best"}:
        return
    link = layout.checkpoints_dir(root, experiment) / kind
    if link.is_symlink() or link.is_file():
        link.unlink()
    elif link.is_dir():
        shutil.rmtree(link)
    try:
        link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=True)
    except OSError:
        shutil.copytree(target, link)


def _verify_datasets(
    store: Store, exported: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Check every exported dataset digest exists locally; report the missing ones."""
    matched: dict[str, Any] = {}
    missing: list[str] = []
    for role, item in exported.items():
        name = str(item["name"])
        digest = str(item["digest"])
        try:
            dataset = store.get_dataset(name)
        except KeyError:
            missing.append(f"{role}={name}@{digest} (dataset {name!r} absent)")
            continue
        version = store.find_dataset_version_by_digest(dataset.id, digest)
        if version is None:
            missing.append(f"{role}={name}@{digest} (digest absent locally)")
            continue
        matched[role] = version
    if missing:
        raise RemoteError(
            "the bundle references dataset versions this project does not hold: "
            + "; ".join(missing),
            origin="db",
            next_command="kalibrium data add <name> <file>  # then retry the import",
        )
    return matched


def _import_artifact(
    store: Store,
    run_id: str,
    artifact: dict[str, Any],
    remote_run_dir: str | None,
    local_run_dir: str | None,
) -> str:
    """Register one artifact, remapping its path; return ``imported``/``present``/``missing``."""
    path = str(artifact.get("path") or "")
    if not path:
        return "missing"
    candidate = path
    if (
        remote_run_dir
        and local_run_dir
        and path.startswith(remote_run_dir.rstrip("/") + "/")
    ):
        candidate = local_run_dir.rstrip("/") + path[len(remote_run_dir.rstrip("/")) :]
    if not store.abs(candidate).exists():
        name = Path(path).name
        if local_run_dir and (store.abs(local_run_dir) / name).exists():
            candidate = f"{local_run_dir.rstrip('/')}/{name}"
        else:
            return "missing"
    existing = {row["path"] for row in store.artifact_rows(run_id)}
    if candidate in existing:
        return "present"
    store.add_artifact(
        run_id,
        str(artifact.get("kind") or "artifact"),
        candidate,
        artifact.get("sha256"),
    )
    return "imported"


def import_run(store: Store, bundle: str | Path) -> dict[str, Any]:
    """Merge a run bundle into this store, idempotently, after verifying digests."""
    archive = Path(bundle)
    if not archive.is_absolute():
        archive = store.root / archive
    if not archive.is_file():
        raise RemoteError(
            f"bundle not found: {archive}",
            origin="io",
            next_command="kalibrium run list",
        )
    try:
        payload = json.loads(_read_tar_member(archive, "manifest.json").decode("utf-8"))
    except (KeyError, ValueError) as exc:
        raise RemoteError(
            f"{archive.name} is not an kalibrium run bundle: {exc}",
            origin="io",
            next_command="kalibrium run export --help",
        ) from exc
    if payload.get("format") != BUNDLE_FORMAT:
        raise RemoteError(
            f"{archive.name} declares format {payload.get('format')!r}, expected {BUNDLE_FORMAT!r}",
            origin="io",
            next_command="kalibrium run export --help",
        )

    row = payload["run"]
    datasets = _verify_datasets(store, payload.get("datasets") or {})
    root = store.root
    created_run = not store.run_exists(str(row["id"]))

    config_id = None
    config_created = False
    config = payload.get("config")
    if isinstance(config, dict) and config.get("yaml"):
        version, config_created = store.insert_config(
            str(config.get("name") or "imported"),
            str(config["sha256"]),
            str(config["yaml"]),
            None,
            config.get("message"),
        )
        config_id = version.id

    staging = Path(tempfile.mkdtemp(prefix="ml-import-"))
    copied_run_dir: str | None = None
    checkpoint_targets: list[dict[str, Any]] = []
    try:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(staging, filter="data")
        if created_run:
            source = staging / "runs"
            if source.is_dir():
                for folder in sorted(source.iterdir()):
                    target = _unique_directory(
                        layout.results_dir(root, str(row["experiment"])), folder.name
                    )
                    shutil.copytree(folder, target)
                    copied_run_dir = _rel(root, target)
            for recorded in payload.get("checkpoints") or []:
                source = staging / "checkpoints" / str(recorded["folder"])
                if not source.is_dir():
                    continue
                existing = None
                for checkpoint in store.list_checkpoints(row["experiment"]):
                    if checkpoint.run_id == row[
                        "id"
                    ] and checkpoint.sha256 == recorded.get("sha256"):
                        existing = checkpoint
                        break
                if existing is not None:
                    checkpoint_targets.append(
                        {"recorded": recorded, "path": existing.path, "id": existing.id}
                    )
                    continue
                target = _unique_directory(
                    layout.checkpoints_dir(root, str(row["experiment"])), source.name
                )
                shutil.copytree(source, target)
                checkpoint_targets.append(
                    {"recorded": recorded, "path": _rel(root, target), "id": None}
                )
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    if created_run:
        store.insert_run(
            {
                "id": str(row["id"]),
                "name": str(row["name"]),
                "experiment": str(row["experiment"]),
                "kind": str(row.get("kind") or "train"),
                "started_at": str(row["started_at"]),
                "config_id": config_id,
                "parent_checkpoint_id": None,
                "git_sha": row.get("git_sha"),
                "git_dirty": None
                if row.get("git_dirty") is None
                else int(bool(row["git_dirty"])),
                "argv": row.get("argv"),
                "host": row.get("host"),
                "seed": row.get("seed"),
                "run_dir": copied_run_dir or row.get("run_dir"),
                "notes": row.get("notes"),
            }
        )
        store.set_run_status(
            str(row["id"]), str(row.get("status") or "finished"), row.get("ended_at")
        )

    for role, version in datasets.items():
        store.link_dataset(str(row["id"]), role, version.id)
    if payload.get("params"):
        store.log_params(
            str(row["id"]), {str(k): str(v) for k, v in payload["params"].items()}
        )
    if payload.get("metrics"):
        store.log_metrics(
            str(row["id"]),
            [
                MetricValue(
                    key=str(item["key"]),
                    value=None if item.get("value") is None else float(item["value"]),
                    split=str(item.get("split") or ""),
                    group=str(item.get("grp") or ""),
                    step=int(item.get("step") or 0),
                )
                for item in payload["metrics"]
            ],
        )
    for key, value in (payload.get("tags") or {}).items():
        store.set_tag(str(row["id"]), str(key), str(value))
    if row.get("parent_checkpoint_id") is not None:
        # A checkpoint id is a local row id: keep the lineage as a tag instead
        # of a foreign key that would point at an unrelated local checkpoint.
        store.set_tag(
            str(row["id"]),
            "imported_parent_checkpoint_id",
            str(row["parent_checkpoint_id"]),
        )

    aliases_set: list[str] = []
    aliases_skipped: list[str] = []
    for item in checkpoint_targets:
        recorded = item["recorded"]
        checkpoint_id = item["id"]
        if checkpoint_id is None:
            checkpoint_id = store.add_checkpoint(
                str(row["id"]),
                str(item["path"]),
                recorded.get("step"),
                recorded.get("monitor"),
                recorded.get("score"),
                recorded.get("sha256"),
            )
        for alias in recorded.get("aliases") or []:
            try:
                current = store.resolve_checkpoint(str(alias))
            except KeyError:
                current = None
            if current is not None and current.id != checkpoint_id:
                aliases_skipped.append(f"{alias} (kept on checkpoint {current.id})")
                continue
            store.set_alias(str(alias), int(checkpoint_id))
            aliases_set.append(str(alias))
            _link_alias(root, str(alias), root / str(item["path"]))

    artifacts: dict[str, int] = {"imported": 0, "present": 0, "missing": 0}
    for artifact in payload.get("artifacts") or []:
        outcome = _import_artifact(
            store, str(row["id"]), artifact, row.get("run_dir"), copied_run_dir
        )
        artifacts[outcome] += 1

    detail = store.get_run(str(row["id"]))
    return {
        "status": "ok",
        "bundle": str(archive),
        "bytes": archive.stat().st_size,
        "sha256": file_sha256(archive),
        "run": {
            "id": detail.id,
            "name": detail.name,
            "experiment": detail.experiment,
            "status": str(detail.status),
            "created": created_run,
            "metrics": len(detail.metrics),
            "metric_points": len(payload.get("metrics") or []),
            "checkpoints": len(detail.checkpoints),
            "run_dir": detail.run_dir,
        },
        "config": None
        if detail.config is None
        else {"ref": detail.config.ref, "created": config_created},
        "datasets": {
            role: f"{version.dataset_name}@v{version.version}#{version.digest}"
            for role, version in datasets.items()
        },
        "checkpoints": [
            {
                "id": checkpoint.id,
                "path": checkpoint.path,
                "aliases": checkpoint.aliases,
            }
            for checkpoint in detail.checkpoints
        ],
        "aliases_set": aliases_set,
        "aliases_skipped": aliases_skipped,
        "artifacts_imported": artifacts["imported"],
        "artifacts_present": artifacts["present"],
        "artifacts_missing": artifacts["missing"],
        "next": f"kalibrium run show {detail.id}",
    }
