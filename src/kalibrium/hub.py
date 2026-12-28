"""Hugging Face Hub export and import for an kalibrium project.

This module is the library half of ``kalibrium hub``. It never prints: every
function returns a plain dict that the Typer layer renders as TOON. The
``huggingface_hub`` package is an optional extra, imported lazily so the rest of
``kalibrium`` keeps working when the extra is not installed.

Two confidentiality rules drive the push commands:

* a dataset or a checkpoint is pushed to a PRIVATE repository only;
* when the project path looks client-facing (``etudes``, ``flux``) or the
  dataset carries free-text columns, the caller must pass
  ``--confirm-no-client-data`` explicitly.

Pushed versions keep their content address in the file name
(``vNNN_YYYYMMDD_<digest8>``), and every push writes an artifact row whose path
is the absolute commit URL, so the store keeps the lineage of what left the
machine.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from kalibrium import datasets, layout
from kalibrium.checkpoint_publication import (
    MANIFEST_NAME as _MANIFEST,
)
from kalibrium.checkpoint_publication import (
    CheckpointPublication,
    CheckpointPublicationError,
)
from kalibrium.hashing import dataset_digest, file_sha256
from kalibrium.tracking import Tracker

if TYPE_CHECKING:
    from kalibrium.ontology import DatasetVersion, Run
    from kalibrium.store import Store

ENABLE_EXTRA = "cd ~/.god-tier-cli/tools/kalibrium && uv sync --extra hub"
# A missing Hub token is a LOCAL config problem. These are the steps that
# actually work, in order. `vault-cli run` only INJECTS an existing binding; it
# never creates one, so it must not be suggested when no binding exists.
TOKEN_BIND_COMMAND = "vault-cli bind set kalibrium HF_TOKEN services/huggingface/token"
TOKEN_RUN_COMMAND = "vault-cli run --tool kalibrium -- kalibrium hub whoami"
TOKEN_LOGIN_COMMAND = "hf auth login"
TOKEN_EXPORT_COMMAND = "export HF_TOKEN=...  # one shell only"
TOKEN_SETUP_HINT = (
    f"if the token is already in the vault: `{TOKEN_BIND_COMMAND}` then "
    f"`{TOKEN_RUN_COMMAND}`; otherwise `{TOKEN_LOGIN_COMMAND}` "
    "(writes ~/.cache/huggingface/token) "
    f"or `{TOKEN_EXPORT_COMMAND}`"
)
SENSITIVE_PATH_TOKENS = ("etudes", "flux")
TEXT_DTYPES = {"object", "string", "str", "text"}

_DATASET_FILE = re.compile(
    r"^data/(?P<name>[^/]+)/v(?P<version>\d{3})_(?P<date>\d{8})_(?P<digest>[0-9a-f]{8})\.parquet$"
)
_CHECKPOINT_STAMP = re.compile(r"^(?P<stamp>\d{8}-\d{6})_")


class HubUnavailableError(RuntimeError):
    """Raised when the optional ``huggingface_hub`` extra is not installed."""


class GuardRefusedError(RuntimeError):
    """Raised when the confidentiality guard refuses a push."""

    def __init__(self, reason: str, next_command: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.next_command = next_command


class HubError(RuntimeError):
    """Raised when the Hub API or a local precondition fails."""

    def __init__(self, message: str, next_command: str = "kalibrium hub probe") -> None:
        super().__init__(message)
        self.message = message
        self.next_command = next_command


# ---------------------------------------------------------------------------
# lazy dependency
# ---------------------------------------------------------------------------
def _hub() -> Any:
    """Import ``huggingface_hub`` lazily, with the exact re-enable command."""
    import os

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    try:
        import huggingface_hub
    except ImportError as exc:  # pragma: no cover - exercised by the error path
        raise HubUnavailableError(
            "the `kalibrium hub` commands need the optional `hub` extra "
            f"(huggingface_hub); enable it with: {ENABLE_EXTRA}"
        ) from exc
    return huggingface_hub


def _api() -> Any:
    return _hub().HfApi()


def token_status() -> tuple[bool, str]:
    """Return ``(present, source)`` for the Hub token, never the value."""
    hub = _hub()
    try:
        token = hub.get_token()
    except Exception:
        token = None
    if not token:
        return False, "none"
    import os

    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True, "environment"
    return True, "token file"


def has_hf_token_binding() -> bool:
    """Return whether `kalibrium` has an HF_TOKEN vault binding, never any secret.

    Uses vault-cli's own binding lister (names only), not a hand-rolled read of
    its config. Any failure — binary absent, vault locked, timeout, unexpected
    output — means "not bound", so the hint falls back to the setup step that
    works without a binding. This runs only on the missing-token error path.
    """
    import subprocess

    from kalibrium import _toon as toon_query

    try:
        result = subprocess.run(
            ["vault-cli", "bind", "list"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if result.returncode != 0:
        return False
    try:
        document = toon_query.loads(result.stdout)
    except Exception:
        return False
    rows = document.get("rows", []) if isinstance(document, dict) else []
    return any(
        isinstance(row, dict)
        and str(row.get("tool", "")) == "kalibrium"
        and str(row.get("variable", "")) == "HF_TOKEN"
        for row in rows
    )


def token_setup() -> tuple[str, str]:
    """Return ``(hint, next_command)`` for a missing Hub token."""
    next_command = TOKEN_RUN_COMMAND if has_hf_token_binding() else TOKEN_BIND_COMMAND
    return TOKEN_SETUP_HINT, next_command


# ---------------------------------------------------------------------------
# identity and probe
# ---------------------------------------------------------------------------
def whoami() -> dict[str, Any]:
    """Return the authenticated account, never the token."""
    api = _api()
    info = api.whoami()
    orgs = info.get("orgs") or []
    return {
        "user": info.get("name"),
        "fullname": info.get("fullname"),
        "type": info.get("type"),
        "pro": bool(info.get("isPro")),
        "orgs": [org.get("name") for org in orgs if isinstance(org, dict)],
        "endpoint": api.endpoint,
    }


def probe() -> dict[str, Any]:
    """Check API reachability and token status; the error body is never sliced."""
    api = _api()
    present, source = token_status()
    payload: dict[str, Any] = {
        "endpoint": api.endpoint,
        "reachable": False,
        "authenticated": False,
        "token_present": present,
        "token_source": source,
        "user": None,
        "error": None,
        "error_type": None,
    }
    try:
        info = api.whoami()
        payload.update(reachable=True, authenticated=True, user=info.get("name"))
    except Exception as exc:
        from huggingface_hub.errors import HfHubHTTPError

        payload["reachable"] = isinstance(exc, HfHubHTTPError)
        payload["error"] = str(exc)
        payload["error_type"] = type(exc).__name__
    return payload


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-._").lower()
    return cleaned or "ml-project"


def _user(api: Any) -> str:
    name = api.whoami().get("name")
    if not name:
        hint, next_command = token_setup()
        raise HubError(f"the Hub token is anonymous; {hint}", next_command=next_command)
    return str(name)


def _repo_id(repo: str | None, default_name: str, user: str) -> str:
    value = (repo or "").strip().strip("/")
    if not value:
        value = default_name
    if "/" not in value:
        if not user:
            raise HubError(
                "cannot resolve the Hugging Face username; run `kalibrium hub whoami`"
            )
        value = f"{user}/{value}"
    return value


def _repo_url(repo_id: str, repo_type: str) -> str:
    prefix = "datasets/" if repo_type == "dataset" else ""
    return f"https://huggingface.co/{prefix}{repo_id}"


def _repo_info(api: Any, repo_id: str, repo_type: str) -> Any | None:
    from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

    try:
        return api.repo_info(repo_id, repo_type=repo_type)
    except RepositoryNotFoundError:
        return None
    except HfHubHTTPError as exc:
        if getattr(getattr(exc, "response", None), "status_code", None) == 404:
            return None
        raise


def _text_columns(version: DatasetVersion) -> list[str]:
    return [
        column.name
        for column in version.columns
        if str(column.dtype).lower() in TEXT_DTYPES
        or "str" in str(column.dtype).lower()
    ]


def _guard_push(
    *,
    api: Any,
    repo_id: str,
    repo_type: str,
    private: bool,
    confirm: bool,
    project_root: Path,
    text_columns: list[str],
    command: str,
) -> tuple[Any | None, list[str]]:
    next_command = f"kalibrium hub {command} ... --private --confirm-no-client-data"
    if not private:
        raise GuardRefusedError(
            "refusing to push to a public repository: datasets and checkpoints may "
            "contain client data, so the repository must be private",
            next_command,
        )
    info = _repo_info(api, repo_id, repo_type)
    if info is not None and not bool(getattr(info, "private", False)):
        raise GuardRefusedError(
            f"refusing to push: {repo_id} already exists and is public; make it "
            "private on huggingface.co before pushing",
            next_command,
        )
    reasons: list[str] = []
    lowered = str(project_root).lower()
    hits = [token for token in SENSITIVE_PATH_TOKENS if token in lowered]
    if hits:
        reasons.append(f"project path contains {hits}")
    if text_columns:
        reasons.append(f"dataset has text column(s): {','.join(text_columns)}")
    if reasons and not confirm:
        raise GuardRefusedError(
            "; ".join(reasons)
            + "; pass --confirm-no-client-data to assert the payload has no client data",
            next_command,
        )
    return info, reasons


def _remote_text(api: Any, repo_id: str, filename: str, repo_type: str) -> str:
    path = _hub().hf_hub_download(
        repo_id=repo_id, filename=filename, repo_type=repo_type
    )
    return Path(path).read_text(encoding="utf-8")


def _remote_yaml(
    api: Any, repo_id: str, filename: str, repo_type: str
) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(_remote_text(api, repo_id, filename, repo_type))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _remote_json(
    api: Any, repo_id: str, filename: str, repo_type: str
) -> dict[str, Any]:
    try:
        payload = json.loads(_remote_text(api, repo_id, filename, repo_type))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return (
            value.astimezone(UTC).isoformat(timespec="seconds")
            if value.tzinfo
            else value.isoformat(timespec="seconds")
        )
    return str(value)


def _number(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.4g}"
    except (TypeError, ValueError):
        return str(value)


# ---------------------------------------------------------------------------
# remote indexes
# ---------------------------------------------------------------------------
def _dataset_entries(
    api: Any, repo_id: str, name: str | None = None
) -> list[dict[str, Any]]:
    files = api.list_repo_files(repo_id, repo_type="dataset")
    entries: list[dict[str, Any]] = []
    for filename in files:
        match = _DATASET_FILE.match(filename)
        if match is None or (name and match["name"] != name):
            continue
        yaml_name = filename[: -len(".parquet")] + ".yaml"
        meta = (
            _remote_yaml(api, repo_id, yaml_name, "dataset")
            if yaml_name in files
            else {}
        )
        entries.append(
            {
                "dataset": match["name"],
                "version": int(match["version"]),
                "date": match["date"],
                "digest": match["digest"],
                "file": filename,
                "yaml": yaml_name,
                "rows": meta.get("n_rows"),
                "cols": meta.get("n_cols"),
                "created_at": meta.get("created_at"),
                "message": meta.get("message"),
                "file_sha256": meta.get("file_sha256"),
            }
        )
    entries.sort(key=lambda entry: (entry["dataset"], entry["version"]))
    return entries


def _checkpoint_folders(files: list[str]) -> list[str]:
    folders = set()
    for filename in files:
        parts = filename.split("/")
        if len(parts) >= 3 and parts[0] == "checkpoints":
            folders.add(parts[1])
    return sorted(folders)


def _dataset_refs(run_payload: dict[str, Any]) -> str:
    payload = run_payload.get("datasets") or {}
    parts: list[str] = []
    for role, info in payload.items():
        if isinstance(info, dict):
            ref = info.get("ref") or info.get("path") or "?"
            digest = info.get("digest")
            parts.append(
                f"{role}={ref} ({str(digest)[:8]})" if digest else f"{role}={ref}"
            )
        else:
            parts.append(f"{role}={info}")
    return ", ".join(parts)


def _main_metrics(payload: dict[str, Any], limit: int = 3) -> str:
    parts: list[str] = []
    monitor = payload.get("monitor")
    score = payload.get("score")
    if monitor and score is not None:
        parts.append(f"{monitor}={_number(score)}")
    metrics = payload.get("metrics") or {}
    for label in sorted(metrics):
        if len(parts) >= limit:
            break
        if monitor and label == monitor:
            continue
        block = metrics[label]
        value = block.get("value") if isinstance(block, dict) else None
        if value is None:
            continue
        parts.append(f"{label}={_number(value)}")
    return ", ".join(parts)


def _checkpoint_entries(api: Any, repo_id: str) -> list[dict[str, Any]]:
    files = api.list_repo_files(repo_id, repo_type="model")
    entries: list[dict[str, Any]] = []
    for folder in _checkpoint_folders(files):
        run_name = f"checkpoints/{folder}/run.yaml"
        metrics_name = f"checkpoints/{folder}/metrics.json"
        run_payload = (
            _remote_yaml(api, repo_id, run_name, "model") if run_name in files else {}
        )
        metrics_payload = (
            _remote_json(api, repo_id, metrics_name, "model")
            if metrics_name in files
            else {}
        )
        match = _CHECKPOINT_STAMP.match(folder)
        stamp = match.group("stamp") if match else ""
        is_run = run_payload.get("hub_aliases")
        entries.append(
            {
                "folder": folder,
                "date": stamp,
                "experiment": run_payload.get("experiment") or "",
                "run": run_payload.get("run_id") or run_payload.get("name") or "",
                "datasets": _dataset_refs(run_payload),
                "metrics": _main_metrics(metrics_payload),
                "aliases": list(is_run) if isinstance(is_run, list) else [],
            }
        )
    entries.sort(key=lambda entry: entry["date"])
    return entries


def _set_tag(api: Any, repo_id: str, tag: str, revision: str, repo_type: str) -> None:
    """Create the tag when absent; a version tag is immutable once created."""
    api.create_tag(
        repo_id, tag=tag, revision=revision, repo_type=repo_type, exist_ok=True
    )


def _set_branch(
    api: Any, repo_id: str, branch: str, revision: str, repo_type: str
) -> None:
    """Create the branch, moving it when it already exists."""
    from huggingface_hub.errors import HfHubHTTPError

    try:
        api.delete_branch(repo_id, branch=branch, repo_type=repo_type)
    except HfHubHTTPError as exc:
        if getattr(getattr(exc, "response", None), "status_code", None) not in {
            404,
            403,
        }:
            raise
    api.create_branch(repo_id, branch=branch, revision=revision, repo_type=repo_type)


# ---------------------------------------------------------------------------
# README cards
# ---------------------------------------------------------------------------
def _render_dataset_readme(repo_id: str, entries: list[dict[str, Any]]) -> str:
    lines = [
        "---",
        "license: other",
        "pretty_name: kalibrium private dataset repository",
        "---",
        "",
        f"# {repo_id.split('/')[-1]}",
        "",
        "Private dataset repository managed by `kalibrium hub push-dataset`.",
        "It may contain client data: keep it private and never publish it.",
        "",
    ]
    for name in sorted({entry["dataset"] for entry in entries}):
        rows = [entry for entry in entries if entry["dataset"] == name]
        lines.extend(
            [
                f"## Dataset `{name}`",
                "",
                "| version | rows | digest | file | pushed |",
                "|---|---|---|---|---|",
            ]
        )
        for entry in rows:
            rows_value = "" if entry.get("rows") is None else str(entry["rows"])
            lines.append(
                f"| v{entry['version']:03d} | {rows_value} | `{entry['digest']}` | "
                f"`{entry['file']}` | {entry['date']} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _render_model_readme(repo_id: str, entries: list[dict[str, Any]]) -> str:
    lines = [
        "---",
        "license: other",
        "pretty_name: kalibrium private model repository",
        "---",
        "",
        f"# {repo_id.split('/')[-1]}",
        "",
        "Private model repository managed by `kalibrium hub push-ckpt`.",
        "It may contain client data: keep it private and never publish it.",
        "",
        "| date | experiment | run | datasets | metrics | aliases | folder |",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in entries:
        aliases = ", ".join(entry.get("aliases") or [])
        lines.append(
            f"| {entry.get('date') or ''} | `{entry.get('experiment') or ''}` | "
            f"`{entry.get('run') or ''}` | {entry.get('datasets') or ''} | "
            f"{entry.get('metrics') or ''} | {aliases} | `{entry.get('folder') or ''}` |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# push
# ---------------------------------------------------------------------------
def push_dataset(
    store: Store,
    dataset_ref: str,
    *,
    repo: str | None = None,
    private: bool = True,
    message: str | None = None,
    confirm_no_client_data: bool = False,
) -> dict[str, Any]:
    """Upload one immutable dataset version plus its YAML sidecar and card."""
    hub = _hub()
    api = hub.HfApi()
    version = store.resolve_dataset_ref(dataset_ref)
    dataset = store.get_dataset(version.dataset_name)
    user = _user(api)
    default_name = f"{_slug(store.root.name)}-datasets"
    repo_id = _repo_id(repo, default_name, user)
    text_columns = _text_columns(version)
    _, guard_reasons = _guard_push(
        api=api,
        repo_id=repo_id,
        repo_type="dataset",
        private=private,
        confirm=confirm_no_client_data,
        project_root=store.root,
        text_columns=text_columns,
        command="push-dataset",
    )
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    info = _repo_info(api, repo_id, "dataset")
    if info is not None and not bool(getattr(info, "private", False)):
        raise GuardRefusedError(
            f"refusing to push: {repo_id} is public; make it private first",
            "kalibrium hub push-dataset ... --private --confirm-no-client-data",
        )

    created_at = _iso(version.created_at)
    stamp = version.created_at.strftime("%Y%m%d")
    stem = f"v{version.version:03d}_{stamp}_{version.digest[:8]}"
    parquet_path = f"data/{version.dataset_name}/{stem}.parquet"
    yaml_path = f"data/{version.dataset_name}/{stem}.yaml"
    local_parquet = store.abs(version.path)
    meta = {
        "dataset": version.dataset_name,
        "version": version.version,
        "ref": version.ref,
        "file": parquet_path,
        "schema": [
            {"name": column.name, "dtype": column.dtype} for column in version.columns
        ],
        "profile": version.profile,
        "n_rows": version.n_rows,
        "n_cols": version.n_cols,
        "digest": version.digest,
        "file_sha256": version.file_sha256,
        "source": version.source_path or version.path,
        "created_at": created_at,
        "key_columns": dataset.key_columns,
        "target_column": dataset.target_column,
        "date_column": dataset.date_column,
        "message": version.message,
    }
    yaml_text = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True)

    entries = [
        entry
        for entry in _dataset_entries(api, repo_id, version.dataset_name)
        if entry["file"] != parquet_path
    ]
    entries.append(
        {
            "dataset": version.dataset_name,
            "version": version.version,
            "date": stamp,
            "digest": version.digest[:8],
            "file": parquet_path,
            "yaml": yaml_path,
            "rows": version.n_rows,
            "cols": version.n_cols,
            "created_at": created_at,
            "message": version.message,
            "file_sha256": version.file_sha256,
        }
    )
    entries.sort(key=lambda entry: (entry["dataset"], entry["version"]))
    readme = _render_dataset_readme(repo_id, entries)

    operations = [
        hub.CommitOperationAdd(
            path_in_repo=parquet_path, path_or_fileobj=str(local_parquet)
        ),
        hub.CommitOperationAdd(
            path_in_repo=yaml_path, path_or_fileobj=yaml_text.encode("utf-8")
        ),
        hub.CommitOperationAdd(
            path_in_repo="README.md", path_or_fileobj=readme.encode("utf-8")
        ),
    ]
    commit = api.create_commit(
        repo_id,
        operations,
        commit_message=message
        or f"dataset {version.ref}: {version.n_rows} rows, digest {version.digest}",
        repo_type="dataset",
    )
    tag = f"{version.dataset_name}-v{version.version:03d}"
    _set_tag(api, repo_id, tag, commit.oid, "dataset")

    store.add_artifact(_system_run(store), "hub_dataset", commit.commit_url, commit.oid)
    return {
        "status": "ok",
        "repo": repo_id,
        "repo_url": _repo_url(repo_id, "dataset"),
        "private": True,
        "commit_sha": commit.oid,
        "commit_url": commit.commit_url,
        "tag": tag,
        "ref": version.ref,
        "dataset": version.dataset_name,
        "version": version.version,
        "digest": version.digest,
        "files": [
            {"path": parquet_path, "bytes": local_parquet.stat().st_size},
            {"path": yaml_path, "bytes": len(yaml_text.encode("utf-8"))},
            {"path": "README.md", "bytes": len(readme.encode("utf-8"))},
        ],
        "guard": {
            "text_columns": text_columns,
            "confirm_no_client_data": confirm_no_client_data,
            "reasons": guard_reasons,
        },
    }


def _metrics_payload(run: Run, checkpoint: Any) -> dict[str, Any]:
    metrics: dict[str, dict[str, Any]] = {}
    for metric in run.metrics:
        label = metric.key
        if metric.split:
            label = f"{metric.split}/{label}"
        if metric.group:
            label = f"{label}@{metric.group}"
        metrics[label] = {"value": metric.value}
    return {
        "monitor": checkpoint.monitor,
        "score": checkpoint.score,
        "metrics": metrics,
    }


def push_checkpoint(
    store: Store,
    checkpoint_ref: str,
    *,
    repo: str | None = None,
    private: bool = True,
    message: str | None = None,
    confirm_no_client_data: bool = False,
    alias_branch: str | None = None,
    include_resume_state: bool = False,
    prune_superseded: bool = True,
    squash_history: bool = True,
) -> dict[str, Any]:
    """Upload one checkpoint folder, its metadata and a generated model card.

    Optimizer/scheduler/RNG/scaler state is excluded from the commit and
    manifest unless ``include_resume_state`` is enabled. ``trainer_state.json``
    remains in the release as provenance.
    """
    hub = _hub()
    api = hub.HfApi()
    checkpoint = store.resolve_checkpoint(checkpoint_ref)
    run = store.get_run(checkpoint.run_id)
    folder = store.abs(checkpoint.path)
    if not folder.is_dir():
        raise HubError(
            f"checkpoint folder not found: {folder}", "kalibrium ckpt show <ref>"
        )
    run_payload: dict[str, Any] = {}
    if (folder / "run.yaml").exists():
        try:
            loaded = yaml.safe_load((folder / "run.yaml").read_text(encoding="utf-8"))
            run_payload = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            run_payload = {}
    run_payload["hub_aliases"] = list(checkpoint.aliases)
    run_text = yaml.safe_dump(run_payload, sort_keys=False, allow_unicode=True)
    try:
        publication = CheckpointPublication.from_folder(
            folder,
            "checkpoints",
            run_text,
            include_resume_state=include_resume_state,
            prune_superseded=prune_superseded,
            squash_history=squash_history,
        )
    except CheckpointPublicationError as exc:
        raise HubError(str(exc), "kalibrium ckpt show <ref>") from exc
    folder = publication.folder

    user = _user(api)
    default_name = f"{_slug(store.root.name)}-models"
    repo_id = _repo_id(repo, default_name, user)
    text_columns: list[str] = []
    for version in run.datasets.values():
        text_columns.extend(
            column for column in _text_columns(version) if column not in text_columns
        )
    _, guard_reasons = _guard_push(
        api=api,
        repo_id=repo_id,
        repo_type="model",
        private=private,
        confirm=confirm_no_client_data,
        project_root=store.root,
        text_columns=text_columns,
        command="push-ckpt",
    )
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    info = _repo_info(api, repo_id, "model")
    if info is not None and not bool(getattr(info, "private", False)):
        raise GuardRefusedError(
            f"refusing to push: {repo_id} is public; make it private first",
            "kalibrium hub push-ckpt ... --private --confirm-no-client-data",
        )

    stamp_match = _CHECKPOINT_STAMP.match(folder.name)
    stamp = (
        stamp_match.group("stamp")
        if stamp_match
        else checkpoint.created_at.strftime("%Y%m%d-%H%M%S")
    )
    existing_entries = _checkpoint_entries(api, repo_id)
    operations = publication.operations(hub, existing_entries, run.id)
    files = publication.file_entries()
    pruned_folders = set(publication.superseded_folders(existing_entries, run.id))

    entries = [
        entry
        for entry in existing_entries
        if entry["folder"] != folder.name and entry["folder"] not in pruned_folders
    ]
    entries.append(
        {
            "folder": folder.name,
            "date": stamp,
            "experiment": run.experiment,
            "run": run.id,
            "datasets": _dataset_refs(run_payload),
            "metrics": _main_metrics(_metrics_payload(run, checkpoint)),
            "aliases": list(checkpoint.aliases),
        }
    )
    entries.sort(key=lambda entry: entry["date"])
    readme = _render_model_readme(repo_id, entries)
    operations.append(
        hub.CommitOperationAdd(
            path_in_repo="README.md", path_or_fileobj=readme.encode("utf-8")
        )
    )
    files.append({"path": "README.md", "bytes": len(readme.encode("utf-8"))})

    commit = api.create_commit(
        repo_id,
        operations,
        commit_message=message or f"checkpoint {run.experiment} {folder.name}",
        repo_type="model",
    )
    try:
        commit_sha, commit_url = publication.finalize_commit(api, repo_id, commit)
    except CheckpointPublicationError as exc:
        raise HubError(str(exc), "kalibrium hub list " + repo_id) from exc
    tag = f"{run.experiment}-{stamp}"
    _set_tag(api, repo_id, tag, commit_sha, "model")
    branch_updated = None
    if alias_branch:
        _set_branch(api, repo_id, alias_branch, commit_sha, "model")
        branch_updated = alias_branch

    store.add_artifact(_system_run(store), "hub_checkpoint", commit_url, commit_sha)
    return {
        "status": "ok",
        "repo": repo_id,
        "repo_url": _repo_url(repo_id, "model"),
        "private": True,
        "commit_sha": commit_sha,
        "commit_url": commit_url,
        "tag": tag,
        "folder": folder.name,
        "experiment": run.experiment,
        "run": run.id,
        "checkpoint_id": checkpoint.id,
        "alias_branch": branch_updated,
        "files": files,
        "guard": {
            "text_columns": text_columns,
            "confirm_no_client_data": confirm_no_client_data,
            "reasons": guard_reasons,
        },
    }


# ---------------------------------------------------------------------------
# pull
# ---------------------------------------------------------------------------
def pull_dataset(
    store: Store,
    repo: str,
    name: str,
    *,
    version: int | None = None,
    register: bool = False,
) -> dict[str, Any]:
    """Download one dataset version, verify digest and file sha, optionally register it."""
    hub = _hub()
    api = hub.HfApi()
    user = _user(api) if "/" not in repo.strip("/") else ""
    repo_id = _repo_id(repo, "", user)
    entries = _dataset_entries(api, repo_id, name)
    if not entries:
        raise HubError(f"no dataset {name!r} in {repo_id}", "kalibrium hub list <repo>")
    if version is None:
        entry = entries[-1]
    else:
        matches = [item for item in entries if item["version"] == version]
        if not matches:
            raise HubError(
                f"no version v{version:03d} for {name!r} in {repo_id}",
                f"kalibrium hub list {repo_id}",
            )
        entry = matches[0]

    local_dir = store.root / "data" / "raw" / "hub" / repo_id.replace("/", "__")
    local_dir.mkdir(parents=True, exist_ok=True)
    parquet_local = Path(
        hub.hf_hub_download(
            repo_id=repo_id,
            filename=entry["file"],
            repo_type="dataset",
            local_dir=local_dir,
        )
    )
    yaml_local = Path(
        hub.hf_hub_download(
            repo_id=repo_id,
            filename=entry["yaml"],
            repo_type="dataset",
            local_dir=local_dir,
        )
    )
    meta = yaml.safe_load(yaml_local.read_text(encoding="utf-8")) or {}
    frame = datasets.read_table(parquet_local)
    digest = dataset_digest(frame)
    sha = file_sha256(parquet_local)
    digest_ok = digest[:8] == entry["digest"] and (
        not meta.get("digest") or digest == meta["digest"]
    )
    sha_ok = not meta.get("file_sha256") or sha == meta["file_sha256"]
    if not (digest_ok and sha_ok):
        raise HubError(
            f"verification failed for {entry['file']}: digest_match={digest_ok} sha_match={sha_ok}",
            f"kalibrium hub pull-dataset {repo_id} {name} --version {entry['version']}",
        )

    registered = None
    created = False
    if register:
        registered_version, created = datasets.add_version(
            store,
            name,
            parquet_local,
            key_columns=meta.get("key_columns") or None,
            target_column=meta.get("target_column"),
            date_column=meta.get("date_column"),
            message=f"pulled from {repo_id} {entry['file']}",
        )
        registered = registered_version.ref
    return {
        "status": "ok",
        "repo": repo_id,
        "repo_url": _repo_url(repo_id, "dataset"),
        "dataset": name,
        "version": entry["version"],
        "file": entry["file"],
        "path": str(parquet_local),
        "yaml": str(yaml_local),
        "digest": digest,
        "digest_match": digest_ok,
        "sha_match": sha_ok,
        "registered": registered,
        "created": created,
    }


def pull_checkpoint(
    store: Store,
    repo: str,
    folder: str,
    *,
    import_it: bool = False,
    experiment: str | None = None,
    alias: str | None = None,
) -> dict[str, Any]:
    """Download one checkpoint folder, verify its manifest, optionally import it."""
    hub = _hub()
    api = hub.HfApi()
    user = _user(api) if "/" not in repo.strip("/") else ""
    repo_id = _repo_id(repo, "", user)
    files = api.list_repo_files(repo_id, repo_type="model")
    prefix = f"checkpoints/{folder.strip('/')}/"
    matching = [filename for filename in files if filename.startswith(prefix)]
    if not matching:
        raise HubError(
            f"no checkpoint folder {folder!r} in {repo_id}",
            f"kalibrium hub list {repo_id}",
        )
    staging = Path(tempfile.mkdtemp(prefix="ml-pull-ckpt-"))
    try:
        downloaded = [
            Path(
                hub.hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type="model",
                    local_dir=staging,
                )
            )
            for filename in matching
        ]
        total_bytes = sum(path.stat().st_size for path in downloaded if path.exists())
        staged = staging / "checkpoints" / folder.strip("/")
        experiment_name = experiment
        if not experiment_name:
            run_file = staged / "run.yaml"
            if run_file.is_file():
                try:
                    payload = yaml.safe_load(run_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    payload = None
                if isinstance(payload, dict) and payload.get("experiment"):
                    experiment_name = str(payload["experiment"])
        target = layout.checkpoints_dir(
            store.root, experiment_name or "imported"
        ) / folder.strip("/")
        if target.exists():
            raise HubError(
                f"checkpoint folder already exists: {target}; move it before pulling",
                f"kalibrium ckpt list --experiment {experiment_name or '<experiment>'}",
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staged), str(target))

        manifest_path = target / _MANIFEST
        sha_verified = False
        manifest_state = "missing"
        mismatches: list[str] = []
        if manifest_path.exists():
            manifest_state = "present"
            sha_verified = True
            for line in manifest_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                expected, _, relative = line.partition("  ")
                candidate = target / relative
                if not candidate.exists() or file_sha256(candidate) != expected:
                    sha_verified = False
                    mismatches.append(relative)
        if manifest_state == "present" and not sha_verified:
            raise HubError(
                f"manifest verification failed for {folder}: {mismatches}",
                f"kalibrium hub pull-ckpt {repo_id} {folder}",
            )

        imported = None
        if import_it:
            if not experiment:
                raise HubError(
                    "--import requires --experiment <name>",
                    f"kalibrium hub pull-ckpt {repo_id} {folder} --import --experiment <name>",
                )
            checkpoint = Tracker(root=store.root).import_checkpoint(
                target, experiment=experiment, alias=alias
            )
            imported = {
                "checkpoint_id": checkpoint.id,
                "run_id": checkpoint.run_id,
                "ref": str(checkpoint.id),
                "alias": alias,
            }
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    return {
        "status": "ok",
        "repo": repo_id,
        "repo_url": _repo_url(repo_id, "model"),
        "folder": folder.strip("/"),
        "path": str(target),
        "files": len(downloaded),
        "bytes": total_bytes,
        "manifest": manifest_state,
        "sha_verified": sha_verified,
        "imported": imported,
    }


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------
def list_repo(repo: str, repo_type: str = "auto") -> dict[str, Any]:
    """List the datasets or checkpoints of one repository, grouped and dated."""
    api = _api()
    user = _user(api) if "/" not in repo.strip("/") else ""
    repo_id = _repo_id(repo, "", user)
    resolved = repo_type
    info = None
    if repo_type in {"auto", "dataset"}:
        info = _repo_info(api, repo_id, "dataset")
        if info is not None:
            resolved = "dataset"
    if info is None and repo_type in {"auto", "model"}:
        info = _repo_info(api, repo_id, "model")
        if info is not None:
            resolved = "model"
    if info is None:
        raise HubError(f"repository not found: {repo_id}", "kalibrium hub probe")
    private = bool(getattr(info, "private", False))
    if resolved == "dataset":
        entries = _dataset_entries(api, repo_id)
        rows = [
            {
                "kind": "dataset",
                "group": entry["dataset"],
                "version": f"v{entry['version']:03d}",
                "date": entry["date"],
                "rows": entry["rows"],
                "digest": entry["digest"],
                "file": entry["file"],
            }
            for entry in entries
        ]
    else:
        entries = _checkpoint_entries(api, repo_id)
        rows = [
            {
                "kind": "checkpoint",
                "group": entry["folder"],
                "version": entry["date"],
                "date": entry["date"],
                "experiment": entry["experiment"],
                "run": entry["run"],
                "metrics": entry["metrics"],
                "aliases": ",".join(entry["aliases"]),
            }
            for entry in entries
        ]
    return {
        "repo": repo_id,
        "repo_url": _repo_url(repo_id, resolved),
        "type": resolved,
        "private": private,
        "rows": rows,
        "total": len(rows),
    }


def list_tags(repo: str, repo_type: str = "auto") -> dict[str, Any]:
    """List tags and branches of one Hugging Face Hub repository.

    Purpose: Replace inline ``HfApi().list_repo_refs()`` snippets with a single
    CLI call returning structured TOON tag/branch tables.

    Args:
        repo: Repository id ``<user>/<name>`` or short name.
        repo_type: ``auto``, ``dataset``, or ``model``.

    Returns:
        Dict with ``repo``, ``repo_url``, ``type``, ``total_tags``,
        ``total_branches``, ``tags``, and ``branches``.
    """
    api = _api()
    user = _user(api) if "/" not in repo.strip("/") else ""
    repo_id = _repo_id(repo, "", user)
    resolved = repo_type
    info = None
    if repo_type in {"auto", "dataset"}:
        info = _repo_info(api, repo_id, "dataset")
        if info is not None:
            resolved = "dataset"
    if info is None and repo_type in {"auto", "model"}:
        info = _repo_info(api, repo_id, "model")
        if info is not None:
            resolved = "model"
    if info is None:
        raise HubError(f"repository not found: {repo_id}", "kalibrium hub probe")

    refs = api.list_repo_refs(repo_id, repo_type=resolved)
    tags = [
        {
            "kind": "tag",
            "name": str(getattr(ref, "name", "")),
            "ref": str(getattr(ref, "ref", "")),
            "target_commit": str(getattr(ref, "target_commit", "")),
        }
        for ref in (getattr(refs, "tags", None) or [])
    ]
    branches = [
        {
            "kind": "branch",
            "name": str(getattr(ref, "name", "")),
            "ref": str(getattr(ref, "ref", "")),
            "target_commit": str(getattr(ref, "target_commit", "")),
        }
        for ref in (getattr(refs, "branches", None) or [])
    ]
    return {
        "repo": repo_id,
        "repo_url": _repo_url(repo_id, resolved),
        "type": resolved,
        "total_tags": len(tags),
        "total_branches": len(branches),
        "tags": tags,
        "branches": branches,
    }


# ---------------------------------------------------------------------------
# store lineage
# ---------------------------------------------------------------------------
def _system_run(store: Store) -> str:
    """Return the synthetic run that anchors hub artifacts."""
    return store.system_run()
