"""Run an experiment on a Google Colab runtime, and move runs between stores.

Two capabilities live here, and they share one transport:

* a **run bundle** — a portable archive of one run (row, params, metrics,
  datasets refs + digests, config version, checkpoints + aliases, artifacts).
  ``ml-cli run export`` writes it and ``ml-cli run import`` merges it into a
  local store, idempotently, after verifying the dataset digests exist.
* a **remote run** — build a bundle of the project, push it to a Colab
  runtime, install the ``ml_tool`` wheel, start the training as a background
  job, wait, export the produced run, pull it back and import it.

The Colab protocol is never re-implemented: every remote operation is a
subprocess call to the fleet's ``gpu-cli --provider colab``, which itself drives
Google's official ``colab`` binary. This module only sequences those calls and
decides what a correct sequence is.

``python -m ml_tool.remote_colab`` is the *remote* entry point: it runs on the
runtime, opens the project store and answers ``latest-run`` / ``export``. Its
payload travels between two marker lines and is TOON; the local side decodes it
with ``cli_common.toon_query`` instead of hand-parsing.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from toon import encode as toon_encode

from ml_tool import configs, layout
from ml_tool.hashing import file_sha256
from ml_tool.ontology import MetricValue
from ml_tool.store import Store, now_iso

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ml_tool.ontology import DatasetVersion

GPU_CLI = "gpu-cli"
PROVIDER_ARGS: tuple[str, ...] = ("--provider", "colab")
GPU_CLI_PREFIX = "gpu-cli --provider colab"
DEFAULT_TIMEOUT = 7200.0
POLL_SECONDS = 5.0
REMOTE_ROOT = "/content/ml_remote"
PAYLOAD_MARKER = "__ML_CLI_PAYLOAD__"
PAYLOAD_END = "__ML_CLI_END__"

BUNDLE_FORMAT = "ml-cli-run-bundle"
COLAB_BUNDLE_FORMAT = "ml-cli-colab-bundle"
BUNDLE_VERSION = 1

SENSITIVE_PATH_TOKENS = ("etudes", "flux")
TEXT_DTYPES = {"object", "string", "str", "text"}
ROLES = ("train", "valid", "test", "calib")

#: The wheel must be installed with ``--no-deps``: its metadata requires the
#: fleet's path-installed ``cli-common``, which no registry can resolve. The
#: training path never imports ``cli_common``, so an explicit requirement list
#: is both sufficient and deterministic.
CORE_REQUIREMENTS = (
    "numpy",
    "pandas",
    "pyarrow",
    "pydantic>=2.7",
    "python-toon",
    "pyyaml",
    "scikit-learn",
    "scipy",
)
UNRESOLVABLE_REQUIREMENTS = {"cli-common", "ml-tool", "ml_tool"}

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "build",
    "dist",
    ".ruff_cache",
    ".mypy_cache",
}
SKIP_SUFFIXES = {".pyc", ".pyo"}

GPU_KEYS = ("T4", "L4", "G4", "A100", "H100")
TPU_KEYS = ("v5e1", "v6e1")


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------
class RemoteError(RuntimeError):
    """A remote operation failed, with the layer that raised it and the next move."""

    def __init__(
        self,
        message: str,
        origin: str = "tool",
        next_command: str = "ml-cli colab --help",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.origin = origin
        self.next_command = next_command


class GuardRefusedError(RemoteError):
    """The confidentiality guard refused to send client data to Google."""


def _note(text: str) -> None:
    """Write one progress line to stderr; stdout stays reserved for TOON."""
    print(f"[colab] {text}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _utc_stamp() -> str:
    return datetime.now(tz=UTC).strftime("%Y%m%d-%H%M%S")


def _slug(value: str, limit: int = 18) -> str:
    """Lower-case alphanumeric-dash slug usable in a Colab session name."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return (cleaned or "ml")[:limit].strip("-") or "ml"


def _safe_name(value: str) -> str:
    """Make an experiment name safe for the checkpoint symlink names."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")
    return cleaned or "experiment"


def _abs(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path)


def _rel(root: Path, path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _human_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}GB"


# ---------------------------------------------------------------------------
# gpu-cli (--provider colab) driver
# ---------------------------------------------------------------------------
def colab_binary() -> str:
    """Return the absolute path of ``gpu-cli``, or refuse with the fix.

    Purpose: Route all Colab transport through the canonical ``gpu-cli``
    entrypoint instead of the deprecated ``colab-cli`` alias.
    """
    found = shutil.which(GPU_CLI)
    if found:
        return found
    raise RemoteError(
        f"{GPU_CLI} is not on PATH; it ships with the fleet CLI",
        origin="driver",
        next_command="harness tool update gpu-cli",
    )


def _gpu_cli_cmd(args: Sequence[str]) -> list[str]:
    """Build the full ``gpu-cli --provider colab <args>`` command vector."""
    return [colab_binary(), *PROVIDER_ARGS, *args]


def _run(
    args: Sequence[str], timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
    """Run one ``gpu-cli --provider colab`` command and capture its output."""
    command = _gpu_cli_cmd(args)
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RemoteError(
            f"`{' '.join(args)}` did not answer within {timeout:.0f}s",
            origin="driver",
            next_command=f"{GPU_CLI_PREFIX} {args[0]} --help",
        ) from exc
    except OSError as exc:
        raise RemoteError(
            f"cannot spawn {GPU_CLI}: {exc}",
            origin="driver",
            next_command="harness tool update gpu-cli",
        ) from exc


def _decode(text: str) -> Any:
    """Decode a TOON payload, tolerating the plain sentences gpu-cli prints."""
    from cli_common import toon_query

    stripped = text.strip()
    if not stripped:
        return {}
    if stripped.startswith("no session"):
        return []
    try:
        return toon_query.loads(stripped)
    except ValueError:
        return {"text": stripped}


def _payload(
    args: Sequence[str],
    timeout: float | None = None,
    next_command: str | None = None,
) -> Any:
    """Run ``gpu-cli --provider colab`` and decode its TOON answer; keep the full error body."""
    completed = _run(args, timeout=timeout)
    if completed.returncode != 0:
        body = "\n".join(
            part for part in (completed.stdout, completed.stderr) if part.strip()
        )
        raise RemoteError(
            f"`{GPU_CLI_PREFIX} {' '.join(args)}` exited {completed.returncode}: {body.strip()}",
            origin="driver",
            next_command=next_command or f"{GPU_CLI_PREFIX} {args[0]} --help",
        )
    return _decode(completed.stdout)


def _stream(args: Sequence[str]) -> int:
    """Run ``gpu-cli --provider colab`` attached to this terminal (used by ``--follow``)."""
    try:
        return subprocess.call(_gpu_cli_cmd(args))
    except OSError as exc:
        raise RemoteError(
            f"cannot spawn {GPU_CLI}: {exc}",
            origin="driver",
            next_command="harness tool update gpu-cli",
        ) from exc


def token_path() -> Path:
    """Location of the OAuth token cached by the official client."""
    return Path.home() / ".config" / "colab-cli" / "token.json"


def auth_state() -> dict[str, Any]:
    """Report whether an OAuth token is cached; the token value is never read."""
    path = token_path()
    present = path.is_file() and path.stat().st_size > 0
    return {
        "authenticated": present,
        "token_path": str(path),
        "next_command": None if present else "colab --auth=oauth2 usage",
    }


def require_auth() -> None:
    """Refuse before provisioning anything when the account is not authorized."""
    state = auth_state()
    if not state["authenticated"]:
        raise RemoteError(
            "no OAuth token cached for the official Colab client; a browser "
            "authorization is required once",
            origin="driver",
            next_command="colab --auth=oauth2 usage",
        )


def usage() -> dict[str, Any]:
    """Read the compute-unit balance and the live burn rate."""
    payload = _payload(["usage"], timeout=180, next_command="colab --auth=oauth2 usage")
    return {
        "available": payload.get("balance_units") is not None,
        "balance_units": payload.get("balance_units"),
        "rate_units_per_hour": payload.get("rate_units_per_hour"),
        "raw": payload.get("raw"),
    }


def usage_safe() -> dict[str, Any]:
    """Read the balance without aborting the run when the meter is unreachable."""
    try:
        return usage()
    except RemoteError as exc:
        return {"available": False, "balance_units": None, "error": exc.message}


def sessions() -> list[dict[str, Any]]:
    """List the sessions the account still holds."""
    payload = _payload(
        ["sessions"], timeout=180, next_command="colab --auth=oauth2 usage"
    )
    return payload if isinstance(payload, list) else []


def session_status(session: str, live: bool = False) -> dict[str, Any]:
    """Read one session; ``live`` probes the real hardware on the VM."""
    args = ["status", "--session", session]
    if live:
        args.append("--live")
    payload = _payload(args, timeout=600 if live else 180)
    return (
        payload if isinstance(payload, dict) else {"session": session, "text": payload}
    )


def stop_session(session: str) -> dict[str, Any]:
    """Release a runtime and verify the server let it go."""
    payload = _payload(
        ["stop", "--session", session],
        timeout=300,
        next_command=f"{GPU_CLI_PREFIX} purge",
    )
    return (
        payload
        if isinstance(payload, dict)
        else {"session": session, "released": False}
    )


def stop_safe(session: str) -> dict[str, Any]:
    """Release a runtime without masking the failure that triggered the release."""
    try:
        return stop_session(session)
    except RemoteError as exc:
        _note(f"could not release session {session}: {exc.message}")
        return {"session": session, "released": False, "error": exc.message}


def new_session(
    session: str,
    gpu: str | None = None,
    tpu: str | None = None,
    high_mem: bool = False,
) -> dict[str, Any]:
    """Provision a runtime; it meters credits until it is released."""
    args = ["new", "--session", session]
    if gpu:
        args += ["--gpu", gpu]
    if tpu:
        args += ["--tpu", tpu]
    if high_mem:
        args += ["--high-mem"]
    # No driver timeout: the Colab assignment endpoint can take a long time to
    # answer, and killing the request only makes the next attempt start over.
    args += ["--timeout", "0"]
    payload = _payload(args, timeout=None, next_command=f"{GPU_CLI_PREFIX} gpus")
    return payload if isinstance(payload, dict) else {"session": session}


def push_file(local: Path, remote: str, session: str) -> dict[str, Any]:
    """Upload one local file to the runtime."""
    payload = _payload(
        [
            "push",
            "--local-path",
            str(local),
            "--remote-path",
            remote,
            "--session",
            session,
        ],
        timeout=3600,
        next_command=f"{GPU_CLI_PREFIX} push --help",
    )
    return payload if isinstance(payload, dict) else {"remote": remote}


def pull_file(remote: str, local: Path, session: str) -> dict[str, Any]:
    """Download one remote file to the local path."""
    local.parent.mkdir(parents=True, exist_ok=True)
    payload = _payload(
        [
            "pull",
            "--remote-path",
            remote,
            "--local-path",
            str(local),
            "--session",
            session,
        ],
        timeout=3600,
        next_command=f"{GPU_CLI_PREFIX} pull --help",
    )
    return payload if isinstance(payload, dict) else {"local": str(local)}


def exec_shell(session: str, command: str, timeout: float = 600.0) -> str:
    """Run a shell command on the runtime and return its stdout."""
    completed = _run(
        [
            "exec",
            "--session",
            session,
            "--cmd",
            command,
            "--timeout",
            str(int(timeout)),
        ],
        timeout=timeout + 120,
    )
    if completed.returncode != 0:
        body = "\n".join(
            part for part in (completed.stdout, completed.stderr) if part.strip()
        )
        raise RemoteError(
            f"the remote command exited {completed.returncode}: {body.strip()}",
            origin="remote",
            next_command=f"{GPU_CLI_PREFIX} logs --help",
        )
    return completed.stdout


def job_start(session: str, name: str, command: str, cwd: str) -> dict[str, Any]:
    """Launch the training as a background job that outlives the cell."""
    payload = _payload(
        [
            "job",
            "start",
            "--session",
            session,
            "--name",
            name,
            "--cmd",
            command,
            "--cwd",
            cwd,
        ],
        timeout=600,
        next_command=f"{GPU_CLI_PREFIX} job --help",
    )
    return payload if isinstance(payload, dict) else {"job": name}


def job_status(session: str, name: str) -> dict[str, Any]:
    """Read a job's state without its log (the log is a separate call)."""
    payload = _payload(
        ["job", "status", "--session", session, "--name", name, "--tail", "0"],
        timeout=180,
        next_command=f"{GPU_CLI_PREFIX} job --help",
    )
    return payload if isinstance(payload, dict) else {"job": name}


def job_logs(session: str, name: str, lines: int = 60) -> str:
    """Return the last lines of a job's log."""
    completed = _run(
        [
            "job",
            "logs",
            "--session",
            session,
            "--name",
            name,
            "--lines",
            str(int(lines)),
        ],
        timeout=180,
    )
    if completed.returncode != 0:
        body = "\n".join(
            part for part in (completed.stdout, completed.stderr) if part.strip()
        )
        raise RemoteError(
            f"cannot read the log of job {name}: {body.strip()}",
            origin="driver",
            next_command=f"{GPU_CLI_PREFIX} job logs --name {name} --session {session} --lines {lines}",
        )
    return completed.stdout.strip()


def job_stop(session: str, name: str) -> None:
    """Kill a background job that overran its deadline."""
    _payload(
        ["job", "stop", "--session", session, "--name", name],
        timeout=180,
        next_command=f"{GPU_CLI_PREFIX} job --help",
    )


# ---------------------------------------------------------------------------
# entry plan, datasets, guard
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EntryPlan:
    """What to run, where its config lives, and how to invoke it remotely."""

    entry: str
    experiment: str
    script: Path
    script_rel: str
    folder: Path | None
    folder_rel: str | None
    config_path: Path | None
    config_rel: str | None
    remote_args: tuple[str, ...]

    @property
    def remote_script(self) -> str:
        """The script path as seen from the remote project root."""
        return self.script_rel


def plan_entry(
    root: Path,
    entry: str,
    experiment: str | None = None,
    config: str | None = None,
) -> EntryPlan:
    """Resolve a script path or an experiment folder into a run plan."""
    path = _abs(root, entry)
    if path.is_dir():
        folder = path
        script = folder / "train.py"
        if not script.is_file():
            raise RemoteError(
                f"experiment folder {entry!r} has no train.py",
                origin="io",
                next_command=f"ls {folder}",
            )
        if experiment and experiment != folder.name:
            raise RemoteError(
                f"experiment folder {entry!r} carries its own name ({folder.name!r}); "
                "pass --experiment only with a script entry",
                origin="tool",
                next_command="ml-cli colab run --help",
            )
        if config:
            raise RemoteError(
                "an experiment folder carries its own config.yaml; pass --config "
                "only with a script entry",
                origin="tool",
                next_command="ml-cli colab run --help",
            )
        config_path = folder / "config.yaml"
        return EntryPlan(
            entry=entry,
            experiment=folder.name,
            script=script,
            script_rel=_rel(root, script),
            folder=folder,
            folder_rel=_rel(root, folder),
            config_path=config_path if config_path.is_file() else None,
            config_rel=_rel(root, config_path) if config_path.is_file() else None,
            remote_args=(),
        )
    if path.is_file() and path.suffix == ".py":
        if config:
            config_path = _abs(root, config)
            if not config_path.is_file():
                raise RemoteError(
                    f"config not found: {config_path}",
                    origin="io",
                    next_command=f"ml-cli config add {config}",
                )
        else:
            candidate = root / "configs" / "base.yaml"
            config_path = candidate if candidate.is_file() else None
        name = experiment or path.stem
        remote_args: list[str] = []
        if config_path is not None:
            remote_args += ["--config", _rel(root, config_path)]
        remote_args += ["--experiment", name]
        return EntryPlan(
            entry=entry,
            experiment=name,
            script=path,
            script_rel=_rel(root, path),
            folder=None,
            folder_rel=None,
            config_path=config_path,
            config_rel=_rel(root, config_path) if config_path else None,
            remote_args=tuple(remote_args),
        )
    raise RemoteError(
        f"entry {entry!r} is neither a Python script nor an experiment folder",
        origin="io",
        next_command="ml-cli colab run --help",
    )


def parse_dataset_args(value: str | None) -> dict[str, str]:
    """Parse ``train=synth@v1,valid=synth@v2`` into a role -> ref mapping."""
    if not value:
        return {}
    roles: dict[str, str] = {}
    for token in value.split(","):
        part = token.strip()
        if not part:
            continue
        role, separator, ref = part.partition("=")
        if not separator or not role.strip() or not ref.strip():
            raise RemoteError(
                f"--datasets expects role=ref pairs, got {part!r}",
                origin="tool",
                next_command="ml-cli colab run --help",
            )
        roles[role.strip()] = ref.strip()
    return roles


def config_dataset_refs(config: dict[str, Any] | None) -> dict[str, str]:
    """Read the ``data.<role>`` dataset references of a resolved config."""
    data = (config or {}).get("data")
    if not isinstance(data, dict):
        return {}
    return {
        role: str(data[role])
        for role in ROLES
        if isinstance(data.get(role), str) and str(data[role]).strip()
    }


def resolve_versions(store: Store, refs: dict[str, str]) -> dict[str, DatasetVersion]:
    """Resolve every dataset ref against the store, with a precise next command."""
    versions: dict[str, DatasetVersion] = {}
    for role, ref in refs.items():
        try:
            versions[role] = store.resolve_dataset_ref(ref)
        except KeyError as exc:
            raise RemoteError(
                str(exc).strip("'\""),
                origin="tool",
                next_command=f"ml-cli data log {ref.split('@')[0]}",
            ) from exc
    return versions


def _text_columns(version: DatasetVersion) -> list[str]:
    """Free-text columns of a version, read from the stored schema."""
    return [
        column.name
        for column in version.columns
        if str(column.dtype).lower() in TEXT_DTYPES
        or "str" in str(column.dtype).lower()
    ]


def guard_datasets(
    root: Path,
    versions: dict[str, DatasetVersion],
    confirm: bool,
    next_command: str,
) -> list[str]:
    """Refuse to send client-facing data to Google unless the caller asserts otherwise."""
    reasons: list[str] = []
    hits = [token for token in SENSITIVE_PATH_TOKENS if token in str(root).lower()]
    if hits:
        reasons.append(f"project path contains {hits}")
    for role, version in versions.items():
        columns = _text_columns(version)
        if columns:
            reasons.append(
                f"dataset {role}={version.ref} has free-text column(s): {','.join(columns)}"
            )
    if reasons and not confirm:
        raise GuardRefusedError(
            "refusing to push to Google Colab (an external service): "
            + "; ".join(reasons)
            + "; nothing was uploaded. Re-run with --confirm-no-client-data to "
            "assert the payload holds no client data",
            origin="tool",
            next_command=next_command,
        )
    return reasons


# ---------------------------------------------------------------------------
# bundle build
# ---------------------------------------------------------------------------
@dataclass
class Bundle:
    """A built remote bundle, ready to be pushed."""

    path: Path
    project: Path
    files: int
    bytes: int
    wheel: Path
    requirements: list[str]
    datasets: dict[str, dict[str, Any]] = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)


def tool_dir() -> Path:
    """Return the source folder of ``ml_tool`` (the wheel must be built there)."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file() and (
        candidate / "src" / "ml_tool"
    ).is_dir():
        return candidate
    raise RemoteError(
        "the ml_tool wheel must be built from the tool folder; this install is a "
        "built wheel without a pyproject.toml",
        origin="io",
        next_command="cd ~/.god-tier-cli/tools/ml_tool && uv build --wheel",
    )


def build_wheel(out_dir: Path) -> Path:
    """Build the ``ml_tool`` wheel with ``uv build`` and return it."""
    source = tool_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(out_dir)],
        cwd=str(source),
        capture_output=True,
        text=True,
        check=False,
    )
    wheels = sorted(
        out_dir.glob("ml_tool-*.whl"), key=lambda item: item.stat().st_mtime
    )
    if completed.returncode != 0 or not wheels:
        body = "\n".join(
            part for part in (completed.stdout, completed.stderr) if part.strip()
        )
        raise RemoteError(
            f"`uv build --wheel` failed: {body.strip() or 'no wheel produced'}",
            origin="tool",
            next_command=f"cd {source} && uv build --wheel",
        )
    return wheels[-1]


def _requirement_name(spec: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9_.-]+)", spec)
    return match.group(1).lower() if match else spec.strip().lower()


def _project_dependencies(root: Path) -> list[str]:
    """Read the project's declared dependencies: pyproject first, then requirements.txt."""
    specs: list[str] = []
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        declared = data.get("project", {}).get("dependencies", [])
        if isinstance(declared, list):
            specs.extend(str(item) for item in declared)
    requirements = root / "requirements.txt"
    if requirements.is_file():
        for line in requirements.read_text(encoding="utf-8").splitlines():
            entry = line.strip()
            if entry and not entry.startswith(("#", "-")):
                specs.append(entry)
    return specs


def build_requirements(root: Path) -> list[str]:
    """Merge the project and the wheel's own runtime dependencies, deduplicated."""
    merged: list[str] = []
    seen: set[str] = set()
    for spec in [*_project_dependencies(root), *CORE_REQUIREMENTS]:
        name = _requirement_name(spec)
        if name in UNRESOLVABLE_REQUIREMENTS or name in seen:
            continue
        seen.add(name)
        merged.append(spec)
    return merged


def _copy_tree(source: Path, target: Path) -> tuple[int, int]:
    """Copy a file or a folder tree, skipping caches and build artefacts."""
    files = 0
    size = 0
    if source.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        return 1, source.stat().st_size
    for item in sorted(source.rglob("*")):
        if any(part in SKIP_DIRS for part in item.relative_to(source).parts):
            continue
        if item.is_dir() or item.suffix in SKIP_SUFFIXES:
            continue
        relative = item.relative_to(source)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, destination)
        files += 1
        size += item.stat().st_size
    return files, size


def snapshot_sqlite(source: Path, target: Path) -> None:
    """Copy a live SQLite store through the backup API (WAL included)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    origin = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    destination = sqlite3.connect(target)
    try:
        origin.backup(destination)
    finally:
        destination.close()
        origin.close()


def build_bundle(
    store: Store,
    plan: EntryPlan,
    versions: dict[str, DatasetVersion],
    workspace: Path,
) -> Bundle:
    """Assemble the project payload, the datasets, the store and the wheel."""
    root = store.root
    staging = workspace / "bundle"
    project = staging / "project"
    project.mkdir(parents=True, exist_ok=True)
    files = 0
    size = 0

    for folder_name in ("src", "configs"):
        source = root / folder_name
        if source.is_dir():
            count, volume = _copy_tree(source, project / folder_name)
            files += count
            size += volume
    if plan.folder is not None and plan.folder_rel is not None:
        count, volume = _copy_tree(plan.folder, project / plan.folder_rel)
        files += count
        size += volume
    else:
        count, volume = _copy_tree(plan.script, project / plan.script_rel)
        files += count
        size += volume
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        count, volume = _copy_tree(pyproject, project / "pyproject.toml")
        files += count
        size += volume
    for extra in ("requirements.txt", "README.md", "TASK.md"):
        candidate = root / extra
        if candidate.is_file():
            count, volume = _copy_tree(candidate, project / extra)
            files += count
            size += volume

    dataset_payload: dict[str, dict[str, Any]] = {}
    for role, version in versions.items():
        source = store.abs(version.path)
        if not source.is_file():
            raise RemoteError(
                f"the parquet of {role}={version.ref} is missing at {source}",
                origin="io",
                next_command=f"ml-cli data log {version.dataset_name}",
            )
        count, volume = _copy_tree(source, project / version.path)
        files += count
        size += volume
        dataset_payload[role] = {
            "ref": version.ref,
            "name": version.dataset_name,
            "version": version.version,
            "digest": version.digest,
            "n_rows": version.n_rows,
            "path": version.path,
            "bytes": volume,
        }

    snapshot_sqlite(store.db_path, project / ".ml" / "ml.sqlite")
    files += 1
    size += (project / ".ml" / "ml.sqlite").stat().st_size

    wheel = build_wheel(staging / "dist")
    requirements = build_requirements(root)
    (staging / "requirements.txt").write_text(
        "# generated by `ml-cli colab run`: project dependencies + ml_tool runtime\n"
        + "\n".join(requirements)
        + "\n",
        encoding="utf-8",
    )
    files += 1
    size += (staging / "requirements.txt").stat().st_size

    manifest = {
        "format": COLAB_BUNDLE_FORMAT,
        "format_version": BUNDLE_VERSION,
        "created_at": now_iso(),
        "project": root.name,
        "entry": plan.entry,
        "experiment": plan.experiment,
        "script": plan.script_rel,
        "config": plan.config_rel,
        "remote_args": list(plan.remote_args),
        "datasets": dataset_payload,
        "wheel": wheel.name,
        "requirements": requirements,
        "files": files + 1,
        "bytes": size,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    archive = workspace / f"colab_bundle_{_utc_stamp()}.tar.gz"
    _write_tar(staging, archive)
    return Bundle(
        path=archive,
        project=project,
        files=files + 1,
        bytes=size,
        wheel=wheel,
        requirements=requirements,
        datasets=dataset_payload,
        manifest=manifest,
    )


def _write_tar(source: Path, archive: Path) -> None:
    """Write a deterministic archive of a staging folder."""
    with tarfile.open(archive, "w:gz") as tar:
        for item in sorted(source.rglob("*")):
            tar.add(item, arcname=item.relative_to(source).as_posix())


def _read_tar_member(archive: Path, member: str) -> bytes:
    with tarfile.open(archive, "r:gz") as tar:
        handle = tar.extractfile(member)
        if handle is None:
            raise RemoteError(
                f"{archive.name} has no {member}",
                origin="io",
                next_command="ml-cli run import --help",
            )
        return handle.read()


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
        "next": f"ml-cli run import {target}",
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
            next_command="ml-cli data add <name> <file>  # then retry the import",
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
            next_command="ml-cli run list",
        )
    try:
        payload = json.loads(_read_tar_member(archive, "manifest.json").decode("utf-8"))
    except (KeyError, ValueError) as exc:
        raise RemoteError(
            f"{archive.name} is not an ml-cli run bundle: {exc}",
            origin="io",
            next_command="ml-cli run export --help",
        ) from exc
    if payload.get("format") != BUNDLE_FORMAT:
        raise RemoteError(
            f"{archive.name} declares format {payload.get('format')!r}, expected {BUNDLE_FORMAT!r}",
            origin="io",
            next_command="ml-cli run export --help",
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
        "next": f"ml-cli run show {detail.id}",
    }


# ---------------------------------------------------------------------------
# remote session state (a detached run has no imported row yet)
# ---------------------------------------------------------------------------
def _state_dir(root: Path) -> Path:
    return root / ".ml" / "colab"


def write_state(root: Path, payload: dict[str, Any]) -> Path:
    """Record a remote session so a detached run can be found again."""
    directory = _state_dir(root)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{_slug(str(payload['session']), 40)}.json"
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def read_states(root: Path) -> list[dict[str, Any]]:
    """Read every recorded remote session."""
    directory = _state_dir(root)
    if not directory.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            records.append(payload)
    return records


def find_state(root: Path, ref: str) -> dict[str, Any] | None:
    """Find a remote session by session name, job name or imported run id."""
    for payload in read_states(root):
        if ref in {
            str(payload.get("session")),
            str(payload.get("job")),
            str(payload.get("run_id")),
        }:
            return payload
    return None


def _session_and_job(store: Store, ref: str) -> dict[str, Any]:
    """Resolve a run ref or a session name into session + job coordinates."""
    state = find_state(store.root, ref)
    if state is not None:
        return state
    try:
        run = store.get_run(ref)
    except KeyError:
        run = None
    if run is not None:
        session = run.tags.get("colab_session")
        job = run.tags.get("colab_job")
        if not session or not job:
            raise RemoteError(
                f"run {run.id} has no colab_session/colab_job tag: it did not run on Colab",
                origin="tool",
                next_command=f"ml-cli run show {run.id}",
            )
        return {
            "session": session,
            "job": job,
            "run_id": run.id,
            "experiment": run.experiment,
            "remote": run.tags.get("colab_project"),
        }
    raise RemoteError(
        f"no run or colab session matches {ref!r}",
        origin="tool",
        next_command="ml-cli run list",
    )


# ---------------------------------------------------------------------------
# remote orchestration
# ---------------------------------------------------------------------------
@dataclass
class RunOptions:
    """Options of ``ml-cli colab run``."""

    entry: str
    experiment: str | None = None
    config: str | None = None
    datasets: str | None = None
    gpu: str | None = None
    tpu: str | None = None
    high_mem: bool = False
    detach: bool = False
    keep: bool = False
    timeout: float = DEFAULT_TIMEOUT
    confirm: bool = False


def _session_name(project: str, experiment: str) -> str:
    token = uuid.uuid4().hex[:6]
    return f"ml-{_slug(project, 10)}-{_slug(experiment, 10)}-{token}"[:40].strip("-")


def _accelerator_label(live: dict[str, Any], requested: str) -> str:
    gpus = live.get("gpus") or []
    if isinstance(gpus, list) and gpus and isinstance(gpus[0], dict):
        return str(gpus[0].get("name") or requested or "GPU")
    if live.get("gpus") == [] and live.get("cpus"):
        return "CPU"
    return requested or str(live.get("accelerator") or "unknown")


def _remote_payload(text: str) -> Any:
    """Decode the marked TOON payload of the remote entry point."""
    from cli_common import toon_query

    start = text.find(PAYLOAD_MARKER)
    if start < 0:
        raise RemoteError(
            f"the runtime returned no payload marker; output was: {text.strip()[-2000:]}",
            origin="remote",
            next_command=f"{GPU_CLI_PREFIX} logs --help",
        )
    body = text[start + len(PAYLOAD_MARKER) :]
    end = body.find(PAYLOAD_END)
    document = body[:end] if end >= 0 else body
    try:
        return toon_query.loads(document.strip())
    except ValueError as exc:
        raise RemoteError(
            f"the runtime payload is not TOON: {exc}; body was: {document.strip()[:2000]}",
            origin="remote",
            next_command=f"{GPU_CLI_PREFIX} logs --help",
        ) from exc


def _remote_call(
    session: str, project: str, command: str, timeout: float = 300.0
) -> Any:
    """Run one ``python -m ml_tool.remote_colab`` subcommand and decode its payload."""
    line = f"cd {shlex.quote(project)} && python -m ml_tool.remote_colab {command}"
    return _remote_payload(exec_shell(session, line, timeout=timeout))


def latest_remote_run(session: str, project: str, experiment: str) -> dict[str, Any]:
    """Read the run the job just wrote, from the remote store."""
    payload = _remote_call(
        session,
        project,
        f"latest-run --experiment {shlex.quote(experiment)}",
    )
    if not isinstance(payload, dict) or not payload.get("run_id"):
        raise RemoteError(
            f"the remote store has no run for experiment {experiment!r}; the job "
            "may have failed before the Tracker opened a run",
            origin="remote",
            next_command=f"{GPU_CLI_PREFIX} job logs --help",
        )
    return payload


def wait_for_job(session: str, job: str, timeout: float) -> dict[str, Any]:
    """Poll the job until it ends; a stalled job is killed, never waited out."""
    deadline = time.monotonic() + timeout
    started = time.monotonic()
    misses = 0
    while True:
        payload = job_status(session, job)
        if not payload.get("exists"):
            misses += 1
            if misses > 12:
                raise RemoteError(
                    f"job {job} never appeared on the runtime; `{GPU_CLI_PREFIX} job start` "
                    "returned but the job directory does not exist",
                    origin="remote",
                    next_command=f"ml-cli colab logs {session} --lines 200",
                )
        elif not payload.get("running"):
            return payload
        elapsed = time.monotonic() - started
        if time.monotonic() > deadline:
            job_stop(session, job)
            raise RemoteError(
                f"the remote job exceeded --timeout {timeout:.0f}s and was killed",
                origin="remote",
                next_command=f"ml-cli colab run {session} --timeout <seconds>",
            )
        _note(f"job {job} running, {elapsed:.0f}s elapsed")
        time.sleep(POLL_SECONDS)


def remote_run(store: Store, options: RunOptions) -> dict[str, Any]:
    """Push the project, run it on Colab, pull the run back and merge it locally."""
    root = store.root
    plan = plan_entry(root, options.entry, options.experiment, options.config)
    refs = parse_dataset_args(options.datasets)
    config: dict[str, Any] = {}
    if plan.config_path is not None:
        try:
            config = configs.resolve_inheritance(plan.config_path)
        except (OSError, ValueError) as exc:
            raise RemoteError(
                f"cannot resolve {plan.config_rel}: {exc}",
                origin="io",
                next_command=f"ml-cli config add {plan.config_rel}",
            ) from exc
    if not refs:
        refs = config_dataset_refs(config)
    if not refs:
        raise RemoteError(
            "no dataset reference: pass --datasets role=ref or set data.<role> "
            "in the config",
            origin="tool",
            next_command="ml-cli colab run --help",
        )
    versions = resolve_versions(store, refs)
    next_command = f"ml-cli colab run {options.entry}"
    if plan.folder is None and options.experiment:
        next_command += f" --experiment {options.experiment}"
    next_command += f" {render_datasets_arg(refs)} --confirm-no-client-data"
    guard_reasons = guard_datasets(root, versions, options.confirm, next_command)
    require_auth()

    session = _session_name(root.name, plan.experiment)
    job = "train"
    remote = f"{REMOTE_ROOT}/{session}"
    project = f"{remote}/project"
    usage_before = usage_safe()
    workspace = Path(tempfile.mkdtemp(prefix="ml-colab-"))
    created = False
    released = False
    started_at = time.monotonic()
    try:
        bundle = build_bundle(store, plan, versions, workspace)
        _note(
            f"bundle {bundle.path.name}: {bundle.files} files, {_human_bytes(bundle.bytes)}"
        )
        new_session(session, options.gpu, options.tpu, options.high_mem)
        created = True
        # Credits are metered from the moment the runtime exists, not from the
        # local bundle build: the wall time must match what the balance shows.
        started_at = time.monotonic()
        _note(f"session {session} provisioned")
        live = session_status(session, live=True)
        accelerator = _accelerator_label(live, options.gpu or options.tpu or "CPU")
        push_file(bundle.path, f"{remote}/bundle.tar.gz", session)
        _note(f"bundle pushed to {remote}/bundle.tar.gz")

        bootstrap = (
            f"mkdir -p {shlex.quote(remote)} && "
            f"tar -xzf {shlex.quote(remote)}/bundle.tar.gz -C {shlex.quote(remote)} && "
            f"cd {shlex.quote(project)} && "
            "(command -v uv >/dev/null 2>&1 || python -m pip install -q uv) && "
            f"uv pip install --system --no-deps {shlex.quote(remote)}/dist/{bundle.wheel.name} && "
            f"uv pip install --system -r {shlex.quote(remote)}/requirements.txt"
        )
        exec_shell(session, bootstrap, timeout=1800)
        _note("ml_tool wheel installed on the runtime")

        invocation = " ".join(
            shlex.quote(part)
            for part in ["python", plan.remote_script, *plan.remote_args]
        )
        command = f"ML_EXECUTOR=colab ML_REMOTE_RUN=1 PYTHONUNBUFFERED=1 {invocation}"
        job_start(session, job, command, cwd=project)
        _note(f"job {job} started in {project}")

        state = {
            "session": session,
            "job": job,
            "experiment": plan.experiment,
            "entry": plan.entry,
            "remote": remote,
            "project": project,
            "run_id": None,
            "created_at": now_iso(),
            "gpu": options.gpu,
            "tpu": options.tpu,
            "high_mem": options.high_mem,
            "detached": bool(options.detach),
        }
        write_state(root, state)

        if options.detach:
            return {
                "status": "detached",
                "session": session,
                "job": job,
                "experiment": plan.experiment,
                "entry": plan.entry,
                "accelerator": accelerator,
                "session_released": False,
                "compute_units_before": usage_before.get("balance_units"),
                "next": [
                    f"ml-cli colab status {session}",
                    f"ml-cli colab logs {session} --follow",
                    f"ml-cli colab pull {session}",
                    f"ml-cli colab stop {session}",
                ],
            }

        outcome = wait_for_job(session, job, options.timeout)
        wall_seconds = round(time.monotonic() - started_at, 1)
        exit_code = outcome.get("exit_code")
        if exit_code not in (0, None):
            tail = job_logs(session, job, lines=60)
            raise RemoteError(
                f"the remote job exited {exit_code}; last log lines:\n{tail}",
                origin="remote",
                next_command=f"ml-cli colab logs {session} --lines 200",
            )

        remote_run_info = latest_remote_run(session, project, plan.experiment)
        remote_run_id = str(remote_run_info["run_id"])
        incomplete = str(remote_run_info.get("status") or "") == "running"
        if incomplete:
            _note(
                f"the remote run {remote_run_id} is still 'running': the script did not "
                "close its Tracker; the bundle is imported as it stands"
            )
        export_path = f"{remote}/artifacts/run_bundle.tar.gz"
        _remote_call(
            session,
            project,
            f"export --run {shlex.quote(remote_run_id)} --out {shlex.quote(export_path)}",
            timeout=900,
        )
        local_bundle = workspace / "run_bundle.tar.gz"
        pull_file(export_path, local_bundle, session)
        _note(f"run bundle pulled ({_human_bytes(local_bundle.stat().st_size)})")
        merged = import_run(store, local_bundle)
        local_run_id = merged["run"]["id"]

        usage_after = usage_safe()
        units = _units_used(usage_before, usage_after)
        tags = {
            "executor": "colab",
            "accelerator": accelerator,
            "colab_session": session,
            "colab_job": job,
            "colab_project": project,
            "colab_entry": plan.entry,
            "colab_remote_run": remote_run_id,
            "colab_bundle_sha256": str(merged.get("sha256") or ""),
            "wall_seconds": f"{wall_seconds:.1f}",
            "compute_units": "unknown" if units is None else f"{units:.4f}",
            "compute_units_before": str(usage_before.get("balance_units")),
            "compute_units_after": str(usage_after.get("balance_units")),
        }
        if incomplete:
            tags["colab_incomplete"] = "true"
        for key, value in tags.items():
            store.set_tag(local_run_id, key, value)
        state["run_id"] = local_run_id
        write_state(root, state)

        if not options.keep:
            try:
                released = bool(stop_session(session).get("released"))
            except RemoteError as exc:
                raise RemoteError(
                    f"the run {local_run_id} was imported, but the runtime could not "
                    f"be released ({exc.message}); it may still bill",
                    origin="driver",
                    next_command=f"{GPU_CLI_PREFIX} purge  # then ml-cli colab stop {session}",
                ) from exc
            _note(f"session {session} released: {released}")
    except Exception:
        if created and not options.detach and not options.keep:
            stop_safe(session)
        raise
    finally:
        shutil.rmtree(workspace, ignore_errors=True)

    return {
        "status": "ok",
        "run": merged["run"],
        "local_run": local_run_id,
        "remote_run": remote_run_id,
        "session": session,
        "job": job,
        "accelerator": accelerator,
        "entry": plan.entry,
        "experiment": plan.experiment,
        "datasets": merged["datasets"],
        "config": merged["config"],
        "checkpoints": merged["checkpoints"],
        "aliases_set": merged["aliases_set"],
        "aliases_skipped": merged["aliases_skipped"],
        "wall_seconds": wall_seconds,
        "compute_units_used": units,
        "compute_units_before": usage_before.get("balance_units"),
        "compute_units_after": usage_after.get("balance_units"),
        "session_released": released,
        "kept": bool(options.keep),
        "guard": guard_reasons,
        "bundle": {
            "files": bundle.files,
            "bytes": bundle.bytes,
            "wheel": bundle.wheel.name,
            "requirements": bundle.requirements,
        },
        "imported_run_bundle": merged["bundle"],
        "next": f"ml-cli run show {local_run_id}",
    }


def render_datasets_arg(refs: dict[str, str]) -> str:
    """Render dataset refs back into the exact ``--datasets`` argument."""
    return "--datasets " + ",".join(f"{role}={ref}" for role, ref in refs.items())


def _units_used(before: dict[str, Any], after: dict[str, Any]) -> float | None:
    start = before.get("balance_units")
    end = after.get("balance_units")
    if start is None or end is None:
        return None
    return round(max(0.0, float(start) - float(end)), 4)


# ---------------------------------------------------------------------------
# follow-up commands
# ---------------------------------------------------------------------------
def status(store: Store, ref: str, live: bool = True) -> dict[str, Any]:
    """Report a local run and the state of the Colab runtime that produced it."""
    coordinates = _session_and_job(store, ref)
    session = str(coordinates["session"])
    payload: dict[str, Any] = {
        "session": session,
        "job": coordinates.get("job"),
        "experiment": coordinates.get("experiment"),
        "remote_project": coordinates.get("remote") or coordinates.get("project"),
    }
    if coordinates.get("run_id"):
        run = store.get_run(str(coordinates["run_id"]))
        payload["run"] = {
            "id": run.id,
            "experiment": run.experiment,
            "status": str(run.status),
            "run_dir": run.run_dir,
            "tags": run.tags,
        }
        payload["metrics"] = len(run.metrics)
        payload["checkpoints"] = len(run.checkpoints)
    try:
        payload["session_status"] = session_status(session, live=live)
    except RemoteError as exc:
        payload["session_status"] = {"error": exc.message}
    if coordinates.get("job"):
        try:
            payload["job_status"] = job_status(session, str(coordinates["job"]))
        except RemoteError as exc:
            payload["job_status"] = {"error": exc.message}
    return payload


def logs(
    store: Store, ref: str, follow: bool = False, lines: int = 200
) -> dict[str, Any] | int:
    """Read a run's remote log; ``follow`` streams until the job ends."""
    coordinates = _session_and_job(store, ref)
    session = str(coordinates["session"])
    job = str(coordinates["job"])
    if follow:
        return _stream(
            [
                "job",
                "logs",
                "--session",
                session,
                "--name",
                job,
                "--follow",
                "--lines",
                str(lines),
            ]
        )
    return {
        "session": session,
        "job": job,
        "text": job_logs(session, job, lines=lines),
    }


def pull(store: Store, ref: str, keep: bool = False) -> dict[str, Any]:
    """Collect a detached run: wait, export on the runtime, pull, import, release."""
    coordinates = _session_and_job(store, ref)
    session = str(coordinates["session"])
    job = str(coordinates["job"])
    remote = str(coordinates.get("remote") or "")
    project = str(coordinates.get("project") or f"{remote}/project")
    experiment = str(coordinates.get("experiment") or "")
    if not remote or not experiment:
        raise RemoteError(
            "this session record has no remote project path or experiment; it was "
            "not written by `ml-cli colab run`",
            origin="tool",
            next_command="ml-cli colab status --help",
        )
    outcome = job_status(session, job)
    if outcome.get("running"):
        raise RemoteError(
            f"job {job} is still running; follow it with `ml-cli colab logs {session} --follow`",
            origin="remote",
            next_command=f"ml-cli colab logs {session} --follow",
        )
    if outcome.get("exit_code") not in (0, None):
        tail = job_logs(session, job, lines=60)
        raise RemoteError(
            f"job {job} exited {outcome.get('exit_code')}; last log lines:\n{tail}",
            origin="remote",
            next_command=f"ml-cli colab stop {session}",
        )
    remote_run_info = latest_remote_run(session, project, experiment)
    remote_run_id = str(remote_run_info["run_id"])
    incomplete = str(remote_run_info.get("status") or "") == "running"
    if incomplete:
        _note(
            f"the remote run {remote_run_id} is still 'running'; importing it as it stands"
        )
    export_path = f"{remote}/artifacts/run_bundle.tar.gz"
    workspace = Path(tempfile.mkdtemp(prefix="ml-colab-pull-"))
    released = False
    try:
        _remote_call(
            session,
            project,
            f"export --run {shlex.quote(remote_run_id)} --out {shlex.quote(export_path)}",
            timeout=900,
        )
        local_bundle = workspace / "run_bundle.tar.gz"
        pull_file(export_path, local_bundle, session)
        merged = import_run(store, local_bundle)
        local_run_id = merged["run"]["id"]
        usage_after = usage_safe()
        tags = {
            "executor": "colab",
            "colab_session": session,
            "colab_job": job,
            "colab_project": project,
            "colab_remote_run": remote_run_id,
        }
        if incomplete:
            tags["colab_incomplete"] = "true"
        for key, value in tags.items():
            store.set_tag(local_run_id, key, value)
        coordinates["run_id"] = local_run_id
        write_state(store.root, coordinates)
        if not keep:
            released = bool(stop_session(session).get("released"))
    except Exception:
        if not keep:
            stop_safe(session)
        raise
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    return {
        "status": "ok",
        "run": merged["run"],
        "remote_run": remote_run_id,
        "session": session,
        "session_released": released,
        "checkpoints": merged["checkpoints"],
        "compute_units_after": usage_after.get("balance_units"),
        "next": f"ml-cli run show {local_run_id}",
    }


def stop(store: Store, session: str) -> dict[str, Any]:
    """Release a runtime by session name, and say whether the server let it go."""
    payload = stop_session(session)
    state = find_state(store.root, session)
    if state is not None:
        state["released"] = bool(payload.get("released"))
        write_state(store.root, state)
    return {"status": "ok", **payload}


# ---------------------------------------------------------------------------
# remote entry point (runs on the Colab VM)
# ---------------------------------------------------------------------------
def _print_payload(payload: dict[str, Any]) -> None:
    print(PAYLOAD_MARKER)
    print(toon_encode(payload))
    print(PAYLOAD_END)


def latest_run_payload(store: Store, experiment: str) -> dict[str, Any]:
    """Return the newest run of one experiment, whatever its status.

    The newest row is the run the job just wrote. Preferring an older *finished*
    row would export the wrong run when the script failed to close its Tracker,
    so the status is reported as-is and the caller decides what to warn about.
    """
    rows = store.list_runs(experiment=experiment, limit=10)
    chosen = (rows or [None])[0]
    if chosen is None:
        return {
            "run_id": None,
            "experiment": experiment,
            "reason": "no run in this store",
        }
    return {
        "run_id": chosen["id"],
        "experiment": chosen["experiment"],
        "name": chosen["name"],
        "status": chosen["status"],
        "started_at": chosen["started_at"],
    }


def _remote_main(argv: Sequence[str]) -> int:
    """Entry point executed on the runtime: ``python -m ml_tool.remote_colab``."""
    parser = argparse.ArgumentParser(prog="python -m ml_tool.remote_colab")
    parser.add_argument(
        "--project", default=".", help="Project root (default: current folder)"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    latest = sub.add_parser("latest-run", help="Newest run of one experiment")
    latest.add_argument("--experiment", required=True)
    export = sub.add_parser("export", help="Export one run as a bundle")
    export.add_argument("--run", required=True)
    export.add_argument("--out", required=True)
    args = parser.parse_args(list(argv))

    store = Store.open(Path(args.project))
    if args.command == "latest-run":
        _print_payload(latest_run_payload(store, args.experiment))
        return 0
    payload = export_run(store, args.run, args.out)
    _print_payload(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(_remote_main(sys.argv[1:]))
