"""Wheel building, SQLite snapshotting, and tar bundle assembly."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kalibrium.remote.errors import *  # noqa: F403
from kalibrium.remote.guards import (
    EntryPlan,
    config_dataset_refs,
    guard_datasets,
    resolve_versions,
)

if TYPE_CHECKING:
    from kalibrium.ontology import DatasetVersion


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
    """Return the source folder of ``kalibrium`` (the wheel must be built there)."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file() and (
        candidate / "src" / "kalibrium"
    ).is_dir():
        return candidate
    raise RemoteError(
        "the kalibrium wheel must be built from the tool folder; this install is a "
        "built wheel without a pyproject.toml",
        origin="io",
        next_command="cd ~/.god-tier-cli/tools/kalibrium && uv build --wheel",
    )


def build_wheel(out_dir: Path) -> Path:
    """Build the ``kalibrium`` wheel with ``uv build`` and return it."""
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
        out_dir.glob("kalibrium-*.whl"), key=lambda item: item.stat().st_mtime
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
                next_command=f"kalibrium data log {version.dataset_name}",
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
        "# generated by `kalibrium colab run`: project dependencies + kalibrium runtime\n"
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
                next_command="kalibrium run import --help",
            )
        return handle.read()
