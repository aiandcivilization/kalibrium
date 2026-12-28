"""Entrypoint planning, dataset resolution, and confidentiality guards."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kalibrium.remote.errors import *  # noqa: F403

if TYPE_CHECKING:
    from kalibrium.ontology import DatasetVersion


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
                next_command="kalibrium colab run --help",
            )
        if config:
            raise RemoteError(
                "an experiment folder carries its own config.yaml; pass --config "
                "only with a script entry",
                origin="tool",
                next_command="kalibrium colab run --help",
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
                    next_command=f"kalibrium config add {config}",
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
        next_command="kalibrium colab run --help",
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
                next_command="kalibrium colab run --help",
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
                next_command=f"kalibrium data log {ref.split('@')[0]}",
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
