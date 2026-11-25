"""YAML configuration versions: deep merge, dotted overrides, diff and restore.

A config version is the exact text that produced a run, deduplicated by SHA-256
under a name (``base@v2``). The text is stored verbatim so ``restore`` can write
back the byte-identical YAML. A file carrying a top-level ``extends:`` chain is
resolved before it is stored, so the snapshot is self-contained and ``restore``
never depends on a parent file that may have moved.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from ml_tool.hashing import text_sha256
from ml_tool.ontology import ConfigVersion

if TYPE_CHECKING:
    from ml_tool.store import Store


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file and return its top-level mapping.

    An empty file returns ``{}``.

    Raises:
        ValueError: When the top level is not a mapping.
    """
    text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(
            f"{path}: top-level YAML value must be a mapping, got {type(data).__name__}"
        )
    return data


def loads_yaml(text: str) -> dict[str, Any]:
    """Parse YAML text into a top-level mapping (empty text returns ``{}``)."""
    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(
            f"top-level YAML value must be a mapping, got {type(data).__name__}"
        )
    return data


def dump_yaml(config: dict[str, Any]) -> str:
    """Serialise a mapping as block-style YAML, preserving insertion order."""
    return yaml.safe_dump(
        config, sort_keys=False, allow_unicode=True, default_flow_style=False
    )


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` and return a new mapping.

    Nested mappings merge key by key. Lists and scalars replace the base value.
    Neither input is mutated.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply dotted ``key=value`` overrides; values are parsed by ``yaml.safe_load``.

    Example: ``apply_overrides(cfg, ["model.params.depth=6", "plots.formats=[png]"])``.
    A missing intermediate mapping is created.

    Raises:
        ValueError: When an override has no ``=`` or an empty key.
    """
    result = copy.deepcopy(config)
    for item in overrides:
        key, separator, raw_value = item.partition("=")
        if not separator:
            raise ValueError(f"override {item!r} is not of the form key=value")
        parts = [part for part in key.strip().split(".") if part]
        if not parts:
            raise ValueError(f"override {item!r} has an empty key")
        value = yaml.safe_load(raw_value)
        cursor = result
        for part in parts[:-1]:
            child = cursor.get(part)
            if not isinstance(child, dict):
                child = {}
                cursor[part] = child
            cursor = child
        cursor[parts[-1]] = value
    return result


INHERIT_KEY = "extends"


def resolve_inheritance(path: str | Path) -> dict[str, Any]:
    """Load a YAML file, resolving its top-level ``extends`` chain.

    ``extends`` may be one path or a list of paths, relative to the file that
    declares it. Parents are deep-merged left to right, then the child keys
    override them. The ``extends`` key is dropped from the result, so the
    resolved mapping is self-contained.

    Raises:
        FileNotFoundError: When a parent file is missing.
        ValueError: When the chain contains a cycle.
    """
    source = Path(path)
    return _resolve_inheritance(source, ())


def _resolve_inheritance(
    source: Path, seen: tuple[Path, ...]
) -> dict[str, Any]:
    """Recursive worker for :func:`resolve_inheritance` with cycle detection."""
    resolved = source.resolve()
    if resolved in seen:
        chain = " -> ".join(str(item) for item in (*seen, resolved))
        raise ValueError(f"config inheritance cycle: {chain}")
    config = load_yaml(resolved)
    parents = config.pop(INHERIT_KEY, None)
    if parents is None:
        return config
    if isinstance(parents, (str, Path)):
        parents = [parents]
    if not isinstance(parents, list):
        raise ValueError(
            f"{source}: {INHERIT_KEY} must be a path or a list of paths, got {type(parents).__name__}"
        )
    merged: dict[str, Any] = {}
    for parent in parents:
        parent_path = Path(parent)
        if not parent_path.is_absolute():
            parent_path = resolved.parent / parent_path
        if not parent_path.exists():
            raise FileNotFoundError(
                f"{source}: parent config not found: {parent_path}"
            )
        merged = deep_merge(merged, _resolve_inheritance(parent_path, (*seen, resolved)))
    return deep_merge(merged, config)


def load_layers(*paths: str | Path) -> dict[str, Any]:
    """Deep-merge layered config files in order (mother first, daughter last)."""
    merged: dict[str, Any] = {}
    for path in paths:
        merged = deep_merge(merged, resolve_inheritance(path))
    return merged


def flatten(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Return dotted ``a.b.c -> value`` keys; lists and scalars stay leaves."""
    flat: dict[str, Any] = {}
    for key, value in config.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and value:
            flat.update(flatten(value, dotted))
        else:
            flat[dotted] = value
    return flat


# -- store operations ------------------------------------------------------
def add(
    store: Store,
    path_or_dict: str | Path | dict[str, Any],
    name: str | None = None,
    message: str | None = None,
) -> tuple[ConfigVersion, bool]:
    """Snapshot a YAML file or a mapping as a config version.

    Identical text under the same name returns the existing version with
    ``created=False``.

    Args:
        store: Project store.
        path_or_dict: YAML path (relative paths are also tried from the project
            root) or a config mapping.
        name: Config name; defaults to the file stem, or ``"adhoc"`` for dicts.
        message: Optional note stored on the version.

    Returns:
        ``(config_version, created)``.
    """
    source_path: str | None = None
    if isinstance(path_or_dict, dict):
        config = dict(path_or_dict)
        text = dump_yaml(config)
        name = name or "adhoc"
    else:
        source = Path(path_or_dict)
        if not source.is_absolute() and not source.exists():
            candidate = store.root / source
            if candidate.exists():
                source = candidate
        raw_text = source.read_text(encoding="utf-8")
        parsed = loads_yaml(raw_text)
        if INHERIT_KEY in parsed:
            text = dump_yaml(resolve_inheritance(source))
        else:
            text = raw_text
        name = name or source.stem
        source_path = store.rel(source)
    if not name:
        raise ValueError("config name must not be empty")
    sha = text_sha256(text)
    version, created = store.insert_config(name, sha, text, source_path, message)
    snapshot = (
        store.root
        / "configs"
        / "versions"
        / name
        / f"v{version.version:03d}_{sha[:8]}.yaml"
    )
    if not snapshot.exists():
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(text, encoding="utf-8")
    return version, created


def resolve_config(
    store: Store,
    config: str | Path | dict[str, Any] | ConfigVersion,
    name: str | None = None,
) -> ConfigVersion:
    """Accept a path, a mapping, a config ref or a version and return the version.

    This is the single entry point used by the tracker so a run always points at
    an immutable config version.
    """
    if isinstance(config, ConfigVersion):
        return config
    if isinstance(config, dict):
        return add(store, config, name=name or "adhoc")[0]
    candidate = Path(config)
    looks_like_path = (
        candidate.is_absolute()
        or candidate.exists()
        or candidate.suffix.lower() in {".yaml", ".yml"}
        or "/" in str(config)
    )
    if looks_like_path:
        if not candidate.is_absolute() and not candidate.exists():
            candidate = store.root / candidate
        if candidate.exists():
            return add(store, candidate)[0]
        raise FileNotFoundError(f"config file not found: {config}")
    return store.resolve_config_ref(str(config))


def diff(store: Store, a_ref: str, b_ref: str) -> list[dict[str, Any]]:
    """Diff two config versions on their flattened keys.

    Returns one ``{"key", "old", "new"}`` dict per differing key. A key present
    on one side only carries ``None`` on the other side.
    """
    first = store.resolve_config_ref(a_ref)
    second = store.resolve_config_ref(b_ref)
    flat_first = flatten(loads_yaml(first.yaml_text))
    flat_second = flatten(loads_yaml(second.yaml_text))
    changes: list[dict[str, Any]] = []
    for key in sorted(set(flat_first) | set(flat_second)):
        old = flat_first.get(key)
        new = flat_second.get(key)
        if old != new:
            changes.append({"key": key, "old": old, "new": new})
    return changes


def restore(
    store: Store,
    checkpoint_ref: str,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write the config that produced a checkpoint and report its dataset refs.

    Args:
        store: Project store.
        checkpoint_ref: Checkpoint id, path, run id prefix or alias.
        out_path: Destination; defaults to
            ``configs/restored/<run_id[:8]>.yaml``.

    Returns:
        ``{"config_path", "config_ref", "run_id", "datasets"}`` where
        ``datasets`` maps each role to its dataset version ref.
    """
    checkpoint = store.resolve_checkpoint(str(checkpoint_ref))
    run = store.get_run(checkpoint.run_id)
    config = run.config
    if config is not None:
        text = config.yaml_text
        config_ref: str | None = config.ref
    else:
        stored = store.abs(checkpoint.path) / "config.yaml"
        if not stored.exists():
            raise FileNotFoundError(
                f"checkpoint {checkpoint.path!r} has no config and run {run.id} references no config version"
            )
        text = stored.read_text(encoding="utf-8")
        config_ref = None

    target = (
        Path(out_path)
        if out_path is not None
        else Path("configs") / "restored" / f"{run.id[:8]}.yaml"
    )
    if not target.is_absolute():
        target = store.root / target
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return {
        "config_path": store.rel(target),
        "config_ref": config_ref,
        "run_id": run.id,
        "datasets": {role: version.ref for role, version in run.datasets.items()},
    }
