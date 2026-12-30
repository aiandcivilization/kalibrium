"""Lightweight delta-compressed dataset versioning without full duplication.

Inspired by DuckLake / Delta Lake / PyArrow Content-Defined Chunking (CDC):
- Base snapshots are stored as Zstd-compressed Parquet (with CDC enabled when
  the installed PyArrow supports it).
- Subsequent versions store ONLY the minimal delta:
  * **column-only delta** (`cols_added.parquet`): when only feature columns are
    added/removed on identical keys, stores only keys + new columns.
  * **row-level keyed delta** (`added_changed.parquet` + `removed_keys.parquet`):
    stores only inserted/updated rows and deleted keys.
- **Auto-compaction** writes a new full base snapshot when a delta reaches
  ``compaction_ratio * full_bytes`` (default 0.60) or when the replay chain
  exceeds ``max_chain`` (default 10).
- Every materialized load verifies ``dataset_digest(df) == manifest.digest``.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from kalibrium.datasets import _dtype_changes, _series_equal
from kalibrium.hashing import dataset_digest

DEFAULT_COMPACTION_RATIO = 0.60
DEFAULT_MAX_CHAIN = 10


class DeltaManifest(BaseModel):
    """Immutable metadata describing one full or delta dataset snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_name: str
    version: int = Field(ge=1)
    storage_mode: Literal["full", "col_delta", "row_delta"]
    digest: str
    base_version: int = Field(ge=1)
    parent_version: int | None = None
    chain_depth: int = Field(ge=0)
    key_columns: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    columns_added: list[str] = Field(default_factory=list)
    columns_removed: list[str] = Field(default_factory=list)
    dtype_changes: dict[str, str] = Field(default_factory=dict)
    n_rows: int = Field(ge=0)
    added_rows: int = Field(default=0, ge=0)
    removed_rows: int = Field(default=0, ge=0)
    changed_rows: int = Field(default=0, ge=0)
    stored_bytes: int = Field(ge=0)
    full_estimated_bytes: int = Field(ge=0)
    savings_ratio: float = Field(ge=0.0, le=1.0)
    message: str = ""
    created_at: str


class DeltaCommitResult(BaseModel):
    """Outcome returned by ``commit_delta_version``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest: DeltaManifest
    created: bool
    compacted: bool = False
    snapshot_dir: str


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _dataset_dir(store_root: Path, name: str) -> Path:
    return Path(store_root) / name


def _version_dir(store_root: Path, name: str, version: int) -> Path:
    return _dataset_dir(store_root, name) / f"v{version:04d}"


def _write_parquet_zstd(df: pl.DataFrame, path: Path) -> int:
    """Write Parquet atomically with Zstandard compression and PyArrow CDC when supported."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = df.to_arrow()
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        try:
            pq.write_table(
                table,
                tmp_path,
                compression="zstd",
                write_statistics=True,
                use_content_defined_chunking=True,
            )
        except TypeError:
            pq.write_table(
                table,
                tmp_path,
                compression="zstd",
                write_statistics=True,
            )
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return int(path.stat().st_size)


def _estimate_full_zstd_bytes(df: pl.DataFrame, tmp_path: Path) -> int:
    """Write candidate full Zstd snapshot to measure exact byte baseline."""
    return _write_parquet_zstd(df, tmp_path)


def _dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _write_manifest(snap_dir: Path, manifest: DeltaManifest) -> None:
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )


def _read_manifest(snap_dir: Path) -> DeltaManifest:
    return DeltaManifest.model_validate_json(
        (snap_dir / "manifest.json").read_text(encoding="utf-8")
    )


def list_delta_versions(store_root: str | Path, name: str) -> list[DeltaManifest]:
    """List all committed delta/full manifests for ``name`` in version order."""
    ds_dir = _dataset_dir(Path(store_root), name)
    if not ds_dir.exists():
        return []
    manifests: list[DeltaManifest] = []
    for child in sorted(ds_dir.iterdir()):
        mf = child / "manifest.json"
        if child.is_dir() and mf.is_file():
            manifests.append(_read_manifest(child))
    manifests.sort(key=lambda m: m.version)
    return manifests


def _validate_unique_keys(df: pl.DataFrame, keys: list[str], label: str) -> None:
    missing = [k for k in keys if k not in df.columns]
    if missing:
        raise ValueError(f"missing key column(s) {missing} in {label}")
    if df.height > 0:
        dup = df.select(pl.struct(keys).is_duplicated()).to_series()
        if bool(dup.any()):
            raise ValueError(
                f"duplicate keys found in {label} on {keys}: {int(dup.sum())} rows"
            )


def _compute_row_and_col_changes(
    parent: pl.DataFrame,
    head: pl.DataFrame,
    keys: list[str],
) -> tuple[pl.DataFrame, pl.DataFrame, int, int, int, bool]:
    """Compare parent vs head on ``keys``.

    Returns ``(added_changed_df, removed_keys_df, n_added, n_removed, n_changed, col_only)``.
    """
    shared = [c for c in parent.columns if c in head.columns and c not in keys]
    left = parent.select([*keys, *shared]).rename({c: f"{c}__p" for c in shared})
    right = head.select([*keys, *shared]).rename({c: f"{c}__h" for c in shared})
    merged = left.join(right, on=keys, how="full", nulls_equal=True, coalesce=True)

    p_keys = parent.select(keys).with_columns(pl.lit(True).alias("__in_p"))
    h_keys = head.select(keys).with_columns(pl.lit(True).alias("__in_h"))
    presence = p_keys.join(h_keys, on=keys, how="full", nulls_equal=True, coalesce=True)
    in_p = presence["__in_p"].fill_null(False)
    in_h = presence["__in_h"].fill_null(False)
    added_mask = ~in_p & in_h
    removed_mask = in_p & ~in_h
    n_added = int(added_mask.sum())
    n_removed = int(removed_mask.sum())

    both_mask = in_p & in_h
    if shared:
        aligned = presence.join(
            merged, on=keys, how="left", nulls_equal=True, coalesce=True
        )
        diff_mask = pl.Series("diff", np.zeros(aligned.height, dtype=bool))
        for col in shared:
            eq = _series_equal(aligned[f"{col}__p"], aligned[f"{col}__h"])
            diff_mask = diff_mask | (~eq & both_mask)
        changed_keys_df = aligned.filter(diff_mask).select(keys)
    else:
        changed_keys_df = head.head(0).select(keys)
    n_changed = int(changed_keys_df.height)

    col_only = (
        n_added == 0
        and n_removed == 0
        and n_changed == 0
        and not _dtype_changes(parent, head)
    )
    if col_only:
        return head.head(0), head.head(0).select(keys), 0, 0, 0, True

    added_keys_df = presence.filter(added_mask).select(keys)
    removed_keys_df = presence.filter(removed_mask).select(keys)
    ac_keys = pl.concat([added_keys_df, changed_keys_df], how="vertical")
    added_changed_df = head.join(ac_keys, on=keys, how="semi", nulls_equal=True)
    return added_changed_df, removed_keys_df, n_added, n_removed, n_changed, False


def _save_full_snapshot(
    snap_dir: Path,
    df: pl.DataFrame,
    meta: dict[str, object],
    *,
    full_bytes_override: int | None = None,
) -> DeltaManifest:
    full_path = snap_dir / "data.parquet"
    stored_bytes = (
        full_bytes_override
        if full_bytes_override is not None and full_path.exists()
        else _write_parquet_zstd(df, full_path)
    )
    version = int(meta["version"])  # type: ignore[arg-type]
    manifest = DeltaManifest(
        dataset_name=str(meta["name"]),
        version=version,
        storage_mode="full",
        digest=str(meta["digest"]),
        base_version=version,
        parent_version=meta["parent_version"],  # type: ignore[arg-type]
        chain_depth=0,
        key_columns=list(meta["keys"]),  # type: ignore[arg-type]
        columns=list(df.columns),
        n_rows=df.height,
        stored_bytes=stored_bytes,
        full_estimated_bytes=stored_bytes,
        savings_ratio=0.0,
        message=str(meta["message"]),
        created_at=_utc_now(),
    )
    _write_manifest(snap_dir, manifest)
    return manifest


def _cleanup_dir(path: Path) -> None:
    if path.exists():
        for f in sorted(path.rglob("*"), reverse=True):
            if f.is_file():
                f.unlink()
            else:
                f.rmdir()
        path.rmdir()


def _stage_delta_files(
    delta_tmp: Path,
    df: pl.DataFrame,
    parent_df: pl.DataFrame,
    use_keys: list[str],
) -> tuple[Literal["col_delta", "row_delta"], int, int, int, int, list[str]]:
    cols_added = [c for c in df.columns if c not in parent_df.columns]
    added_changed_df, removed_keys_df, n_add, n_rem, n_chg, col_only = (
        _compute_row_and_col_changes(parent_df, df, use_keys)
    )
    delta_tmp.mkdir(parents=True, exist_ok=True)
    if col_only:
        mode: Literal["col_delta", "row_delta"] = "col_delta"
    else:
        mode = "row_delta"
        _write_parquet_zstd(added_changed_df, delta_tmp / "added_changed.parquet")
        if n_rem > 0:
            _write_parquet_zstd(removed_keys_df, delta_tmp / "removed_keys.parquet")
    if cols_added:
        _write_parquet_zstd(
            df.select([*use_keys, *cols_added]), delta_tmp / "cols_added.parquet"
        )
    return mode, _dir_bytes(delta_tmp), n_add, n_rem, n_chg, cols_added


def _commit_as_full(
    snap_dir: Path,
    df: pl.DataFrame,
    meta: dict[str, object],
    *,
    compacted: bool,
    full_bytes: int | None = None,
) -> DeltaCommitResult:
    manifest = _save_full_snapshot(snap_dir, df, meta, full_bytes_override=full_bytes)
    return DeltaCommitResult(
        manifest=manifest, created=True, compacted=compacted, snapshot_dir=str(snap_dir)
    )


def commit_delta_version(
    store_root: str | Path,
    name: str,
    df: pl.DataFrame,
    *,
    key_columns: list[str] | None = None,
    message: str = "",
    compaction_ratio: float = DEFAULT_COMPACTION_RATIO,
    max_chain: int = DEFAULT_MAX_CHAIN,
) -> DeltaCommitResult:
    """Commit ``df`` as an immutable full or delta-compressed dataset version.

    Identical content (same order-insensitive digest) is a no-op.
    """
    root = Path(store_root)
    keys = list(key_columns or [])
    if keys:
        _validate_unique_keys(df, keys, f"{name}:head")

    digest = dataset_digest(df)
    history = list_delta_versions(root, name)
    for m in history:
        if m.digest == digest:
            return DeltaCommitResult(
                manifest=m,
                created=False,
                compacted=False,
                snapshot_dir=str(_version_dir(root, name, m.version)),
            )

    if not history:
        meta = {
            "name": name,
            "version": 1,
            "digest": digest,
            "keys": keys,
            "parent_version": None,
            "message": message,
        }
        return _commit_as_full(_version_dir(root, name, 1), df, meta, compacted=False)

    parent_m = history[-1]
    next_ver = parent_m.version + 1
    snap_dir = _version_dir(root, name, next_ver)
    snap_dir.mkdir(parents=True, exist_ok=True)
    full_tmp = snap_dir / "data.parquet"
    full_bytes = _estimate_full_zstd_bytes(df, full_tmp)
    use_keys = keys or list(parent_m.key_columns)
    meta = {
        "name": name,
        "version": next_ver,
        "digest": digest,
        "keys": use_keys,
        "parent_version": parent_m.version,
        "message": message,
    }
    can_delta = (
        bool(use_keys)
        and parent_m.chain_depth < max_chain
        and all(k in df.columns for k in use_keys)
        and all(k in parent_m.columns for k in use_keys)
    )
    if not can_delta:
        return _commit_as_full(
            snap_dir, df, meta, compacted=True, full_bytes=full_bytes
        )

    parent_df = load_delta_version(root, name, parent_m.version)
    cols_removed = [c for c in parent_df.columns if c not in df.columns]
    dt_changes = _dtype_changes(parent_df, df)
    delta_tmp = snap_dir / "_delta_stage"
    mode, delta_bytes, n_add, n_rem, n_chg, cols_added = _stage_delta_files(
        delta_tmp, df, parent_df, use_keys
    )
    if full_bytes > 0 and delta_bytes >= compaction_ratio * full_bytes:
        _cleanup_dir(delta_tmp)
        return _commit_as_full(
            snap_dir, df, meta, compacted=True, full_bytes=full_bytes
        )

    full_tmp.unlink(missing_ok=True)
    for f in list(delta_tmp.iterdir()):
        f.replace(snap_dir / f.name)
    delta_tmp.rmdir()

    savings = (
        round(max(0.0, 1.0 - (delta_bytes / full_bytes)), 4) if full_bytes > 0 else 0.0
    )
    manifest = DeltaManifest(
        dataset_name=name,
        version=next_ver,
        storage_mode=mode,
        digest=digest,
        base_version=parent_m.base_version,
        parent_version=parent_m.version,
        chain_depth=parent_m.chain_depth + 1,
        key_columns=use_keys,
        columns=list(df.columns),
        columns_added=cols_added,
        columns_removed=cols_removed,
        dtype_changes=dt_changes,
        n_rows=df.height,
        added_rows=n_add,
        removed_rows=n_rem,
        changed_rows=n_chg,
        stored_bytes=delta_bytes,
        full_estimated_bytes=full_bytes,
        savings_ratio=savings,
        message=message,
        created_at=_utc_now(),
    )
    _write_manifest(snap_dir, manifest)
    return DeltaCommitResult(
        manifest=manifest, created=True, compacted=False, snapshot_dir=str(snap_dir)
    )


def _apply_delta(
    current: pl.DataFrame, m: DeltaManifest, snap_dir: Path
) -> pl.DataFrame:
    """Apply one ``col_delta`` or ``row_delta`` step on top of its parent DataFrame."""
    keys = m.key_columns
    out = current
    if m.columns_removed:
        drop_cols = [c for c in m.columns_removed if c in out.columns]
        if drop_cols:
            out = out.drop(drop_cols)

    if m.storage_mode == "col_delta":
        cols_file = snap_dir / "cols_added.parquet"
        if cols_file.exists():
            extra = pl.read_parquet(cols_file)
            out = out.join(extra, on=keys, how="left", nulls_equal=True, coalesce=True)
        return out.select(m.columns)

    rem_file = snap_dir / "removed_keys.parquet"
    if rem_file.exists():
        rem_keys = pl.read_parquet(rem_file)
        out = out.join(rem_keys, on=keys, how="anti", nulls_equal=True)

    ac_file = snap_dir / "added_changed.parquet"
    if ac_file.exists():
        ac = pl.read_parquet(ac_file)
        if ac.height > 0:
            out = out.join(ac.select(keys), on=keys, how="anti", nulls_equal=True)
            shared_cols = [c for c in out.columns if c in ac.columns]
            out = pl.concat(
                [out.select(shared_cols), ac.select(shared_cols)],
                how="vertical_relaxed",
            )

    cols_file = snap_dir / "cols_added.parquet"
    if cols_file.exists():
        extra = pl.read_parquet(cols_file)
        existing_extra = [
            c for c in extra.columns if c not in keys and c in out.columns
        ]
        if existing_extra:
            out = out.drop(existing_extra)
        out = out.join(extra, on=keys, how="left", nulls_equal=True, coalesce=True)

    return out.select(m.columns)


def load_delta_version(
    store_root: str | Path,
    name: str,
    version: int | None = None,
    *,
    verify_digest: bool = True,
) -> pl.DataFrame:
    """Reconstruct any dataset version from its nearest base + delta chain."""
    root = Path(store_root)
    history = list_delta_versions(root, name)
    if not history:
        raise FileNotFoundError(
            f"no delta versions found for dataset {name!r} under {root}"
        )
    by_ver = {m.version: m for m in history}
    target = history[-1] if version is None else by_ver.get(version)
    if target is None:
        raise KeyError(f"version v{version} not found for dataset {name!r}")

    chain: list[DeltaManifest] = []
    cur: DeltaManifest | None = target
    while cur is not None:
        chain.append(cur)
        if cur.storage_mode == "full":
            break
        cur = by_ver.get(cur.parent_version) if cur.parent_version is not None else None
    chain.reverse()

    base = chain[0]
    df = pl.read_parquet(_version_dir(root, name, base.version) / "data.parquet")
    for step in chain[1:]:
        df = _apply_delta(df, step, _version_dir(root, name, step.version))

    if verify_digest:
        got = dataset_digest(df)
        if got != target.digest:
            raise ValueError(
                f"integrity mismatch loading {name}@v{target.version}: "
                f"expected digest {target.digest}, got {got}"
            )
    return df


def compact_delta_chain(
    store_root: str | Path,
    name: str,
    *,
    message: str = "compacted base snapshot",
) -> DeltaManifest:
    """Materialize the latest version and save it as a fresh full Zstd base snapshot."""
    root = Path(store_root)
    history = list_delta_versions(root, name)
    if not history:
        raise FileNotFoundError(f"no delta versions found for dataset {name!r}")
    latest = history[-1]
    if latest.storage_mode == "full":
        return latest
    df = load_delta_version(root, name, latest.version, verify_digest=True)
    next_ver = latest.version + 1
    snap_dir = _version_dir(root, name, next_ver)
    return _save_full_snapshot(
        snap_dir,
        df,
        {
            "name": name,
            "version": next_ver,
            "digest": latest.digest,
            "keys": list(latest.key_columns),
            "parent_version": latest.version,
            "message": message,
        },
    )


def export_ducklake_manifest(
    store_root: str | Path, name: str, out_path: str | Path | None = None
) -> Path:
    """Write a DuckLake-inspired JSON catalog manifest summarizing all snapshots and savings."""
    root = Path(store_root)
    manifests = list_delta_versions(root, name)
    if not manifests:
        raise FileNotFoundError(f"no delta versions found for dataset {name!r}")
    total_stored = sum(m.stored_bytes for m in manifests)
    total_full = sum(m.full_estimated_bytes for m in manifests)
    payload = {
        "format": "kalibrium-delta-manifest-v1",
        "dataset": name,
        "versions_count": len(manifests),
        "total_stored_bytes": total_stored,
        "total_full_equivalent_bytes": total_full,
        "overall_savings_ratio": round(max(0.0, 1.0 - (total_stored / total_full)), 4)
        if total_full > 0
        else 0.0,
        "snapshots": [m.model_dump() for m in manifests],
    }
    target = (
        Path(out_path)
        if out_path
        else _dataset_dir(root, name) / "ducklake_manifest.json"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


__all__ = [
    "DeltaCommitResult",
    "DeltaManifest",
    "commit_delta_version",
    "compact_delta_chain",
    "export_ducklake_manifest",
    "list_delta_versions",
    "load_delta_version",
]
