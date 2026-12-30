"""Dataset versions: content-addressed snapshots, loading, diff and checkout.

A version is immutable. Its identity is the order-insensitive content digest of
:mod:`kalibrium.hashing`; the stored parquet file is a byte-addressable copy under
``data/datasets/<name>/vNNN_<digest8>.parquet``. Re-committing the exact same
rows is a no-op.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from kalibrium.hashing import dataset_digest, file_sha256, row_hashes
from kalibrium.ontology import DatasetVersion, DiffSummary

if TYPE_CHECKING:
    from kalibrium.store import Store

REL_TOL = 1e-9
ABS_TOL = 1e-12
_SAMPLE_ORDER = ("+", "-", "~")
DEFAULT_PARQUET_ROW_GROUP_SIZE = 65_536


# -- reading & writing -----------------------------------------------------
def write_parquet_atomic(
    df: pl.DataFrame,
    path: str | Path,
    *,
    compression: str = "zstd",
    statistics: bool = True,
    row_group_size: int | None = DEFAULT_PARQUET_ROW_GROUP_SIZE,
    dictionary_encoding: bool = False,
) -> Path:
    """Write a Parquet file atomically with Zstd compression and statistics.

    Uses a sibling temporary file and ``os.replace`` so an interrupted write
    never leaves a truncated/corrupted Parquet file on disk.

    Args:
        df: Frame to write.
        path: Destination Parquet path.
        compression: Codec passed to Polars/PyArrow (default ``"zstd"``).
        statistics: Whether to emit column min/max statistics for row-group
            pruning (default ``True``).
        row_group_size: Target rows per row group (default ``65_536``) so
            predicate pushdown can skip non-matching slices.
        dictionary_encoding: When ``True``, write via PyArrow with dictionary
            encoding enabled (smaller & faster on tall long-format tables with
            repeated strings or rounded floats, e.g. multi-NWP grids). Leave
            ``False`` (default) for Polars native Rust speed on wide feature
            matrices.

    Returns:
        The destination ``Path``.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        if dictionary_encoding:
            import pyarrow.parquet as pq

            pq.write_table(
                df.to_arrow(),
                tmp_path,
                compression=compression,
                compression_level=3 if compression == "zstd" else None,
                use_dictionary=True,
                write_statistics=statistics,
                row_group_size=row_group_size,
            )
        else:
            df.write_parquet(
                tmp_path,
                compression=compression,  # type: ignore[arg-type]
                statistics=statistics,
                row_group_size=row_group_size,
            )
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _sniff_separator(path: Path) -> str:
    """Return ``;`` or ``,`` by counting delimiters on the first line."""
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        header = handle.readline()
    return ";" if header.count(";") > header.count(",") else ","


def _normalize_columns(columns: Sequence[str] | None) -> list[str] | None:
    if columns is None:
        return None
    return list(dict.fromkeys(col for col in columns if col))


def scan_table(path: str | Path, columns: Sequence[str] | None = None) -> pl.LazyFrame:
    """Return a lazy scan over a Parquet or CSV/TSV file with column validation.

    Uses Polars native ``collect_schema()`` for Parquet files so schema checks
    and projection/predicate pushdown stay in Rust without importing PyArrow.

    Args:
        path: File to scan.
        columns: Optional subset of column names to project.

    Returns:
        A ``polars.LazyFrame`` ready for filter/select pushdown.

    Raises:
        ValueError: When the extension is unsupported or a requested column is
            missing.
    """
    table = Path(path)
    suffix = table.suffix.lower()
    cols = _normalize_columns(columns)
    if suffix in {".parquet", ".pq"}:
        lf = pl.scan_parquet(table, use_statistics=True)
        if cols is not None:
            schema_cols = lf.collect_schema().names()
            missing = [col for col in cols if col not in schema_cols]
            if missing:
                raise ValueError(
                    f"missing column(s) {missing!r} in {table}; available: {schema_cols}"
                )
            read_cols = cols if cols else (schema_cols[:1] if schema_cols else None)
            if read_cols is not None:
                lf = lf.select(read_cols)
        return lf
    if suffix in {".csv", ".txt", ".tsv"}:
        separator = "\t" if suffix == ".tsv" else _sniff_separator(table)
        lf = pl.scan_csv(table, separator=separator, encoding="utf8")
        if cols:
            header = lf.collect_schema().names()
            requested = set(cols)
            selected = [name for name in header if name in requested]
            if not selected:
                raise ValueError(
                    f"none of the requested columns {cols!r} are present in {table}"
                )
            lf = lf.select(selected)
        return lf
    raise ValueError(f"unsupported table format {suffix!r} for {table}")


def read_table(path: str | Path, columns: Sequence[str] | None = None) -> pl.DataFrame:
    """Read a CSV (``;`` or ``,`` separator) or a parquet file.

    Purpose: Support column projection at the I/O boundary so summary/split
    commands avoid materializing unused wide columns (e.g. text columns).
    Logic: For parquet files, delegate to :func:`scan_table` (Polars native
    ``collect_schema()`` + projection pushdown) and collect.

    Args:
        path: File to read.
        columns: Optional subset of column names to load.

    Returns:
        The frame as read by polars.

    Raises:
        ValueError: When the extension is not a supported table format or a
            requested column is missing.
    """
    table = Path(path)
    suffix = table.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return scan_table(table, columns=columns).collect()
    cols = _normalize_columns(columns)
    if suffix in {".csv", ".txt", ".tsv"}:
        separator = "\t" if suffix == ".tsv" else _sniff_separator(table)
        if cols:
            header = pl.read_csv(
                table,
                separator=separator,
                encoding="utf-8-sig",
                n_rows=0,
            ).columns
            requested = set(cols)
            selected = [name for name in header if name in requested]
            if not selected:
                raise ValueError(
                    f"none of the requested columns {cols!r} are present in {table}"
                )
            return pl.read_csv(
                table,
                separator=separator,
                encoding="utf-8-sig",
                columns=selected,
            )
        return pl.read_csv(table, separator=separator, encoding="utf-8-sig")
    raise ValueError(f"unsupported table format {suffix!r} for {table}")


# -- profiling -------------------------------------------------------------
def _label(value: Any) -> str:
    """Return a stable string label for a column value."""
    if value is None:
        return "None"
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return "NaN"
    if isinstance(value, (np.integer,)):
        return str(int(value))
    if isinstance(value, (np.floating,)):
        number = float(value)
        return str(int(number)) if number.is_integer() else str(number)
    if isinstance(value, (np.bool_,)):
        return str(bool(value))
    return str(value)


def _missing_label(value: Any) -> str:
    """Return the label used for a missing cell value."""
    return "NaN" if value is None else _label(value)


def _scalar(value: Any) -> Any:
    """Convert a numpy/polars scalar to a JSON-friendly Python value."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return None if np.isnan(number) else number
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, float):
        return None if np.isnan(value) else value
    return value


def _distribution(series: pl.Series) -> dict[str, int]:
    """Return a label -> count mapping, sorted by label."""
    pairs = [
        (_missing_label(key), int(count))
        for key, count in Counter(series.to_list()).items()
    ]
    return dict(sorted(pairs, key=lambda pair: pair[0]))


def _column_profile(series: pl.Series) -> dict[str, Any]:
    """Describe one column: dtype, null rate, cardinality and summary stats."""
    n_rows = series.len()
    info: dict[str, Any] = {
        "dtype": str(series.dtype),
        "null_pct": (
            round(float(series.null_count() / n_rows) * 100.0, 4)
            if n_rows
            else float("nan")
        ),
        "n_unique": int(series.drop_nulls().n_unique()),
    }
    if series.dtype.is_numeric() and series.dtype != pl.Boolean:
        info["min"] = _scalar(series.min())
        info["max"] = _scalar(series.max())
        info["mean"] = _scalar(series.mean())
    else:
        counts = Counter(series.to_list())
        top = sorted(counts.items(), key=lambda item: -item[1])[:5]
        info["top_values"] = [
            {"value": _missing_label(key), "count": int(count)} for key, count in top
        ]
    return info


def _to_datetime(series: pl.Series) -> pl.Series:
    """Convert a column to polars Datetime, nulling unparseable values."""
    if isinstance(series.dtype, pl.Datetime):
        return series
    if series.dtype == pl.Date:
        return series.cast(pl.Datetime)
    if series.dtype in (pl.String, pl.Categorical):
        return series.cast(pl.String).str.to_datetime(strict=False)
    return series.cast(pl.Datetime, strict=False)


def profile(
    df: pl.DataFrame,
    target_column: str | None = None,
    date_column: str | None = None,
) -> dict[str, Any]:
    """Profile a dataset for storage and for the dataset log.

    Args:
        df: Frame to profile.
        target_column: Optional label column; its distribution is reported.
        date_column: Optional date column; its range and monthly row counts are
            reported.

    Returns:
        A JSON-serialisable profile dict.
    """
    result: dict[str, Any] = {
        "n_rows": df.height,
        "n_cols": df.width,
        "columns": {str(name): _column_profile(df[name]) for name in df.columns},
    }
    if target_column and target_column in df.columns:
        result["target"] = {
            "column": target_column,
            "distribution": _distribution(df[target_column]),
        }
    if date_column and date_column in df.columns:
        dates = _to_datetime(df[date_column])
        months = dates.dt.strftime("%Y-%m")
        month_counts = Counter(value for value in months.to_list() if value is not None)
        result["date"] = {
            "column": date_column,
            "min": _scalar(dates.min()),
            "max": _scalar(dates.max()),
            "rows_per_month": {
                str(key): int(value) for key, value in sorted(month_counts.items())
            },
        }
    return result


# -- versioning ------------------------------------------------------------
def _check_columns(
    df: pl.DataFrame, columns: list[str] | tuple[str, ...], kind: str
) -> list[str]:
    """Validate that every requested column exists and return it as a list."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"{kind} column(s) {missing} are missing from the dataset; columns are {list(df.columns)}"
        )
    return list(columns)


def _column_schema(df: pl.DataFrame) -> str:
    """Return the ``[{"name": ..., "dtype": ...}]`` JSON stored in SQLite."""
    return json.dumps(
        [{"name": str(name), "dtype": str(df[name].dtype)} for name in df.columns]
    )


def add_version(
    store: Store,
    name: str,
    path: str | Path,
    key_columns: list[str] | None = None,
    target_column: str | None = None,
    date_column: str | None = None,
    message: str | None = None,
) -> tuple[DatasetVersion, bool]:
    """Commit a table as a new immutable dataset version.

    Identical content (same digest) is a no-op: the existing version is returned
    with ``created=False``.

    Args:
        store: Project store.
        name: Dataset name (``train``, ``test``...).
        path: CSV or parquet file to commit.
        key_columns: Optional business key used by the keyed diff.
        target_column: Optional label column.
        date_column: Optional date column.
        message: Optional human note stored on the version.

    Returns:
        ``(dataset_version, created)``.
    """
    source = Path(path)
    if not source.exists() and not source.is_absolute():
        source = store.root / source
    if not source.exists():
        raise FileNotFoundError(f"dataset source not found: {path}")
    source = source.resolve()

    df = read_table(source)
    if key_columns:
        _check_columns(df, key_columns, "key")
    if target_column:
        _check_columns(df, [target_column], "target")
    if date_column:
        _check_columns(df, [date_column], "date")

    digest = dataset_digest(df)
    dataset = store.get_or_create_dataset(
        name,
        key_columns=key_columns,
        target_column=target_column,
        date_column=date_column,
    )
    existing = store.find_dataset_version_by_digest(dataset.id, digest)
    if existing is not None:
        return existing, False

    previous = store.list_dataset_versions(name)
    version_number = (previous[-1].version + 1) if previous else 1
    relative = (
        Path("data") / "datasets" / name / f"v{version_number:03d}_{digest[:8]}.parquet"
    )
    target = store.root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(
            f"{target} already exists but is not registered; remove it or use another name"
        )

    write_parquet_atomic(df, target)
    dataset_profile = profile(
        df,
        target_column=target_column or dataset.target_column,
        date_column=date_column or dataset.date_column,
    )
    values: dict[str, Any] = {
        "dataset_id": dataset.id,
        "version": version_number,
        "digest": digest,
        "file_sha256": file_sha256(target),
        "n_rows": df.height,
        "n_cols": df.width,
        "schema_json": _column_schema(df),
        "profile_json": json.dumps(dataset_profile, ensure_ascii=False),
        "path": store.rel(target),
        "source_path": store.rel(source),
        "parent_id": previous[-1].id if previous else None,
        "message": message,
    }
    return store.insert_dataset_version(values), True


def _read_version(
    store: Store, version: DatasetVersion, columns: Sequence[str] | None = None
) -> pl.DataFrame:
    """Read the stored parquet file of one version, optionally projecting columns."""
    return read_table(store.abs(version.path), columns=columns)


def load(store: Store, ref: str, columns: Sequence[str] | None = None) -> pl.DataFrame:
    """Load a dataset version by ``name``, ``name@v2`` or ``name@<digest>``."""
    version = store.resolve_dataset_ref(ref)
    return _read_version(store, version, columns=columns)


def checkout(store: Store, ref: str, out_path: str | Path) -> Path:
    """Write one dataset version to a CSV or parquet file and return the path."""
    frame = load(store, ref)
    target = Path(out_path)
    if not target.is_absolute():
        target = store.root / target
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() in {".parquet", ".pq"}:
        write_parquet_atomic(frame, target)
    elif target.suffix.lower() in {".csv", ".txt", ".tsv"}:
        separator = "\t" if target.suffix.lower() == ".tsv" else ","
        frame.write_csv(target, separator=separator)
    else:
        raise ValueError(f"unsupported checkout format {target.suffix!r}")
    return target


# -- diff ------------------------------------------------------------------
def _series_equal(left: pl.Series, right: pl.Series) -> pl.Series:
    """Return a boolean mask: values equal within tolerance, null == null."""
    if left.dtype.is_numeric() and right.dtype.is_numeric():
        first = left.cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy()
        second = right.cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy()
        return pl.Series(
            "equal",
            np.isclose(first, second, rtol=REL_TOL, atol=ABS_TOL, equal_nan=True),
        )
    both_null = left.is_null() & right.is_null()
    if left.dtype == right.dtype:
        equal = (left == right).fill_null(False)
    else:
        equal = pl.Series(
            "equal",
            [
                str(a) == str(b)
                for a, b in zip(left.to_list(), right.to_list(), strict=False)
            ],
            dtype=pl.Boolean,
        )
    return (equal | both_null).fill_null(False)


def _balanced_picks(
    buckets: dict[str, np.ndarray], limit: int
) -> list[tuple[str, int]]:
    """Pick at most ``limit`` rows, spread evenly across non-empty change buckets."""
    if limit <= 0:
        return []
    available = {
        change: [int(value) for value in buckets.get(change, [])]
        for change in _SAMPLE_ORDER
    }
    available = {change: values for change, values in available.items() if values}
    if not available:
        return []
    quota = max(1, limit // len(available))
    picks: list[tuple[str, int]] = []
    for change in _SAMPLE_ORDER:
        picks.extend((change, value) for value in available.get(change, [])[:quota])
    cursor = {change: min(quota, len(values)) for change, values in available.items()}
    while len(picks) < limit:
        progressed = False
        for change in _SAMPLE_ORDER:
            values = available.get(change, [])
            if cursor.get(change, 0) < len(values):
                picks.append((change, values[cursor[change]]))
                cursor[change] += 1
                progressed = True
                if len(picks) >= limit:
                    break
        if not progressed:
            break
    return picks[:limit]


def _sample_frame(
    base: pl.DataFrame,
    head: pl.DataFrame,
    column_order: list[str],
    picks: list[tuple[str, int]],
    changed_columns: dict[int, list[str]],
) -> pl.DataFrame:
    """Build the ``+`` / ``-`` / ``~`` sample frame from picked row positions."""
    rows: list[pl.DataFrame] = []
    for change, position in picks:
        source = head if change in {"+", "~"} else base
        present = [column for column in column_order if column in source.columns]
        missing = [column for column in column_order if column not in source.columns]
        row = source.select(present).slice(position, 1)
        if missing:
            row = row.with_columns([pl.lit(None).alias(column) for column in missing])
        row = row.with_columns(
            pl.lit(change).alias("_change"),
            pl.lit(
                ",".join(changed_columns.get(position, [])) if change == "~" else ""
            ).alias("_changed_columns"),
        )
        rows.append(row.select([*column_order, "_change", "_changed_columns"]))
    if not rows:
        return pl.DataFrame(
            schema={
                **{column: pl.Null for column in column_order},
                "_change": pl.String,
                "_changed_columns": pl.String,
            }
        )
    return pl.concat(rows, how="vertical_relaxed")


def _dtype_changes(base: pl.DataFrame, head: pl.DataFrame) -> dict[str, str]:
    """Return ``col -> "old -> new"`` for shared columns whose dtype changed."""
    changes: dict[str, str] = {}
    for column in base.columns:
        if column not in head.columns:
            continue
        old, new = str(base[column].dtype), str(head[column].dtype)
        if old != new:
            changes[str(column)] = f"{old} -> {new}"
    return changes


def _keyed_diff(
    base: pl.DataFrame,
    head: pl.DataFrame,
    keys: list[str],
    base_ref: str,
    head_ref: str,
    target_column: str | None,
    sample_rows: int,
) -> tuple[DiffSummary, pl.DataFrame]:
    """Outer-merge diff on business keys (datacompy style)."""
    for label, frame in (("base", base), ("head", head)):
        duplicated = frame.select(pl.struct(keys).is_duplicated()).to_series()
        if bool(duplicated.any()):
            examples = frame.filter(duplicated).select(keys).head(3).to_dicts()
            raise ValueError(
                f"duplicate key rows in {label} on {keys}: {int(duplicated.sum())} rows, e.g. {examples}; "
                "deduplicate the source before committing"
            )

    rename_base = {
        column: f"{column}__base" for column in base.columns if column not in keys
    }
    rename_head = {
        column: f"{column}__head" for column in head.columns if column not in keys
    }
    left = base.rename(rename_base).with_columns(
        pl.Series("__base_index", np.arange(base.height, dtype=np.int64))
    )
    right = head.rename(rename_head).with_columns(
        pl.Series("__head_index", np.arange(head.height, dtype=np.int64))
    )
    merged = left.join(right, on=keys, how="full", nulls_equal=True, coalesce=True)
    both = merged["__base_index"].is_not_null() & merged["__head_index"].is_not_null()
    added_mask = merged["__base_index"].is_null() & merged["__head_index"].is_not_null()
    removed_mask = (
        merged["__base_index"].is_not_null() & merged["__head_index"].is_null()
    )

    shared = [
        str(column)
        for column in base.columns
        if column in head.columns and column not in keys
    ]
    flags = {
        column: both
        & ~_series_equal(merged[f"{column}__base"], merged[f"{column}__head"])
        for column in shared
    }
    if flags:
        flag_values = list(flags.values())
        changed_mask = flag_values[0]
        for flag in flag_values[1:]:
            changed_mask = changed_mask | flag
    else:
        changed_mask = pl.Series("changed", [False] * merged.height, dtype=pl.Boolean)

    changed_by_column = {
        column: int(flag.sum()) for column, flag in flags.items() if bool(flag.any())
    }
    added = int(added_mask.sum())
    removed = int(removed_mask.sum())
    changed = int((both & changed_mask).sum())
    unchanged = int((both & ~changed_mask).sum())

    flag_arrays = {column: flag.to_numpy() for column, flag in flags.items()}
    changed_columns: dict[int, list[str]] = {}
    head_indices = merged["__head_index"].to_numpy()
    changed_positions = np.flatnonzero((both & changed_mask).to_numpy())
    for position in changed_positions:
        head_index = int(head_indices[position])
        changed_columns[head_index] = [
            column for column in shared if bool(flag_arrays[column][int(position)])
        ]

    def index_values(series: pl.Series, mask: pl.Series) -> np.ndarray:
        return series.filter(mask).drop_nulls().cast(pl.Int64).to_numpy()

    buckets = {
        "+": index_values(merged["__head_index"], added_mask),
        "-": index_values(merged["__base_index"], removed_mask),
        "~": index_values(merged["__head_index"], both & changed_mask),
    }
    column_order = [*keys]
    column_order += [str(column) for column in base.columns if column not in keys]
    column_order += [
        str(column) for column in head.columns if column not in base.columns
    ]
    picks = _balanced_picks(buckets, sample_rows)
    sample = _sample_frame(base, head, column_order, picks, changed_columns)

    summary = DiffSummary(
        base=base_ref,
        head=head_ref,
        rows_base=len(base),
        rows_head=len(head),
        added=added,
        removed=removed,
        changed=changed,
        unchanged=unchanged,
        keyed=True,
        columns_added=[
            str(column) for column in head.columns if column not in base.columns
        ],
        columns_removed=[
            str(column) for column in base.columns if column not in head.columns
        ],
        dtype_changes=_dtype_changes(base, head),
        changed_by_column=changed_by_column,
        target_distribution=_distributions(base, head, target_column),
    )
    return summary, sample


def _keyless_diff(
    base: pl.DataFrame,
    head: pl.DataFrame,
    base_ref: str,
    head_ref: str,
    target_column: str | None,
    sample_rows: int,
) -> tuple[DiffSummary, pl.DataFrame]:
    """Multiset diff of row hashes (no key configured).

    A modified row appears once as removed and once as added; keyless diffs
    cannot report ``~`` changes.
    """
    base_hashes = row_hashes(base)
    head_hashes = row_hashes(head)
    base_counts = Counter(base_hashes.tolist())
    head_counts = Counter(head_hashes.tolist())
    removed_counts = base_counts - head_counts
    added_counts = head_counts - base_counts
    unchanged = sum((base_counts & head_counts).values())

    base_positions = _positions_by_hash(base_hashes)
    head_positions = _positions_by_hash(head_hashes)
    removed_positions = _take_positions(base_positions, removed_counts)
    added_positions = _take_positions(head_positions, added_counts)

    column_order = [str(column) for column in base.columns]
    column_order += [
        str(column) for column in head.columns if column not in base.columns
    ]
    buckets = {
        "+": np.asarray(added_positions, dtype=np.int64),
        "-": np.asarray(removed_positions, dtype=np.int64),
    }
    picks = _balanced_picks(buckets, sample_rows)
    sample = _sample_frame(base, head, column_order, picks, {})

    summary = DiffSummary(
        base=base_ref,
        head=head_ref,
        rows_base=len(base),
        rows_head=len(head),
        added=int(sum(added_counts.values())),
        removed=int(sum(removed_counts.values())),
        changed=0,
        unchanged=int(unchanged),
        keyed=False,
        columns_added=[
            str(column) for column in head.columns if column not in base.columns
        ],
        columns_removed=[
            str(column) for column in base.columns if column not in head.columns
        ],
        dtype_changes=_dtype_changes(base, head),
        changed_by_column={},
        target_distribution=_distributions(base, head, target_column),
    )
    return summary, sample


def _positions_by_hash(hashes: np.ndarray) -> dict[int, list[int]]:
    """Map every row hash to the row positions that carry it."""
    positions: dict[int, list[int]] = defaultdict(list)
    for position, value in enumerate(hashes.tolist()):
        positions[value].append(position)
    return positions


def _take_positions(positions: dict[int, list[int]], counts: Counter) -> list[int]:
    """Return the row positions covered by a hash-counter difference."""
    selected: list[int] = []
    for value, count in counts.items():
        selected.extend(positions[value][:count])
    return selected


def _distributions(
    base: pl.DataFrame, head: pl.DataFrame, target_column: str | None
) -> dict[str, dict[str, int]]:
    """Return the base and head target distributions when the column exists."""
    if not target_column:
        return {}
    blocks: dict[str, dict[str, int]] = {}
    if target_column in base.columns:
        blocks["base"] = _distribution(base[target_column])
    if target_column in head.columns:
        blocks["head"] = _distribution(head[target_column])
    return blocks


def diff(
    store: Store,
    base_ref: str,
    head_ref: str,
    sample_rows: int = 10,
) -> tuple[DiffSummary, pl.DataFrame]:
    """Compare two dataset versions, git style.

    Keyed datasets use an outer merge on the declared key columns and report
    added / removed / changed rows and per-column change counts. Keyless
    datasets use a multiset diff of row hashes.

    Args:
        store: Project store.
        base_ref: Old version reference (``name``, ``name@v2``, digest).
        head_ref: New version reference.
        sample_rows: Maximum number of sample rows returned.

    Returns:
        ``(summary, sample_frame)`` where ``sample_frame`` has a ``_change``
        column in ``+`` (added), ``-`` (removed) and ``~`` (changed).
    """
    base_version = store.resolve_dataset_ref(base_ref)
    head_version = store.resolve_dataset_ref(head_ref)
    if base_version.dataset_name != head_version.dataset_name:
        raise ValueError(
            f"cannot diff two different datasets ({base_version.dataset_name!r} vs {head_version.dataset_name!r})"
        )
    base = _read_version(store, base_version)
    head = _read_version(store, head_version)
    dataset = store.get_dataset(base_version.dataset_name)
    keys = list(dataset.key_columns)
    if keys:
        missing = [
            key for key in keys if key not in base.columns or key not in head.columns
        ]
        if missing:
            raise KeyError(
                f"key columns {missing} are missing from one of the versions"
            )
        return _keyed_diff(
            base,
            head,
            keys,
            base_version.ref,
            head_version.ref,
            dataset.target_column,
            sample_rows,
        )
    return _keyless_diff(
        base,
        head,
        base_version.ref,
        head_version.ref,
        dataset.target_column,
        sample_rows,
    )
