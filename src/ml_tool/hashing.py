"""Content hashing for datasets, files and configuration text.

The dataset identity is order-insensitive: re-sorting a CSV must not create a new
version. Row hashes are computed once and reused by the dataset diff.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

if TYPE_CHECKING:
    import numpy as np

_READ_CHUNK = 1024 * 1024


def file_sha256(path: str | Path) -> str:
    """Return the hexadecimal SHA-256 of a file, read in chunks.

    Args:
        path: File to hash.

    Returns:
        A 64-character hexadecimal digest.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_READ_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(text: str) -> str:
    """Return the hexadecimal SHA-256 of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Polars dtype -> pandas-style name, so schema_json output stays comparable
# with the pandas-era digests wherever the name maps cleanly. The digest
# payload itself is versioned (see dataset_digest): polars row hashes are a
# different function of the cells than the pandas object hash, so old
# pandas digests must never collide with new ones.
_DTYPE_NAMES: dict[Any, str] = {
    pl.Int8: "int8",
    pl.Int16: "int16",
    pl.Int32: "int32",
    pl.Int64: "int64",
    pl.UInt8: "uint8",
    pl.UInt16: "uint16",
    pl.UInt32: "uint32",
    pl.UInt64: "uint64",
    pl.Float32: "float32",
    pl.Float64: "float64",
    pl.Boolean: "bool",
    pl.Utf8: "object",
    pl.String: "object",
    pl.Categorical: "category",
    pl.Date: "datetime64[ns]",
    pl.Null: "object",
}

_DIGEST_VERSION = b"polars-hash-v1\0"


def schema_json(df: pl.DataFrame) -> str:
    """Return a canonical JSON object mapping sorted column names to dtypes.

    Args:
        df: Frame whose schema is serialised.

    Returns:
        JSON mapping each sorted column name to its pandas-style dtype name
        (see _DTYPE_NAMES); unmapped dtypes fall back to str(dtype).
    """
    columns = sorted(df.columns, key=str)
    schema = {
        str(name): (
            "datetime64[ns]"
            if isinstance(df.schema[name], pl.Datetime)
            else _DTYPE_NAMES.get(df.schema[name], str(df.schema[name]).lower())
        )
        for name in columns
    }
    return json.dumps(schema, sort_keys=True, separators=(",", ":"))


def row_hashes(df: pl.DataFrame) -> np.ndarray:
    """Return one uint64 hash per row, computed on sorted column names.

    The row order is ignored, so the same rows in another order produce the same
    multiset of hashes. ``pl.DataFrame.hash_rows`` handles nulls and mixed
    dtypes.

    Args:
        df: Frame to hash.

    Returns:
        A one-dimensional ``uint64`` array of length ``df.height``.
    """
    import numpy as np

    columns = sorted(df.columns, key=str)
    if not columns or df.height == 0:
        return np.empty(0, dtype=np.uint64)
    hashed = df.select(columns).hash_rows(seed=0)
    return hashed.to_numpy().astype(np.uint64, copy=False)


def dataset_digest(df: pl.DataFrame) -> str:
    """Return a 12-hex-character, order-insensitive content digest.

    The digest is ``sha256(schema_json + sorted row hashes)[:12]``. It covers
    every row (no first-10 000-row cap) and ignores the row order.

    Args:
        df: Frame to identify.

    Returns:
        The first 12 hexadecimal characters of the content digest.
    """
    import numpy as np

    hashes = np.sort(row_hashes(df))
    payload = (
        _DIGEST_VERSION + schema_json(df).encode("utf-8") + b"\0" + hashes.tobytes()
    )
    return hashlib.sha256(payload).hexdigest()[:12]
