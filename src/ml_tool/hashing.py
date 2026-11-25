"""Content hashing for datasets, files and configuration text.

The dataset identity is order-insensitive: re-sorting a CSV must not create a new
version. Row hashes are computed once and reused by the dataset diff.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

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


def schema_json(df: pd.DataFrame) -> str:
    """Return a canonical JSON object mapping sorted column names to dtypes."""
    columns = sorted(df.columns, key=str)
    schema = {str(name): str(df[name].dtype) for name in columns}
    return json.dumps(schema, sort_keys=True, separators=(",", ":"))


def row_hashes(df: pd.DataFrame) -> np.ndarray:
    """Return one uint64 hash per row, computed on sorted column names.

    The row index is ignored, so the same rows in another order produce the same
    multiset of hashes. ``pd.util.hash_pandas_object`` handles nulls and mixed
    dtypes.

    Args:
        df: Frame to hash.

    Returns:
        A one-dimensional ``uint64`` array of length ``len(df)``.
    """
    import numpy as np
    import pandas as pd

    columns = sorted(df.columns, key=str)
    if not columns or len(df) == 0:
        return np.empty(0, dtype=np.uint64)
    hashed = pd.util.hash_pandas_object(df.loc[:, columns], index=False)
    return hashed.to_numpy(dtype=np.uint64, copy=False)


def dataset_digest(df: pd.DataFrame) -> str:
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
    payload = schema_json(df).encode("utf-8") + b"\0" + hashes.tobytes()
    return hashlib.sha256(payload).hexdigest()[:12]
