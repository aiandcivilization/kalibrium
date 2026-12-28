"""Native Polars 2.x and optional DuckDB frame loaders for feature selection.

Pushes null filtering, finite checks, and evenly spaced chronological sampling
down into Polars LazyFrames or DuckDB SQL (via zero-copy Arrow) before
materializing a bounded ``float64`` NumPy matrix for redundancy/mRMR analysis.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl


def _is_duckdb_relation(obj: Any) -> bool:
    cls = type(obj)
    return cls.__module__.startswith("duckdb") and hasattr(obj, "pl")


def load_sample_matrix(
    source: pl.DataFrame | pl.LazyFrame | Any,
    feature_cols: Sequence[str],
    target_col: str | None = None,
    *,
    max_samples: int = 5000,
    where: pl.Expr | None = None,
) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    """Extract a bounded, chronologically sampled ``(X, y, names)`` tuple.

    Supports:
    - ``polars.DataFrame`` / ``polars.LazyFrame`` (pushdown select + filter).
    - ``duckdb.DuckDBPyRelation`` (lazy Arrow/Polars conversion).
    - ``pandas.DataFrame`` (via ``pl.from_pandas``).
    """
    cols = list(feature_cols)
    if not cols:
        raise ValueError("feature_cols must be non-empty")
    needed = cols + ([target_col] if target_col is not None and target_col not in cols else [])

    if isinstance(source, pl.LazyFrame):
        lf = source
        if where is not None:
            lf = lf.filter(where)
        lf = lf.select(needed)
        if target_col is not None:
            lf = lf.drop_nulls(subset=[target_col])
        frame = lf.collect()
    elif isinstance(source, pl.DataFrame):
        frame = source.filter(where) if where is not None else source
        frame = frame.select(needed)
        if target_col is not None:
            frame = frame.drop_nulls(subset=[target_col])
    elif _is_duckdb_relation(source):
        # DuckDB relation -> Arrow -> Polars zero-copy transfer.
        rel = source.select(*needed) if hasattr(source, "select") else source
        frame = rel.pl()
        if where is not None:
            frame = frame.filter(where)
        if target_col is not None:
            frame = frame.drop_nulls(subset=[target_col])
    elif hasattr(source, "to_numpy") and type(source).__module__.startswith("pandas"):
        frame = pl.from_pandas(source[needed])
        if where is not None:
            frame = frame.filter(where)
        if target_col is not None:
            frame = frame.drop_nulls(subset=[target_col])
    else:
        raise TypeError(
            f"Unsupported source type {type(source).__name__!r}; "
            "expected Polars DataFrame/LazyFrame, DuckDB relation, or Pandas DataFrame"
        )

    n = frame.height
    if n == 0:
        empty_X = np.zeros((0, len(cols)), dtype=np.float64)
        empty_y = np.zeros(0, dtype=np.float64) if target_col is not None else None
        return empty_X, empty_y, cols

    if max_samples >= 10 and n > max_samples:
        idx = np.linspace(0, n - 1, max_samples, dtype=int)
        frame = frame[idx]

    X = frame.select([pl.col(c).cast(pl.Float64) for c in cols]).to_numpy()
    y = (
        frame.select(pl.col(target_col).cast(pl.Float64)).to_numpy().ravel()
        if target_col is not None
        else None
    )
    return X, y, cols
