"""Tests for atomic Zstd Parquet I/O and lazy scanning in Kalibrium."""

from __future__ import annotations

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest

from kalibrium.datasets import read_table, scan_table, write_parquet_atomic
from kalibrium.splits import write_splits


def _sample_frame(rows: int = 1200) -> pl.DataFrame:
    rng = np.random.default_rng(7)
    return pl.DataFrame(
        {
            "id": np.arange(rows, dtype=np.int64),
            "site": [f"s{i % 5}" for i in range(rows)],
            "x": rng.normal(size=rows),
            "y": np.round(rng.uniform(0.0, 100.0, size=rows), 1),
        }
    )


def test_write_parquet_atomic_zstd_row_groups_and_stats(tmp_path):
    target = tmp_path / "nested" / "wide.parquet"
    df = _sample_frame(1200)
    out = write_parquet_atomic(df, target, row_group_size=400)
    assert out == target
    assert target.exists()
    # No stray temp files left behind
    assert [p.name for p in target.parent.iterdir()] == ["wide.parquet"]

    pf = pq.ParquetFile(target)
    assert pf.num_row_groups == 3
    col0 = pf.metadata.row_group(0).column(0)
    assert col0.compression == "ZSTD"
    assert col0.is_stats_set is True

    got = read_table(target)
    assert got.equals(df)


def test_write_parquet_atomic_dictionary_encoding_roundtrip(tmp_path):
    target = tmp_path / "tall.parquet"
    df = _sample_frame(1200)
    write_parquet_atomic(df, target, row_group_size=600, dictionary_encoding=True)

    pf = pq.ParquetFile(target)
    assert pf.num_row_groups == 2
    col_site = pf.metadata.row_group(0).column(1)
    assert col_site.compression == "ZSTD"
    assert "RLE_DICTIONARY" in col_site.encodings
    assert read_table(target).equals(df)


def test_write_parquet_atomic_cleans_tmp_on_error(tmp_path):
    target = tmp_path / "bad.parquet"
    df = _sample_frame(10)
    with pytest.raises((ValueError, pl.exceptions.PolarsError)):
        write_parquet_atomic(df, target, compression="not_a_real_codec")
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_scan_table_projection_and_filter_pushdown(tmp_path):
    pq_path = tmp_path / "data.parquet"
    df = _sample_frame(100)
    write_parquet_atomic(df, pq_path, row_group_size=50)

    lf = scan_table(pq_path, columns=["id", "x"])
    assert isinstance(lf, pl.LazyFrame)
    filtered = lf.filter(pl.col("id") >= 80).collect()
    assert filtered.columns == ["id", "x"]
    assert filtered.height == 20

    # Empty column request still returns a single valid column (existing contract)
    one_col = read_table(pq_path, columns=[])
    assert one_col.width == 1
    assert one_col.height == 100

    with pytest.raises(ValueError, match="missing column"):
        scan_table(pq_path, columns=["does_not_exist"])


def test_scan_table_csv_and_write_splits(tmp_path):
    csv_path = tmp_path / "data.tsv"
    df = _sample_frame(20)
    df.write_csv(csv_path, separator="\t")

    got = scan_table(csv_path, columns=["id", "site"]).collect()
    assert got.columns == ["id", "site"]
    assert got.height == 20

    split_dir = tmp_path / "splits"
    write_splits({"train": df.head(15), "test": df.tail(5)}, split_dir)
    for role in ("train", "test"):
        pf = pq.ParquetFile(split_dir / f"{role}.parquet")
        assert pf.metadata.row_group(0).column(0).compression == "ZSTD"
        assert [p.name for p in split_dir.iterdir() if p.suffix == ".tmp"] == []
