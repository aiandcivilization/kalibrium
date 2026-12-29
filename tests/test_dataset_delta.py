"""Tests for lightweight delta-compressed dataset versioning in Kalibrium."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from kalibrium.dataset_delta import (
    commit_delta_version,
    compact_delta_chain,
    export_ducklake_manifest,
    list_delta_versions,
    load_delta_version,
)
from kalibrium.hashing import dataset_digest


def _make_base_frame(n: int = 4000) -> pl.DataFrame:
    rng = np.random.default_rng(42)
    return pl.DataFrame(
        {
            "id": np.arange(n, dtype=np.int64),
            "site": [f"s{i % 20}" for i in range(n)],
            "f1": rng.normal(size=n),
            "f2": rng.normal(size=n),
            "f3": rng.normal(size=n),
            "f4": rng.normal(size=n),
            "f5": rng.normal(size=n),
            "f6": rng.normal(size=n),
            "target": rng.uniform(0.0, 100.0, size=n),
        }
    )


def test_col_delta_and_row_delta_roundtrip_with_savings(tmp_path):
    store_root = tmp_path / "delta_store"
    df1 = _make_base_frame(4000)

    # v1: full base snapshot
    r1 = commit_delta_version(store_root, "solar", df1, key_columns=["id"], message="base")
    assert r1.created is True
    assert r1.manifest.storage_mode == "full"
    assert r1.manifest.version == 1

    # Re-committing identical data is a no-op
    r1_dup = commit_delta_version(store_root, "solar", df1.sample(fraction=1.0, shuffle=True, seed=7), key_columns=["id"])
    assert r1_dup.created is False
    assert r1_dup.manifest.version == 1

    # v2: ONLY add one new feature column (common ML iteration) -> col_delta!
    df2 = df1.with_columns((pl.col("f1") * 2.0 + pl.col("f2")).alias("f_new"))
    r2 = commit_delta_version(store_root, "solar", df2, key_columns=["id"], message="add f_new")
    assert r2.created is True
    assert r2.manifest.storage_mode == "col_delta"
    assert r2.manifest.columns_added == ["f_new"]
    assert r2.manifest.savings_ratio > 0.50

    # v3: modify 5 rows, delete 3 rows, insert 4 rows -> row_delta!
    df3_kept = df2.filter(~pl.col("id").is_in([0, 1, 2]))
    df3_upd = df3_kept.with_columns(
        pl.when(pl.col("id").is_in([10, 11, 12, 13, 14]))
        .then(pl.col("target") + 5.0)
        .otherwise(pl.col("target"))
        .alias("target")
    )
    new_rows = df2.head(4).with_columns((pl.col("id") + 10_000).alias("id"))
    df3 = pl.concat([df3_upd, new_rows], how="vertical")
    r3 = commit_delta_version(store_root, "solar", df3, key_columns=["id"], message="fix labels + append")
    assert r3.created is True
    assert r3.manifest.storage_mode == "row_delta"
    assert r3.manifest.added_rows == 4
    assert r3.manifest.removed_rows == 3
    assert r3.manifest.changed_rows == 5
    assert r3.manifest.savings_ratio > 0.70

    # Exact content-digest verified reconstruction for ALL historical versions
    for ver, expected in ((1, df1), (2, df2), (3, df3)):
        got = load_delta_version(store_root, "solar", ver, verify_digest=True)
        assert dataset_digest(got) == dataset_digest(expected)
        assert got.height == expected.height
        assert got.columns == expected.columns

    # DuckLake-style manifest exports cleanly with aggregate savings
    manifest_path = export_ducklake_manifest(store_root, "solar")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["versions_count"] == 3
    assert payload["overall_savings_ratio"] > 0.40

    # Manual compaction creates fresh full base v4
    compacted = compact_delta_chain(store_root, "solar")
    assert compacted.storage_mode == "full"
    assert compacted.version == 4
    assert len(list_delta_versions(store_root, "solar")) == 4


def test_auto_compaction_on_large_rewrite(tmp_path):
    store_root = tmp_path / "compact_store"
    df1 = _make_base_frame(500)
    commit_delta_version(store_root, "wind", df1, key_columns=["id"])

    # Replace 100% of numeric values -> triggers auto-compaction
    df2 = df1.with_columns((pl.col("f1") + 99.0).alias("f1"))
    r2 = commit_delta_version(store_root, "wind", df2, key_columns=["id"], compaction_ratio=0.50)
    assert r2.compacted is True
    assert r2.manifest.storage_mode == "full"


def test_digest_tamper_fails_loud(tmp_path):
    store_root = tmp_path / "tamper_store"
    df1 = _make_base_frame(200)
    commit_delta_version(store_root, "t", df1, key_columns=["id"])
    df2 = df1.with_columns((pl.col("f1") * 3.0).alias("f_extra"))
    commit_delta_version(store_root, "t", df2, key_columns=["id"])

    # Corrupt v2 manifest digest
    mf = store_root / "t" / "v0002" / "manifest.json"
    data = json.loads(mf.read_text(encoding="utf-8"))
    data["digest"] = "000000000000"
    mf.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="integrity mismatch"):
        load_delta_version(store_root, "t", 2, verify_digest=True)
