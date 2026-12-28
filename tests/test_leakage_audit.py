"""Tests for kalibrium.data.leakage_audit and new dataset splitters."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from kalibrium.data import leakage_audit
from kalibrium.leakage_audit import LeakageAuditor
from kalibrium.splits import (
    MultilabelStratifiedKFoldSplitter,
    PanelTimeSeriesSplitter,
    TemporalSplitter,
    recommend_splitter,
)


def _ts_frame(n: int = 80) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    times = [start + timedelta(hours=i) for i in range(n)]
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    y = 2.0 * x1 - 0.5 * x2 + rng.normal(0.0, 0.5, size=n)
    return pl.DataFrame(
        {
            "ts": times,
            "label_end": [t + timedelta(hours=3) for t in times],
            "id": np.arange(n),
            "x1": x1,
            "x2": x2,
            "y": y,
        }
    )


def test_namespace_export() -> None:
    assert hasattr(leakage_audit, "LeakageAuditor")


def test_clean_temporal_split_passes() -> None:
    df = _ts_frame(100)
    parts = TemporalSplitter(
        "ts", test_size=0.2, valid_size=0.2, gap=4, by_timestamp=True
    ).split(df)
    auditor = LeakageAuditor(
        dataset_kind="timeseries",
        time_col="ts",
        key_col="id",
        target_col="y",
        feature_cols=("x1", "x2"),
        label_end_col="label_end",
        min_gap=4,
    )
    report = auditor.audit(parts, source=df)
    assert report.ok is True
    assert report.n_errors == 0
    assert "temporal_order_and_gap" in report.checks_run
    assert "label_horizon_overlap" in report.checks_run


def test_detects_gap_and_label_horizon_leak() -> None:
    df = _ts_frame(60)
    # gap=0 violates both min_gap=4 and label_end (+3h) horizon overlap.
    parts = TemporalSplitter("ts", test_size=0.25, gap=0, by_timestamp=True).split(df)
    auditor = LeakageAuditor(
        dataset_kind="timeseries",
        time_col="ts",
        label_end_col="label_end",
        min_gap=4,
    )
    report = auditor.audit(parts, source=df)
    checks = {f.check for f in report.findings if f.severity == "error"}
    assert "temporal_order_and_gap" in checks
    assert "label_horizon_overlap" in checks
    with pytest.raises(ValueError):
        report.raise_for_errors()


def test_detects_group_duplicate_target_copy_and_unseen_class() -> None:
    train = pl.DataFrame(
        {
            "grp": ["a", "b", "c", "d", "e", "f"] * 2,
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] * 2,
            "leak": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0] * 2,
            "y": [0, 1, 0, 1, 0, 1] * 2,
        }
    )
    test = pl.DataFrame(
        {
            "grp": ["a", "g"],
            "x": [1.0, 100.0],
            "leak": [0.0, 2.0],
            "y": [0, 2],
        }
    )
    report = LeakageAuditor(
        dataset_kind="grouped",
        group_col="grp",
        target_col="y",
        feature_cols=("x", "leak"),
    ).audit({"train": train, "test": test})
    by_check = {f.check: f.severity for f in report.findings}
    assert by_check["group_overlap"] == "error"
    assert by_check["duplicate_feature_rows"] == "warning"
    assert by_check["target_proxy_correlation"] == "error"
    assert by_check["unseen_class_in_eval"] == "error"


def test_detects_covariate_drift() -> None:
    rng = np.random.default_rng(3)
    train = pl.DataFrame({"x": rng.normal(0.0, 1.0, size=200)})
    test = pl.DataFrame({"x": rng.normal(3.0, 1.0, size=200)})
    report = LeakageAuditor(
        dataset_kind="tabular",
        feature_cols=("x",),
        drift_ks_threshold=0.2,
    ).audit({"train": train, "test": test})
    assert report.drift["test"]["x"] > 0.7
    assert any(f.check == "covariate_drift" for f in report.findings)


def test_multilabel_stratified_kfold_balances_rare_labels() -> None:
    rng = np.random.default_rng(5)
    n = 60
    y0 = np.zeros(n, dtype=int)
    y0[:10] = 1  # rare label
    y1 = (rng.random(n) < 0.4).astype(int)
    df = pl.DataFrame({"x": rng.normal(size=n), "l0": y0, "l1": y1})
    folds = MultilabelStratifiedKFoldSplitter(["l0", "l1"], n_splits=5, seed=42).folds(
        df
    )
    assert len(folds) == 5
    # Every fold should contain exactly 2 positives of rare label l0.
    for fold in folds:
        assert int(fold["valid"]["l0"].sum()) == 2


def test_panel_splitter_and_recommender() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = []
    for g in ("s1", "s2", "s3", "s4", "s5"):
        for t in range(20):
            rows.append({"ts": start + timedelta(hours=t), "site": g, "x": float(t)})
    df = pl.DataFrame(rows)
    splitter = PanelTimeSeriesSplitter(
        "ts",
        "site",
        test_size=0.2,
        horizon=2,
        holdout_groups_frac=0.2,
        seed=42,
    )
    parts = splitter.split(df)
    assert "train" in parts and "test" in parts and "test_unseen_groups" in parts
    train_max = parts["train"]["ts"].max()
    test_min = parts["test"]["ts"].min()
    assert train_max is not None and test_min is not None
    assert str(train_max) < str(test_min)
    unseen_sites = set(parts["test_unseen_groups"]["site"].unique().to_list())
    train_sites = set(parts["train"]["site"].unique().to_list())
    assert unseen_sites.isdisjoint(train_sites)

    assert isinstance(
        recommend_splitter("panel", time_col="ts", group_col="site"),
        PanelTimeSeriesSplitter,
    )
    assert isinstance(
        recommend_splitter("multilabel", label_cols=["a", "b"]),
        MultilabelStratifiedKFoldSplitter,
    )
