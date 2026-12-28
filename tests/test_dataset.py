"""Tests for the Dataset class: the three split methods and their guarantees.

Each test asserts a property a study depends on, not an implementation detail:
no row key in two roles, no group in two roles, a temporal draw that stays
chronological, and k folds that cover the pool exactly once.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from kalibrium.dataset import Dataset, keep_groups_together_across
from kalibrium.splits import SplitError, fold_frame


def make_frame(rows: int = 300, groups: int = 30) -> pl.DataFrame:
    """A frame with a key, a target, a date and a repeated verbatim id.

    Groups are contiguous in time (`index // 10`), which is what a temporal draw
    needs: a group spread over the whole timeline cannot be kept whole.
    """
    rng = np.random.default_rng(0)
    dates = [date(2025, 1, 1) + timedelta(days=index) for index in range(rows)]
    return pl.DataFrame(
        {
            "experience_id": [f"E{index:05d}" for index in range(rows)],
            "target": rng.choice(
                ["1", "2", "3", "4"], size=rows, p=[0.1, 0.1, 0.1, 0.7]
            ),
            "rep_date": dates,
            "verbatim": [f"verbatim {index // 10}" for index in range(rows)],
            "feature": rng.normal(size=rows),
        }
    )


def dataset(**kwargs) -> Dataset:
    frame = make_frame()
    defaults = {
        "name": "test",
        "key": "experience_id",
        "target": "target",
        "time": "rep_date",
        "group": "verbatim",
    }
    defaults.update(kwargs)
    return Dataset(frame=frame, **defaults)


def test_percentage_is_accepted_as_a_method_name() -> None:
    parts = dataset().percentage(test_size=0.2, valid_size=0.2, seed=1)
    assert set(parts) == {"train", "valid", "test"}
    assert sum(len(frame) for frame in parts.values()) == 300


def test_rejects_a_missing_column() -> None:
    with pytest.raises(SplitError):
        Dataset(frame=make_frame(), key="absent")


def test_summary_reports_rows_period_and_target() -> None:
    summary = dataset().summary()
    assert summary["rows"] == 300
    assert summary["period"] == ["2025-01-01", "2025-10-27"]
    assert sum(summary["target_distribution"].values()) == 300


def test_percentage_never_repeats_a_key() -> None:
    parts = dataset().percentage(test_size=0.2, valid_size=0.2, seed=7)
    assert set(parts) == {"train", "valid", "test"}
    sizes = {role: len(frame) for role, frame in parts.items()}
    assert sum(sizes.values()) == 300
    keys = [set(frame["experience_id"].to_list()) for frame in parts.values()]
    assert (
        not (keys[0] & keys[1]) and not (keys[0] & keys[2]) and not (keys[1] & keys[2])
    )


def test_percentage_keeps_a_group_whole() -> None:
    parts = dataset().percentage(test_size=0.3, valid_size=0.3, seed=3, group=True)
    groups = [set(frame["verbatim"].to_list()) for frame in parts.values()]
    assert not (groups[0] & groups[1]) and not (groups[0] & groups[2])
    assert not (groups[1] & groups[2])


def test_temporal_is_chronological_and_keeps_groups_whole() -> None:
    parts = dataset().temporal(test_size=0.2, valid_size=0.2)
    assert sum(len(frame) for frame in parts.values()) == 300
    train_max = parts["train"]["rep_date"].max()
    test_min = parts["test"]["rep_date"].min()
    # The test window is the end of the timeline: it starts after training ends.
    assert test_min > train_max
    # And no verbatim sits on both sides of a cut.
    groups = [set(frame["verbatim"].to_list()) for frame in parts.values()]
    assert not (groups[0] & groups[1]) and not (groups[0] & groups[2])
    assert not (groups[1] & groups[2])


def test_temporal_refuses_a_group_spanning_the_whole_timeline() -> None:
    frame = make_frame()
    frame = frame.with_columns(
        pl.lit("same").alias("verbatim")
    )  # one group for every row: no cut can separate it
    with pytest.raises(SplitError, match="whole timeline"):
        Dataset(frame=frame, time="rep_date", group="verbatim").temporal()


def test_kfold_covers_every_row_once_and_never_leaks() -> None:
    frames = fold_frame(make_frame(), n_splits=5, seed=11, key_col="experience_id")
    seen: set[str] = set()
    for fold in frames:
        valid = set(fold["valid"]["experience_id"].to_list())
        train = set(fold["train"]["experience_id"].to_list())
        assert not (valid & train)
        assert (valid & seen) == set()
        seen |= valid
    assert len(seen) == 300


def test_kfold_with_groups_never_splits_a_verbatim() -> None:
    folds = fold_frame(
        make_frame(), n_splits=5, seed=5, group_col="verbatim", key_col="experience_id"
    )
    for fold in folds:
        assert not (
            set(fold["train"]["verbatim"].to_list())
            & set(fold["valid"]["verbatim"].to_list())
        )


def test_kfold_stratifies_when_asked() -> None:
    frame = make_frame(rows=400)
    folds = fold_frame(frame, n_splits=4, seed=2, stratify="target")
    population = {
        row["target"]: row["count"] / frame.height
        for row in frame["target"].value_counts().iter_rows(named=True)
    }
    for fold in folds:
        valid = fold["valid"]["target"]
        share = {
            row["target"]: row["count"] / valid.len()
            for row in valid.value_counts().iter_rows(named=True)
        }
        for label, expected in population.items():
            assert abs(share.get(label, 0.0) - expected) < 0.06


def test_dataset_kfold_returns_folds_with_sizes() -> None:
    folds = dataset().kfold(n_splits=3, stratify=True)
    assert len(folds) == 3
    assert all(fold.n_train == 200 and fold.n_valid == 100 for fold in folds)


def test_group_move_keeps_the_key_disjoint() -> None:
    parts = {
        "train": pl.DataFrame({"k": ["a", "b"], "g": ["x", "y"]}),
        "valid": pl.DataFrame({"k": ["c"], "g": ["x"]}),
        "test": pl.DataFrame({"k": ["d"], "g": ["z"]}),
    }
    moved = keep_groups_together_across(parts, "g", "k")
    assert not (set(moved["train"]["g"].to_list()) & set(moved["valid"]["g"].to_list()))
    assert "a" in set(moved["valid"]["k"].to_list())
