"""Dataset splitting: explicit files, random holdout and temporal holdout.

An experiment must know *which* rows trained the model and *which* rows scored
it.  Three cases are first-class here:

* **Two distinct sources** — one file or dataset version for train, another for
  test (:class:`ExplicitSplitter`).
* **One source, random holdout by percentage** — ``test_size=0.2``, optional
  stratification and optional group split (:class:`RandomSplitter`).
* **One source, temporal holdout** — the last ``test_size`` share of a date
  column is the test set (:class:`TemporalSplitter`).

``resolve_splits(store, config)`` reads the ``data:`` block of a resolved config
and returns ``{"train": frame, "valid": frame, "test": frame}``.  The result is
written to disk by :func:`write_splits` so a run can prove its own split.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from kalibrium.store import Store

__all__ = [
    "ExplicitSplitter",
    "KFoldSplitter",
    "MultilabelStratifiedKFoldSplitter",
    "PanelTimeSeriesSplitter",
    "PurgedTimeSeriesSplitter",
    "RandomSplitter",
    "SplitError",
    "SplitPlan",
    "TemporalSplitter",
    "WalkForwardSplitter",
    "audit_temporal_split",
    "describe_splits",
    "fold_frame",
    "read_source",
    "recommend_splitter",
    "resolve_splits",
    "split_frame",
    "write_splits",
]

ROLES = ("train", "valid", "test")


class SplitError(ValueError):
    """A split that cannot be produced or that would leak rows."""


def _as_frame(value: Any) -> pl.DataFrame:
    if not isinstance(value, pl.DataFrame):
        raise SplitError("splits work on polars DataFrames")
    return value


def _fraction(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SplitError(f"{name} must be a number in [0, 1], got {value!r}") from exc
    if not 0.0 <= number < 1.0:
        raise SplitError(f"{name} must be in [0, 1), got {number}")
    return number


def _check_roles(parts: Mapping[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    missing = [role for role in ("train", "test") if role not in parts]
    if missing:
        raise SplitError(f"a split needs {missing}; got {sorted(parts)}")
    empty = [role for role, frame in parts.items() if frame.is_empty()]
    if empty:
        raise SplitError(f"empty split(s): {empty}")
    return {role: frame for role, frame in parts.items()}


def _assert_disjoint(parts: Mapping[str, pl.DataFrame], key: str | None) -> None:
    """Refuse a split that repeats a row in two roles."""
    if not key:
        return
    seen: dict[Any, str] = {}
    for role, frame in parts.items():
        if key not in frame.columns:
            raise SplitError(f"key column {key!r} is absent from the {role} split")
        for value in frame[key].to_list():
            previous = seen.get(value)
            if previous is not None:
                raise SplitError(
                    f"{key}={value!r} appears in both {previous} and {role}"
                )
            seen[value] = role


def _take_rows(frame: pl.DataFrame, indices: np.ndarray | list[int]) -> pl.DataFrame:
    """Return the rows of ``frame`` at the given positional indices."""
    return frame.gather([int(index) for index in indices])


@dataclass
class SplitPlan:
    """Everything needed to reproduce one split, stored next to the run."""

    method: str = "explicit"
    test_size: float = 0.2
    valid_size: float = 0.0
    calib_size: float = 0.0
    seed: int = 42
    stratify: str | None = None
    group_col: str | None = None
    time_col: str | None = None
    key_col: str | None = None
    gap: int = 0
    embargo: int = 0
    by_timestamp: bool = True
    role_sources: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "test_size": self.test_size,
            "valid_size": self.valid_size,
            "calib_size": self.calib_size,
            "seed": self.seed,
            "stratify": self.stratify,
            "group_col": self.group_col,
            "time_col": self.time_col,
            "key_col": self.key_col,
            "gap": self.gap,
            "embargo": self.embargo,
            "by_timestamp": self.by_timestamp,
            "roles": dict(self.role_sources),
        }


class ExplicitSplitter:
    """Two or three sources, one per role: the train and test files are distinct."""

    method = "explicit"

    def __init__(self, parts: Mapping[str, pl.DataFrame]) -> None:
        self.parts = {role: _as_frame(frame).clone() for role, frame in parts.items()}

    def split(self, frame: pl.DataFrame | None = None) -> dict[str, pl.DataFrame]:
        if frame is not None and self.parts:
            raise SplitError("an explicit split already holds its frames")
        return _check_roles(self.parts)


class RandomSplitter:
    """Random holdout of one frame, optionally stratified or grouped."""

    method = "random"

    def __init__(
        self,
        test_size: float = 0.2,
        valid_size: float = 0.0,
        seed: int = 42,
        stratify: str | None = None,
        group_col: str | None = None,
        key_col: str | None = None,
    ) -> None:
        self.test_size = _fraction(test_size, "test_size")
        self.valid_size = _fraction(valid_size, "valid_size")
        if self.test_size + self.valid_size >= 1.0:
            raise SplitError("test_size + valid_size must stay below 1")
        self.seed = int(seed)
        self.stratify = stratify
        self.group_col = group_col
        self.key_col = key_col

    def split(self, frame: pl.DataFrame | None = None) -> dict[str, pl.DataFrame]:
        data = _as_frame(frame)
        if data.is_empty():
            raise SplitError("cannot split an empty frame")
        if self.group_col is not None:
            parts = self._group_split(data)
        else:
            parts = self._row_split(data)
        _assert_disjoint(parts, self.key_col)
        return parts

    def _row_split(self, data: pl.DataFrame) -> dict[str, pl.DataFrame]:
        from sklearn.model_selection import train_test_split

        stratify = None
        if self.stratify and self.stratify in data.columns:
            labels = data[self.stratify].cast(pl.String).fill_null("nan")
            if int(labels.value_counts()["count"].min()) < 2:
                stratify = None
            else:
                stratify = labels.to_numpy()
        indices = np.arange(data.height)
        rest_index, test_index = train_test_split(
            indices,
            test_size=self.test_size,
            random_state=self.seed,
            shuffle=True,
            stratify=stratify,
        )
        rest = _take_rows(data, rest_index)
        parts: dict[str, pl.DataFrame] = {"test": _take_rows(data, test_index)}
        if self.valid_size > 0:
            share = self.valid_size / (1.0 - self.test_size)
            stratify_rest = (
                rest[self.stratify].cast(pl.String).fill_null("nan").to_numpy()
                if stratify is not None and self.stratify in rest.columns
                else None
            )
            train_index, valid_index = train_test_split(
                rest_index,
                test_size=share,
                random_state=self.seed,
                shuffle=True,
                stratify=stratify_rest,
            )
            parts["train"] = _take_rows(data, train_index)
            parts["valid"] = _take_rows(data, valid_index)
        else:
            parts["train"] = rest
        return _check_roles(parts)

    def _group_split(self, data: pl.DataFrame) -> dict[str, pl.DataFrame]:
        if self.group_col not in data.columns:
            raise SplitError(f"group column {self.group_col!r} is absent")
        groups = np.array(
            sorted(data[self.group_col].drop_nulls().unique().to_list()), dtype=object
        )
        if groups.size < 3:
            raise SplitError(
                f"need at least three {self.group_col!r} groups to split, got {groups.size}"
            )
        rng = np.random.default_rng(self.seed)
        rng.shuffle(groups)
        n_test = max(1, int(round(groups.size * self.test_size)))
        n_valid = max(0, int(round(groups.size * self.valid_size)))
        if n_test + n_valid >= groups.size:
            n_test = max(1, groups.size - n_valid - 1)
        test_groups = set(groups[:n_test])
        valid_groups = set(groups[n_test : n_test + n_valid])
        in_test = data[self.group_col].is_in(list(test_groups)).fill_null(False)
        in_test_or_valid = (
            data[self.group_col]
            .is_in(list(test_groups | valid_groups))
            .fill_null(False)
        )
        parts = {
            "test": data.filter(in_test),
            "train": data.filter(~in_test_or_valid),
        }
        if n_valid:
            parts["valid"] = data.filter(
                data[self.group_col].is_in(list(valid_groups)).fill_null(False)
            )
        return _check_roles(parts)


class TemporalSplitter:
    """Chronological holdout with optional gap/embargo and timestamp-aligned cuts.

    Purpose: prevent future leakage across train/calibration/validation/test
    boundaries for time-series studies. Cuts are aligned on unique timestamps
    by default so panel rows sharing one timestamp stay in the same role, and
    ``gap + embargo`` rows/timestamps are dropped between adjacent roles.

    Args:
        time_col: Column used to sort and cut rows.
        test_size: Fraction of unique timestamps (or rows when
            ``by_timestamp=False``) reserved for the test role.
        valid_size: Fraction reserved for the validation role.
        calib_size: Fraction reserved for an isolated calibration role.
        key_col: Optional row key checked for cross-role duplicates.
        gap: Number of units dropped between adjacent roles (use horizon).
        embargo: Extra number of units dropped at each boundary.
        by_timestamp: Cut on unique sorted timestamps instead of row count.
    """

    method = "temporal"

    def __init__(
        self,
        time_col: str,
        test_size: float = 0.2,
        valid_size: float = 0.0,
        calib_size: float = 0.0,
        key_col: str | None = None,
        gap: int = 0,
        embargo: int = 0,
        by_timestamp: bool = True,
    ) -> None:
        self.time_col = time_col
        self.test_size = _fraction(test_size, "test_size")
        self.valid_size = _fraction(valid_size, "valid_size")
        self.calib_size = _fraction(calib_size, "calib_size")
        if self.test_size + self.valid_size + self.calib_size >= 1.0:
            raise SplitError("test_size + valid_size + calib_size must stay below 1")
        if int(gap) != gap or gap < 0:
            raise SplitError(f"gap must be a non-negative integer, got {gap!r}")
        if int(embargo) != embargo or embargo < 0:
            raise SplitError(f"embargo must be a non-negative integer, got {embargo!r}")
        self.key_col = key_col
        self.gap = int(gap)
        self.embargo = int(embargo)
        self.by_timestamp = bool(by_timestamp)
        self._boundary_gap = self.gap + self.embargo

    def _split_by_timestamp(self, data: pl.DataFrame) -> dict[str, pl.DataFrame]:
        """Cut on unique sorted timestamps without splitting panel rows."""
        if data[self.time_col].null_count():
            raise SplitError(f"time column {self.time_col!r} contains null values")
        times = data[self.time_col].unique(maintain_order=True)
        n_units = times.len()
        n_test = max(1, int(round(n_units * self.test_size)))
        n_valid = int(round(n_units * self.valid_size))
        n_calib = int(round(n_units * self.calib_size))
        boundaries = 1 + int(n_valid > 0) + int(n_calib > 0)
        n_train = n_units - n_test - n_valid - n_calib - self._boundary_gap * boundaries
        if n_train < 1:
            raise SplitError("gap and holdout sizes leave no training timestamps")
        cursor = 0
        train_end = times[cursor + n_train - 1]
        parts: dict[str, pl.DataFrame] = {
            "train": data.filter(pl.col(self.time_col) <= train_end)
        }
        cursor += n_train + self._boundary_gap
        if n_calib > 0:
            c_start, c_end = times[cursor], times[cursor + n_calib - 1]
            parts["calib"] = data.filter(
                (pl.col(self.time_col) >= c_start) & (pl.col(self.time_col) <= c_end)
            )
            cursor += n_calib + self._boundary_gap
        if n_valid > 0:
            v_start, v_end = times[cursor], times[cursor + n_valid - 1]
            parts["valid"] = data.filter(
                (pl.col(self.time_col) >= v_start) & (pl.col(self.time_col) <= v_end)
            )
            cursor += n_valid + self._boundary_gap
        t_start = times[cursor]
        parts["test"] = data.filter(pl.col(self.time_col) >= t_start)
        return parts

    def split(self, frame: pl.DataFrame | None = None) -> dict[str, pl.DataFrame]:
        """Return chronological train/calib/valid/test frames without overlap."""
        data = _as_frame(frame).clone()
        if self.time_col not in data.columns:
            raise SplitError(f"time column {self.time_col!r} is absent")
        data = data.sort(self.time_col, nulls_last=True, maintain_order=True)
        if self.by_timestamp:
            parts = self._split_by_timestamp(data)
        else:
            n_rows = data.height
            n_test = max(1, int(round(n_rows * self.test_size)))
            n_valid = int(round(n_rows * self.valid_size))
            n_calib = int(round(n_rows * self.calib_size))
            boundaries = 1 + int(n_valid > 0) + int(n_calib > 0)
            n_train = (
                n_rows - n_test - n_valid - n_calib - self._boundary_gap * boundaries
            )
            if n_train < 1:
                raise SplitError("gap and holdout sizes leave no training rows")
            cursor = 0
            parts = {"train": data.slice(cursor, n_train)}
            cursor += n_train + self._boundary_gap
            if n_calib > 0:
                parts["calib"] = data.slice(cursor, n_calib)
                cursor += n_calib + self._boundary_gap
            if n_valid > 0:
                parts["valid"] = data.slice(cursor, n_valid)
                cursor += n_valid + self._boundary_gap
            parts["test"] = data.slice(cursor, n_test)
        parts = _check_roles(parts)
        _assert_disjoint(parts, self.key_col)
        return parts


class PurgedTimeSeriesSplitter:
    """Walk-forward CV that purges train rows whose label horizon overlaps valid.

    Purpose: prevent leakage when the target is observed after its feature
    timestamp (multi-step forecasting or delayed labels). Logic: build
    chronological walk-forward folds, drop the last ``horizon + embargo``
    units before each validation block, and when ``label_end_col`` is given
    also drop any training row whose label interval ends inside or after the
    validation window.

    Args:
        time_col: Timestamp column used for chronological folds.
        n_splits: Number of validation folds.
        label_end_col: Optional column holding the end of each row's label
            window (for example ``date_valid + 24h``).
        horizon: Number of steps/units to purge before validation when
            ``label_end_col`` is absent.
        embargo: Extra units dropped at the boundary.
        train_window: Optional rolling training window in units.
        key_col: Optional row key checked for duplicates across roles.
        by_timestamp: Treat unique timestamps as units instead of rows.
    """

    method = "purged_time_series"

    def __init__(
        self,
        time_col: str,
        n_splits: int = 5,
        *,
        label_end_col: str | None = None,
        horizon: int = 0,
        embargo: int = 0,
        train_window: int | None = None,
        key_col: str | None = None,
        by_timestamp: bool = True,
    ) -> None:
        if int(horizon) != horizon or horizon < 0:
            raise SplitError(f"horizon must be >= 0, got {horizon!r}")
        self.time_col = time_col
        self.n_splits = n_splits
        self.label_end_col = label_end_col
        self.horizon = int(horizon)
        self.embargo = embargo
        self.train_window = train_window
        self.key_col = key_col
        self.by_timestamp = by_timestamp

    def folds(self, frame: pl.DataFrame | None = None) -> list[dict[str, Any]]:
        """Return chronological folds with leaking training rows removed."""
        data = _as_frame(frame).clone()
        if self.label_end_col and self.label_end_col not in data.columns:
            raise SplitError(f"label_end column {self.label_end_col!r} is absent")
        base_gap = self.embargo if self.label_end_col else self.horizon + self.embargo
        base = WalkForwardSplitter(
            self.time_col,
            n_splits=self.n_splits,
            gap=base_gap,
            train_window=self.train_window,
            key_col=self.key_col,
            by_timestamp=self.by_timestamp,
        ).folds(data)
        output: list[dict[str, Any]] = []
        for fold in base:
            train = fold["train"]
            valid = fold["valid"]
            if self.label_end_col:
                valid_start = valid[self.time_col].min()
                train = train.filter(
                    pl.col(self.label_end_col).is_not_null()
                    & (pl.col(self.label_end_col) < valid_start)
                )
                if train.is_empty():
                    raise SplitError(
                        f"fold {fold['fold']} has no training rows after label purging"
                    )
                _assert_disjoint({"train": train, "test": valid}, self.key_col)
            output.append({"fold": fold["fold"], "train": train, "valid": valid})
        return output

    def split(self, frame: pl.DataFrame | None = None) -> dict[str, pl.DataFrame]:
        """Return fold 0 as a plain holdout for API compatibility."""
        fold = self.folds(frame)[0]
        return {"train": fold["train"], "valid": fold["valid"]}


class WalkForwardSplitter:
    """Expanding or rolling walk-forward folds for honest time-series validation.

    Purpose: evaluate models across several chronological validation windows
    instead of one seasonal holdout. Logic: split the ordered timeline into
    ``n_splits + 1`` contiguous blocks; fold ``i`` validates on block ``i+1``
    and trains on the preceding blocks, optionally keeping only the last
    ``train_window`` units (rolling) and dropping ``gap + embargo`` units at
    each train/valid boundary.

    Args:
        time_col: Column used for chronological ordering.
        n_splits: Number of walk-forward validation folds (>= 1).
        gap: Units dropped between train and validation (use horizon).
        embargo: Extra units dropped at the boundary.
        train_window: Optional maximum number of training units per fold; None
            keeps all prior history (expanding window).
        key_col: Optional row key checked for cross-role duplicates.
        by_timestamp: Treat unique timestamps as units instead of rows.
    """

    method = "walk_forward"

    def __init__(
        self,
        time_col: str,
        n_splits: int = 5,
        *,
        gap: int = 0,
        embargo: int = 0,
        train_window: int | None = None,
        key_col: str | None = None,
        by_timestamp: bool = True,
    ) -> None:
        if int(n_splits) != n_splits or n_splits < 1:
            raise SplitError(f"n_splits must be a positive integer, got {n_splits!r}")
        if int(gap) != gap or gap < 0:
            raise SplitError(f"gap must be a non-negative integer, got {gap!r}")
        if int(embargo) != embargo or embargo < 0:
            raise SplitError(f"embargo must be a non-negative integer, got {embargo!r}")
        if train_window is not None and (
            int(train_window) != train_window or train_window < 1
        ):
            raise SplitError("train_window must be a positive integer or None")
        self.time_col = time_col
        self.n_splits = int(n_splits)
        self.gap = int(gap)
        self.embargo = int(embargo)
        self.train_window = int(train_window) if train_window is not None else None
        self.key_col = key_col
        self.by_timestamp = bool(by_timestamp)
        self._boundary_gap = self.gap + self.embargo

    def folds(self, frame: pl.DataFrame | None = None) -> list[dict[str, Any]]:
        """Return one ``{"fold", "train", "valid"}`` frame pair per fold."""
        data = _as_frame(frame).clone()
        if self.time_col not in data.columns:
            raise SplitError(f"time column {self.time_col!r} is absent")
        if self.by_timestamp and data[self.time_col].null_count():
            raise SplitError(f"time column {self.time_col!r} contains null values")
        data = data.sort(self.time_col, nulls_last=True, maintain_order=True)
        units = (
            data[self.time_col].unique(maintain_order=True)
            if self.by_timestamp
            else pl.arange(0, data.height, eager=True)
        )
        n_units = units.len()
        if n_units < self.n_splits + 2:
            raise SplitError(
                f"walk-forward needs at least {self.n_splits + 2} units, got {n_units}"
            )
        boundaries = np.linspace(0, n_units, self.n_splits + 2, dtype=int)
        output: list[dict[str, Any]] = []
        for fold in range(self.n_splits):
            valid_start = int(boundaries[fold + 1])
            valid_stop = int(boundaries[fold + 2])
            train_stop = valid_start - self._boundary_gap
            if train_stop <= 0:
                raise SplitError(f"fold {fold} has no training units after gap/embargo")
            train_start = (
                max(0, train_stop - self.train_window)
                if self.train_window is not None
                else 0
            )
            if self.by_timestamp:
                train_lo = units[train_start]
                train_hi = units[train_stop - 1]
                valid_lo = units[valid_start]
                valid_hi = units[valid_stop - 1]
                train = data.filter(
                    (pl.col(self.time_col) >= train_lo)
                    & (pl.col(self.time_col) <= train_hi)
                )
                valid = data.filter(
                    (pl.col(self.time_col) >= valid_lo)
                    & (pl.col(self.time_col) <= valid_hi)
                )
            else:
                train = data.slice(train_start, train_stop - train_start)
                valid = data.slice(valid_start, valid_stop - valid_start)
            parts = _check_roles({"train": train, "test": valid})
            _assert_disjoint(parts, self.key_col)
            output.append(
                {"fold": fold, "train": parts["train"], "valid": parts["test"]}
            )
        return output

    def split(self, frame: pl.DataFrame | None = None) -> dict[str, pl.DataFrame]:
        """Return fold 0 as a plain holdout for API compatibility."""
        fold = self.folds(frame)[0]
        return {"train": fold["train"], "valid": fold["valid"]}


class KFoldSplitter:
    """K-fold cross-validation over one frame.

    A holdout answers "how does the model do on unseen rows". K-fold answers
    "how much does that number move when the unseen rows change", which is the
    question a 5 000-row pool actually needs. Each fold gets its own train and
    validation frames; the caller decides what to do with the test set.

    Three variants, chosen by what the caller passes:

    - ``group_col`` only      -> ``GroupKFold``: a verbatim never spans two folds;
    - ``stratify`` only       -> ``StratifiedKFold``: the class mix follows;
    - both                    -> ``StratifiedGroupKFold``;
    - neither                 -> ``KFold``.
    """

    method = "kfold"

    def __init__(
        self,
        n_splits: int = 5,
        *,
        shuffle: bool = True,
        seed: int = 42,
        stratify: str | None = None,
        group_col: str | None = None,
        key_col: str | None = None,
    ) -> None:
        if int(n_splits) < 2:
            raise SplitError(f"n_splits must be at least 2, got {n_splits}")
        self.n_splits = int(n_splits)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.stratify = stratify
        self.group_col = group_col
        self.key_col = key_col

    def folds(self, frame: pl.DataFrame | None = None) -> list[dict[str, pl.DataFrame]]:
        """Return one ``{"train", "valid"}`` pair per fold."""
        data = _as_frame(frame)
        if data.is_empty():
            raise SplitError("cannot fold an empty frame")
        indices = self._indices(data)
        output: list[dict[str, pl.DataFrame]] = []
        for fold, (train_index, valid_index) in enumerate(indices):
            parts = _check_roles(
                {
                    "train": _take_rows(data, train_index),
                    "test": _take_rows(data, valid_index),
                }
            )
            _assert_disjoint(parts, self.key_col)
            output.append(
                {"fold": fold, "train": parts["train"], "valid": parts["test"]}
            )
        return output

    def fold_summaries(
        self, frame: pl.DataFrame | None = None, *, target_col: str | None = None
    ) -> list[dict[str, Any]]:
        """Return fold sizes and target shares using vectorized NumPy without copying DataFrames.

        Purpose: Avoid materializing 2.2M+ row DataFrames and running Python row-by-row
        key checks when only fold summary counts and class proportions are needed.
        Logic: Compute fold indices once, verify index/key disjointness via vectorized
        ``np.intersect1d`` on integer factorized keys, and compute ``target_share``
        via ``np.bincount`` on integer factorized target labels.

        Args:
            frame: Input DataFrame containing split/target/key/group columns.
            target_col: Optional target column name for ``target_share``.

        Returns:
            List of dicts ``{fold, n_train, n_valid[, target_share]}``.
        """
        data = _as_frame(frame)
        if data.is_empty():
            raise SplitError("cannot fold an empty frame")
        indices = self._indices(data)

        key_codes: np.ndarray | None = None
        key_uniques: np.ndarray | None = None
        if self.key_col:
            if self.key_col not in data.columns:
                raise SplitError(
                    f"key column {self.key_col!r} is absent from the frame"
                )
            raw_keys = data[self.key_col]
            if raw_keys.dtype in (pl.String, pl.Categorical, pl.Object):
                lookup: dict[Any, int] = {}
                unique_values: list[Any] = []
                codes: list[int] = []
                for value in raw_keys.to_list():
                    if value not in lookup:
                        lookup[value] = len(unique_values)
                        unique_values.append(value)
                    codes.append(lookup[value])
                key_codes = np.asarray(codes, dtype=np.int64)
                key_uniques = np.asarray(unique_values, dtype=object)
            else:
                key_codes = raw_keys.to_numpy()
                key_uniques = None
        else:
            key_uniques = None

        share_col = target_col or self.stratify
        target_codes: np.ndarray | None = None
        target_uniques: np.ndarray | None = None
        if share_col and share_col in data.columns:
            share_values = data[share_col].cast(pl.String).fill_null("nan").to_list()
            labels = sorted(set(share_values))
            label_codes = {label: position for position, label in enumerate(labels)}
            target_codes = np.asarray(
                [label_codes[value] for value in share_values], dtype=np.int64
            )
            target_uniques = np.asarray(labels, dtype=object)

        rows: list[dict[str, Any]] = []
        for fold, (train_index, valid_index) in enumerate(indices):
            if train_index.size == 0 or valid_index.size == 0:
                empty = [
                    role
                    for role, idx in (("train", train_index), ("test", valid_index))
                    if idx.size == 0
                ]
                raise SplitError(f"empty split(s): {empty}")
            if np.intersect1d(train_index, valid_index).size > 0:
                raise SplitError(
                    f"fold {fold} shares row indices between train and valid"
                )
            if key_codes is not None:
                overlap = np.intersect1d(key_codes[train_index], key_codes[valid_index])
                if overlap.size > 0:
                    bad = (
                        key_uniques[int(overlap[0])]
                        if key_uniques is not None
                        else overlap[0]
                    )
                    raise SplitError(
                        f"{self.key_col}={bad!r} appears in both train and test"
                    )
            row: dict[str, Any] = {
                "fold": fold,
                "n_train": int(train_index.size),
                "n_valid": int(valid_index.size),
            }
            if target_codes is not None and target_uniques is not None:
                counts = np.bincount(
                    target_codes[valid_index], minlength=len(target_uniques)
                )
                total = float(valid_index.size)
                row["target_share"] = {
                    str(label): round(int(count) / total, 4)
                    for label, count in zip(target_uniques, counts, strict=True)
                    if count > 0
                }
            rows.append(row)
        return rows

    def split(self, frame: pl.DataFrame | None = None) -> dict[str, pl.DataFrame]:
        """Fold 0 as a plain holdout, so a k-fold splitter drops into a holdout API."""
        fold = self.folds(frame)[0]
        return {"train": fold["train"], "valid": fold["valid"]}

    def _indices(self, data: pl.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        from sklearn.model_selection import (
            GroupKFold,
            KFold,
            StratifiedGroupKFold,
            StratifiedKFold,
        )

        stratify: np.ndarray | None = None
        if self.stratify:
            if self.stratify not in data.columns:
                raise SplitError(f"stratify column {self.stratify!r} is absent")
            labels = data[self.stratify].cast(pl.String).fill_null("nan")
            if (
                int(labels.value_counts()["count"].min()) < self.n_splits
                and not self.group_col
            ):
                # A class with fewer members than folds cannot be stratified;
                # falling back is better than dropping rows from a fold.
                stratify = None
            else:
                stratify = labels.to_numpy()

        groups: np.ndarray | None = None
        if self.group_col:
            if self.group_col not in data.columns:
                raise SplitError(f"group column {self.group_col!r} is absent")
            groups = data[self.group_col].cast(pl.String).fill_null("nan").to_numpy()

        sample_index = np.arange(data.height)
        if groups is not None and stratify is not None:
            splitter = StratifiedGroupKFold(
                n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.seed
            )
            return list(splitter.split(sample_index, stratify, groups))
        if groups is not None:
            splitter = GroupKFold(n_splits=self.n_splits)
            return list(splitter.split(sample_index, groups=groups))
        if stratify is not None:
            splitter = StratifiedKFold(
                n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.seed
            )
            return list(splitter.split(sample_index, stratify))
        splitter = KFold(
            n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.seed
        )
        return list(splitter.split(sample_index))


class MultilabelStratifiedKFoldSplitter:
    """Iterative stratification for multi-label datasets (Sechidis et al., 2011).

    Balances the prevalence of every binary target column across folds without
    requiring GPL dependencies.
    """

    method = "multilabel_stratified_kfold"

    def __init__(
        self,
        label_cols: list[str] | tuple[str, ...],
        n_splits: int = 5,
        *,
        shuffle: bool = True,
        seed: int = 42,
        key_col: str | None = None,
    ) -> None:
        if int(n_splits) < 2:
            raise SplitError(f"n_splits must be >= 2, got {n_splits}")
        if not label_cols:
            raise SplitError("label_cols must be non-empty")
        self.label_cols = tuple(label_cols)
        self.n_splits = int(n_splits)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.key_col = key_col

    def _assign_folds(self, data: pl.DataFrame) -> np.ndarray:
        missing = [c for c in self.label_cols if c not in data.columns]
        if missing:
            raise SplitError(f"label column(s) absent: {missing}")
        y = np.column_stack(
            [
                (data[c].fill_null(0).to_numpy() > 0).astype(np.int64)
                for c in self.label_cols
            ]
        )
        n_samples, n_labels = y.shape
        if n_samples < self.n_splits:
            raise SplitError(f"need at least {self.n_splits} rows, got {n_samples}")
        rng = np.random.default_rng(self.seed)
        desired_fold = np.full(
            self.n_splits, n_samples / self.n_splits, dtype=np.float64
        )
        desired_label = y.sum(axis=0, dtype=np.float64)[:, None] / self.n_splits
        desired_label = np.repeat(desired_label, self.n_splits, axis=1)
        fold_of = np.full(n_samples, -1, dtype=np.int64)
        unassigned = np.ones(n_samples, dtype=bool)
        if self.shuffle:
            tie_order = rng.permutation(n_samples)
        else:
            tie_order = np.arange(n_samples)
        pos_of = np.empty(n_samples, dtype=np.int64)
        pos_of[tie_order] = np.arange(n_samples)

        while np.any(unassigned):
            counts = y[unassigned].sum(axis=0)
            positive_labels = np.flatnonzero(counts > 0)
            if positive_labels.size == 0:
                rem = np.flatnonzero(unassigned)
                rem = rem[np.argsort(pos_of[rem])]
                for idx in rem:
                    f = int(np.argmax(desired_fold))
                    fold_of[idx] = f
                    desired_fold[f] -= 1.0
                    unassigned[idx] = False
                break
            min_count = counts[positive_labels].min()
            candidates_lbl = positive_labels[counts[positive_labels] == min_count]
            chosen_lbl = int(
                rng.choice(candidates_lbl) if self.shuffle else candidates_lbl[0]
            )
            sample_ids = np.flatnonzero(unassigned & (y[:, chosen_lbl] == 1))
            sample_ids = sample_ids[np.argsort(pos_of[sample_ids])]
            for idx in sample_ids:
                scores = desired_label[chosen_lbl]
                max_val = scores.max()
                tied = np.flatnonzero(np.isclose(scores, max_val))
                if tied.size > 1:
                    sub_max = desired_fold[tied].max()
                    tied = tied[np.isclose(desired_fold[tied], sub_max)]
                f = int(rng.choice(tied) if self.shuffle and tied.size > 1 else tied[0])
                fold_of[idx] = f
                desired_fold[f] -= 1.0
                desired_label[:, f] -= y[idx]
                unassigned[idx] = False
        return fold_of

    def folds(self, frame: pl.DataFrame | None = None) -> list[dict[str, Any]]:
        data = _as_frame(frame)
        if data.is_empty():
            raise SplitError("cannot fold an empty frame")
        fold_of = self._assign_folds(data)
        output: list[dict[str, Any]] = []
        for fold in range(self.n_splits):
            val_idx = np.flatnonzero(fold_of == fold)
            trn_idx = np.flatnonzero(fold_of != fold)
            parts = _check_roles(
                {"train": _take_rows(data, trn_idx), "test": _take_rows(data, val_idx)}
            )
            _assert_disjoint(parts, self.key_col)
            output.append(
                {"fold": fold, "train": parts["train"], "valid": parts["test"]}
            )
        return output

    def split(self, frame: pl.DataFrame | None = None) -> dict[str, pl.DataFrame]:
        fold = self.folds(frame)[0]
        return {"train": fold["train"], "valid": fold["valid"]}


class PanelTimeSeriesSplitter:
    """Chronological purged splitter for multi-entity panel time series.

    Combines timestamp-aligned purging/embargo (reusing
    :class:`PurgedTimeSeriesSplitter`) with optional entity holdout so users
    can evaluate strictly on future timestamps *and* unseen entities.
    """

    method = "panel_time_series"

    def __init__(
        self,
        time_col: str,
        group_col: str,
        *,
        test_size: float = 0.2,
        valid_size: float = 0.0,
        calib_size: float = 0.0,
        horizon: int = 0,
        embargo: int = 0,
        label_end_col: str | None = None,
        holdout_groups_frac: float = 0.0,
        seed: int = 42,
        key_col: str | None = None,
    ) -> None:
        self.time_col = time_col
        self.group_col = group_col
        self.test_size = _fraction(test_size, "test_size")
        self.valid_size = _fraction(valid_size, "valid_size")
        self.calib_size = _fraction(calib_size, "calib_size")
        self.horizon = int(horizon)
        self.embargo = int(embargo)
        self.label_end_col = label_end_col
        self.holdout_groups_frac = _fraction(holdout_groups_frac, "holdout_groups_frac")
        self.seed = int(seed)
        self.key_col = key_col

    def split(self, frame: pl.DataFrame | None = None) -> dict[str, pl.DataFrame]:
        """Return chronological panel splits (plus optional ``test_unseen_groups``)."""
        data = _as_frame(frame).clone()
        if self.group_col not in data.columns:
            raise SplitError(f"group column {self.group_col!r} is absent")
        if self.holdout_groups_frac > 0.0:
            groups = np.array(
                sorted(data[self.group_col].drop_nulls().unique().to_list()),
                dtype=object,
            )
            n_holdout = max(1, int(round(groups.size * self.holdout_groups_frac)))
            if n_holdout >= groups.size:
                raise SplitError("holdout_groups_frac leaves no training entities")
            rng = np.random.default_rng(self.seed)
            rng.shuffle(groups)
            unseen_groups = set(groups[:n_holdout])
            is_unseen = data[self.group_col].is_in(list(unseen_groups)).fill_null(False)
            seen_df = data.filter(~is_unseen)
            unseen_df = data.filter(is_unseen)
        else:
            seen_df = data
            unseen_df = None

        parts = TemporalSplitter(
            self.time_col,
            test_size=self.test_size,
            valid_size=self.valid_size,
            calib_size=self.calib_size,
            key_col=self.key_col,
            gap=self.horizon,
            embargo=self.embargo,
            by_timestamp=True,
        ).split(seen_df)
        if self.label_end_col:
            if self.label_end_col not in data.columns:
                raise SplitError(f"label_end column {self.label_end_col!r} is absent")
            ordered = [r for r in ("train", "calib", "valid", "test") if r in parts]
            for left_r, right_r in zip(ordered, ordered[1:], strict=False):
                right_start = parts[right_r][self.time_col].min()
                parts[left_r] = parts[left_r].filter(
                    pl.col(self.label_end_col).is_not_null()
                    & (pl.col(self.label_end_col) < right_start)
                )
        if unseen_df is not None and not unseen_df.is_empty():
            test_start = parts["test"][self.time_col].min()
            future_unseen = unseen_df.filter(pl.col(self.time_col) >= test_start)
            if not future_unseen.is_empty():
                parts["test_unseen_groups"] = future_unseen
        return parts


def recommend_splitter(
    dataset_kind: str,
    *,
    time_col: str | None = None,
    group_col: str | None = None,
    stratify: str | None = None,
    label_cols: list[str] | tuple[str, ...] = (),
    horizon: int = 0,
    embargo: int = 0,
    n_splits: int = 5,
    test_size: float = 0.2,
    valid_size: float = 0.0,
    seed: int = 42,
) -> Any:
    """Return a leak-safe default splitter matching ``dataset_kind``.

    Supported kinds: ``"tabular_iid"``, ``"imbalanced"``, ``"multilabel"``,
    ``"grouped"``, ``"timeseries"``, and ``"panel"``.
    """
    kind = dataset_kind.strip().lower()
    if kind == "tabular_iid":
        return KFoldSplitter(
            n_splits=n_splits, shuffle=True, seed=seed, stratify=stratify
        )
    if kind == "imbalanced":
        if not stratify:
            raise SplitError(
                "imbalanced split recommendation requires stratify=<target>"
            )
        return KFoldSplitter(
            n_splits=n_splits, shuffle=True, seed=seed, stratify=stratify
        )
    if kind == "multilabel":
        return MultilabelStratifiedKFoldSplitter(
            label_cols=label_cols, n_splits=n_splits, shuffle=True, seed=seed
        )
    if kind == "grouped":
        if not group_col:
            raise SplitError("grouped split recommendation requires group_col")
        return KFoldSplitter(
            n_splits=n_splits,
            shuffle=True,
            seed=seed,
            stratify=stratify,
            group_col=group_col,
        )
    if kind == "timeseries":
        if not time_col:
            raise SplitError("timeseries split recommendation requires time_col")
        return PurgedTimeSeriesSplitter(
            time_col, n_splits=n_splits, horizon=horizon, embargo=embargo
        )
    if kind == "panel":
        if not time_col or not group_col:
            raise SplitError(
                "panel split recommendation requires time_col and group_col"
            )
        return PanelTimeSeriesSplitter(
            time_col,
            group_col,
            test_size=test_size,
            valid_size=valid_size,
            horizon=horizon,
            embargo=embargo,
            seed=seed,
        )
    raise SplitError(
        f"unknown dataset_kind {dataset_kind!r}; expected one of "
        "tabular_iid, imbalanced, multilabel, grouped, timeseries, panel"
    )


def fold_frame(
    frame: pl.DataFrame,
    *,
    n_splits: int = 5,
    shuffle: bool = True,
    seed: int = 42,
    stratify: str | None = None,
    group_col: str | None = None,
    key_col: str | None = None,
) -> list[dict[str, pl.DataFrame]]:
    """Shortcut for :class:`KFoldSplitter`: one ``{"train", "valid"}`` per fold."""
    return KFoldSplitter(
        n_splits,
        shuffle=shuffle,
        seed=seed,
        stratify=stratify,
        group_col=group_col,
        key_col=key_col,
    ).folds(frame)


def split_frame(
    frame: pl.DataFrame,
    method: str = "random",
    test_size: float = 0.2,
    valid_size: float = 0.0,
    seed: int = 42,
    stratify: str | None = None,
    group_col: str | None = None,
    time_col: str | None = None,
    key_col: str | None = None,
    calib_size: float = 0.0,
    gap: int = 0,
    embargo: int = 0,
    by_timestamp: bool = True,
) -> dict[str, pl.DataFrame]:
    """Split one frame with the named method.

    ``percentage`` is an accepted alias of ``random``: both draw a share of the
    rows, and a study should not have to know which name the library prefers.
    Temporal splits accept ``calib_size``, ``gap``, ``embargo`` and
    ``by_timestamp`` to keep time-series boundaries leak-free.
    """
    if str(method).lower() in {"random", "percentage"}:
        splitter = RandomSplitter(
            test_size=test_size,
            valid_size=valid_size,
            seed=seed,
            stratify=stratify,
            group_col=group_col,
            key_col=key_col,
        )
    elif str(method).lower() == "temporal":
        if not time_col:
            raise SplitError("temporal split needs a time column")
        splitter = TemporalSplitter(
            time_col,
            test_size=test_size,
            valid_size=valid_size,
            calib_size=calib_size,
            key_col=key_col,
            gap=gap,
            embargo=embargo,
            by_timestamp=by_timestamp,
        )
    else:
        raise SplitError(
            f"unknown split method {method!r}; expected percentage, random or temporal"
        )
    return splitter.split(frame)


# ---------------------------------------------------------------------------
# config resolution
# ---------------------------------------------------------------------------
def read_source(store: Store | None, source: str | Path) -> pl.DataFrame:
    """Read one dataset ref (``name@v2``) or one CSV/parquet path."""
    from kalibrium import datasets

    text = str(source)
    path = Path(text).expanduser()
    looks_like_path = (
        path.suffix.lower() in {".csv", ".tsv", ".parquet"} or path.exists()
    )
    if looks_like_path and path.exists():
        return datasets.read_table(path)
    if store is None:
        raise SplitError(
            f"{text!r} is not an existing file and no store was given to resolve a dataset ref"
        )
    try:
        return datasets.load(store, text)
    except (KeyError, ValueError) as exc:
        raise SplitError(f"cannot load split source {text!r}: {exc}") from exc


def _data_block(config: Mapping[str, Any]) -> Mapping[str, Any]:
    block = config.get("data", {})
    return block if isinstance(block, Mapping) else {}


def _split_block(config: Mapping[str, Any]) -> Mapping[str, Any]:
    block = _data_block(config).get("split", {})
    return block if isinstance(block, Mapping) else {}


def _role_sources(data: Mapping[str, Any]) -> dict[str, str]:
    """Return the explicit role -> source mapping of a ``data:`` block."""
    for key in ("sources", "files", "datasets"):
        block = data.get(key)
        if isinstance(block, Mapping) and block:
            return {str(role): str(source) for role, source in block.items()}
    explicit = {
        role: str(data[role])
        for role in ROLES
        if isinstance(data.get(role), str) and data[role]
    }
    if explicit:
        return explicit
    return {}


def resolve_splits(
    store: Store | None,
    config: Mapping[str, Any],
    *,
    validate_key: bool = True,
) -> dict[str, pl.DataFrame]:
    """Return ``train``/``valid``/``test`` frames from a resolved config.

    Precedence:

    1. ``data.sources`` (or ``data.files``, ``data.datasets``) — one source per
       role, the explicit case.
    2. ``data.dataset`` (or ``data.source``) plus ``data.split`` — one source,
       split by percentage (random) or by date (temporal).
    3. ``data.train``/``data.valid``/``data.test`` refs — explicit roles.
    4. ``data.train`` plus ``data.split`` — the train ref is the source.
    """
    data = _data_block(config)
    if not data:
        raise SplitError("config has no data block")
    spec = _split_block(config)
    key_col = spec.get("key") or spec.get("key_col") or data.get("key_column")
    stratify = spec.get("stratify") or spec.get("stratify_col")
    if stratify is True:
        stratify = str(data.get("target_column") or "target")
    stratify = str(stratify) if stratify else None
    group_col = spec.get("group") or spec.get("group_col")
    group_col = str(group_col) if group_col else None
    time_col = spec.get("time") or spec.get("time_col")
    time_col = str(time_col) if time_col else None
    seed = int(spec.get("seed", config.get("project", {}).get("seed", 42)))
    test_size = float(spec.get("test_size", 0.2))
    valid_size = float(spec.get("valid_size", 0.0))
    calib_size = float(spec.get("calib_size", 0.0))
    gap = int(spec.get("gap", 0))
    embargo = int(spec.get("embargo", 0))
    raw_method = spec.get("method")
    if raw_method is None:
        # A declared time column is a strong hint that shuffling would leak.
        method = "temporal" if time_col else "random"
    else:
        method = str(raw_method).lower()

    sources = _role_sources(data)
    if sources and len(sources) >= 2:
        parts = {role: read_source(store, source) for role, source in sources.items()}
        if validate_key and key_col:
            _assert_disjoint(parts, str(key_col))
        return _check_roles(parts)

    single = data.get("dataset") or data.get("source")
    if single is None and "train" in sources:
        single = sources["train"]
    if single is None:
        raise SplitError(
            "data block names neither roles (train/test) nor a dataset to split"
        )
    frame = read_source(store, str(single))
    parts = split_frame(
        frame,
        method=method,
        test_size=test_size,
        valid_size=valid_size,
        seed=seed,
        stratify=stratify,
        group_col=group_col,
        time_col=time_col,
        key_col=str(key_col) if (validate_key and key_col) else None,
        calib_size=calib_size,
        gap=gap,
        embargo=embargo,
    )
    return parts


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def audit_temporal_split(
    parts: Mapping[str, pl.DataFrame],
    *,
    time_col: str,
    frame: pl.DataFrame | None = None,
    min_gap: int = 0,
    by_timestamp: bool = True,
) -> dict[str, Any]:
    """Audit chronological order and gap between split roles to catch leaks.

    Purpose: prove that train/calib/valid/test are strictly ordered and that
    the configured purge gap is respected when the full source frame is known.
    Logic: validate time columns, compare min/max timestamps of adjacent
    canonical roles, reject overlapping timestamps, and count missing source
    units between boundaries.

    Args:
        parts: Mapping role -> split frame.
        time_col: Timestamp column present in every split.
        frame: Optional full source frame used to measure skipped units.
        min_gap: Minimum number of unique timeline units required between
            adjacent roles (for example ``horizon``).
        by_timestamp: Measure gaps in unique timestamps rather than row count.

    Returns:
        Summary with per-role ranges, boundary gaps and ``ok: True``.

    Raises:
        SplitError: when a role is out of order, overlaps, has null times, or
            has fewer than ``min_gap`` units between adjacent boundaries.
    """
    canonical = ("train", "calib", "valid", "test")
    unknown = sorted(set(parts) - set(canonical))
    if unknown:
        raise SplitError(f"unknown split role(s): {unknown}")
    present = [role for role in canonical if role in parts]
    if len(present) < 2:
        raise SplitError("audit needs at least two split roles")
    if int(min_gap) != min_gap or min_gap < 0:
        raise SplitError(f"min_gap must be >= 0, got {min_gap!r}")
    ranges: list[dict[str, Any]] = []
    for role in present:
        data = _as_frame(parts[role])
        if time_col not in data.columns:
            raise SplitError(f"time column {time_col!r} is absent from {role}")
        if data[time_col].null_count():
            raise SplitError(f"time column {time_col!r} has nulls in {role}")
        minimum = data[time_col].min()
        maximum = data[time_col].max()
        ranges.append(
            {
                "role": role,
                "n_rows": int(data.height),
                "min": str(minimum),
                "max": str(maximum),
                "_min": minimum,
                "_max": maximum,
            }
        )
    # Reject any timestamp shared by two roles (panel rows stay in one role).
    seen: dict[Any, str] = {}
    for role in present:
        for value in parts[role][time_col].unique().to_list():
            previous = seen.get(value)
            if previous is not None:
                raise SplitError(
                    f"timestamp {value!r} leaks across {previous} and {role}"
                )
            seen[value] = role
    source: pl.DataFrame | None = None
    frame_units: list[Any] | None = None
    if frame is not None:
        source = _as_frame(frame)
        if time_col not in source.columns:
            raise SplitError(f"time column {time_col!r} is absent from source")
        if by_timestamp:
            frame_units = source[time_col].drop_nulls().unique().sort().to_list()
    boundaries: list[dict[str, Any]] = []
    for left, right in zip(ranges, ranges[1:], strict=False):
        if not left["_max"] < right["_min"]:
            raise SplitError(
                f"{left['role']} and {right['role']} are not strictly chronological"
            )
        gap_units: int | None = None
        if source is not None and by_timestamp and frame_units is not None:
            import bisect

            left_index = bisect.bisect_left(frame_units, left["_max"])
            right_index = bisect.bisect_left(frame_units, right["_min"])
            gap_units = max(0, right_index - left_index - 1)
        elif source is not None:
            gap_units = source.filter(
                (pl.col(time_col) > left["_max"]) & (pl.col(time_col) < right["_min"])
            ).height
        if gap_units is not None and gap_units < int(min_gap):
            raise SplitError(
                f"only {gap_units} unit(s) between {left['role']} and "
                f"{right['role']}, expected >= {min_gap}"
            )
        if gap_units is None and min_gap > 0:
            raise SplitError(
                "full source frame is required to verify min_gap in unique timestamps"
            )
        boundaries.append(
            {
                "left": left["role"],
                "right": right["role"],
                "left_max": left["max"],
                "right_min": right["min"],
                "gap_units": gap_units,
            }
        )
    return {
        "ok": True,
        "time_col": time_col,
        "min_gap": int(min_gap),
        "roles": [
            {key: value for key, value in row.items() if not key.startswith("_")}
            for row in ranges
        ],
        "boundaries": boundaries,
    }


def describe_splits(parts: Mapping[str, pl.DataFrame]) -> list[dict[str, Any]]:
    """One row per role: size, share, first and last index."""
    from kalibrium.hashing import dataset_digest

    total = sum(len(frame) for frame in parts.values())
    rows: list[dict[str, Any]] = []
    for role, frame in parts.items():
        rows.append(
            {
                "role": role,
                "n_rows": int(len(frame)),
                "share": float(len(frame) / total) if total else 0.0,
                "n_cols": int(frame.shape[1]),
                "digest": dataset_digest(frame) if not frame.is_empty() else "",
            }
        )
    return rows


def write_splits(
    parts: Mapping[str, pl.DataFrame],
    directory: str | Path,
    plan: SplitPlan | None = None,
) -> dict[str, Any]:
    """Write one parquet per role plus ``split.yaml`` into ``directory``."""
    from kalibrium import configs, datasets

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    for role, frame in parts.items():
        path = target / f"{role}.parquet"
        datasets.write_parquet_atomic(frame, path)
        files.append(path.name)
    summary = describe_splits(parts)
    payload = {
        "plan": plan.to_dict() if plan is not None else {"method": "explicit"},
        "roles": summary,
        "files": files,
    }
    (target / "split.yaml").write_text(configs.dump_yaml(payload), encoding="utf-8")
    return {"directory": str(target), "files": files, "roles": summary}
