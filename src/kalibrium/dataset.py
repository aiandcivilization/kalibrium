"""One dataset and the splits you can draw from it, in one object.

Splitting is the place where a study quietly lies: a random draw over a
deduplicated pool puts the same verbatim in train and test, a temporal draw
without a review leaves the last months under-represented, and a single holdout
cannot tell a real gain from a lucky draw. This module gives the dataset the
three methods that answer those questions, with the metadata (key, target, time,
group) needed to make them honest.

    dataset = Dataset.from_store(store, "all@latest", key="experience_id",
                                 target="satisfaction_globale",
                                 time="rep_date_reponse", group="commentaire")

    parts = dataset.percentage(test_size=0.10, valid_size=0.10, seed=42)
    parts = dataset.temporal(test_size=0.10, valid_size=0.10)
    for fold in dataset.kfold(n_splits=5, stratify=True):
        model.fit(fold.train)
        score(model, fold.valid)

Every method returns plain frames and refuses a draw that repeats a key across
roles: the class is a convenience over :mod:`kalibrium.splits`, not a second
definition of a split.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
from kalibrium.splits import (
    KFoldSplitter,
    SplitError,
    split_frame,
)

if TYPE_CHECKING:
    from kalibrium.store import Store

__all__ = ["Dataset", "Fold", "keep_groups_together_across"]

ROLES = ("train", "valid", "test")


@dataclass(frozen=True)
class Fold:
    """One fold of a k-fold draw: the rows that train, the rows that score."""

    index: int
    train: pl.DataFrame
    valid: pl.DataFrame

    @property
    def n_train(self) -> int:
        return len(self.train)

    @property
    def n_valid(self) -> int:
        return len(self.valid)

    def to_dict(self) -> dict[str, int]:
        return {"fold": self.index, "n_train": self.n_train, "n_valid": self.n_valid}


@dataclass
class Dataset:
    """A frame plus the column roles every split method needs.

    `key` is the row identity used to refuse a leak; `target` is the label
    (stratification); `time` is the date a temporal draw sorts on; `group` is the
    unit that must never be split (a verbatim, a customer, a case).
    """

    frame: pl.DataFrame
    name: str = ""
    key: str | None = None
    target: str | None = None
    time: str | None = None
    group: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # -- construction --------------------------------------------------------
    def __post_init__(self) -> None:
        if not isinstance(self.frame, pl.DataFrame):
            raise SplitError("Dataset.frame must be a polars DataFrame")
        if self.frame.is_empty():
            raise SplitError(f"{self.name or 'dataset'} is empty")
        for role, column in (
            ("key", self.key),
            ("target", self.target),
            ("time", self.time),
            ("group", self.group),
        ):
            if column and column not in self.frame.columns:
                raise SplitError(
                    f"{self.name or 'dataset'}: {role} column {column!r} is absent"
                )

    @classmethod
    def from_frame(cls, frame: pl.DataFrame, **kwargs: Any) -> Dataset:
        """Wrap an in-memory frame."""
        return cls(frame=frame, **kwargs)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        columns: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> Dataset:
        """Read one CSV or parquet file, optionally projecting ``columns``."""
        from kalibrium import datasets

        table = datasets.read_table(Path(path), columns=columns)
        return cls(frame=table, name=kwargs.pop("name", Path(path).stem), **kwargs)

    @classmethod
    def from_store(
        cls,
        store: Store,
        ref: str,
        columns: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> Dataset:
        """Read one immutable dataset version (``name@v2``, ``name@digest``)."""
        from kalibrium import datasets

        return cls(
            frame=datasets.load(store, ref, columns=columns),
            name=kwargs.pop("name", str(ref)),
            **kwargs,
        )

    @classmethod
    def from_config(cls, store: Store | None, config: Mapping[str, Any]) -> Dataset:
        """Build from the `data:` block of a resolved experiment config."""
        data = config.get("data") or {}
        spec = data.get("split") or {}
        source = data.get("dataset") or data.get("source") or data.get("train")
        if not source:
            raise SplitError("config has no data.source, data.dataset or data.train")
        base = (
            cls.from_store(store, str(source)) if store else cls.from_file(str(source))
        )
        return cls(
            frame=base.frame,
            name=str(source),
            key=spec.get("key") or data.get("key_column"),
            target=data.get("target_column"),
            time=spec.get("time") or spec.get("time_col") or data.get("date_column"),
            group=spec.get("group") or spec.get("group_col"),
        )

    # -- inspection ----------------------------------------------------------
    def __len__(self) -> int:
        return len(self.frame)

    def summary(self) -> dict[str, Any]:
        """Rows, period and target distribution, for a manifest."""
        dates = None
        if self.time:
            time_values = self.frame[self.time]
            if time_values.dtype == pl.Date:
                dates = time_values
            elif isinstance(time_values.dtype, pl.Datetime):
                dates = time_values.dt.date()
            else:
                dates = (
                    time_values.cast(pl.String).str.to_datetime(strict=False).dt.date()
                )
        period = None
        if dates is not None:
            start = dates.min()
            end = dates.max()
            period = [
                "NaT" if start is None else str(start),
                "NaT" if end is None else str(end),
            ]
        target_distribution = None
        if self.target:
            counts = self.frame[self.target].drop_nulls().value_counts()
            target_distribution = {
                str(key): int(count)
                for key, count in sorted(
                    counts.iter_rows(), key=lambda pair: -int(pair[1])
                )
            }
        return {
            "name": self.name,
            "rows": int(self.frame.height),
            "columns": int(self.frame.width),
            "key": self.key,
            "target": self.target,
            "time": self.time,
            "group": self.group,
            "period": period,
            "target_distribution": target_distribution,
        }

    # -- splits --------------------------------------------------------------
    def holdout(
        self,
        method: str = "random",
        *,
        test_size: float = 0.2,
        valid_size: float = 0.0,
        seed: int = 42,
        stratify: bool | str | None = None,
        group: bool | str | None = None,
    ) -> dict[str, pl.DataFrame]:
        """One draw, by ``random`` or ``temporal``; returns ``{role: frame}``."""
        return split_frame(
            self.frame,
            method=method,
            test_size=test_size,
            valid_size=valid_size,
            seed=seed,
            stratify=self._column(stratify, self.target, "stratify"),
            group_col=self._column(group, self.group, "group"),
            time_col=self.time,
            key_col=self.key,
        )

    def percentage(
        self,
        *,
        test_size: float = 0.2,
        valid_size: float = 0.0,
        seed: int = 42,
        stratify: bool | str | None = None,
        group: bool | str | None = None,
    ) -> dict[str, pl.DataFrame]:
        """Random holdout by percentage, optionally stratified and grouped."""
        return self.holdout(
            "random",
            test_size=test_size,
            valid_size=valid_size,
            seed=seed,
            stratify=stratify,
            group=group,
        )

    def temporal(
        self,
        *,
        test_size: float = 0.2,
        valid_size: float = 0.0,
        keep_groups_together: bool = True,
    ) -> dict[str, pl.DataFrame]:
        """Last share of the timeline becomes test, the share before it validation.

        A temporal cut lands inside groups (the same verbatim written twice, one
        row on each side of the date). With `keep_groups_together`, a group that
        straddles the cut moves entirely into the later role, which keeps the
        chronology and removes the leak.
        """
        if not self.time:
            raise SplitError("temporal split needs Dataset.time")
        parts = self.holdout("temporal", test_size=test_size, valid_size=valid_size)
        if keep_groups_together and self.group:
            parts = keep_groups_together_across(parts, self.group, self.key)
            empty = [role for role, frame in parts.items() if frame.is_empty()]
            if empty:
                raise SplitError(
                    f"keeping {self.group!r} whole emptied {empty}: this group spans "
                    "the whole timeline, so a temporal cut cannot separate it"
                )
        return parts

    def kfold(
        self,
        *,
        n_splits: int = 5,
        shuffle: bool = True,
        seed: int = 42,
        stratify: bool | str | None = None,
        group: bool | str | None = None,
    ) -> list[Fold]:
        """K train/validation pairs, with the same guarantees as a holdout."""
        splitter = KFoldSplitter(
            n_splits,
            shuffle=shuffle,
            seed=seed,
            stratify=self._column(stratify, self.target, "stratify"),
            group_col=self._column(group, self.group, "group"),
            key_col=self.key,
        )
        return [
            Fold(index=int(fold["fold"]), train=fold["train"], valid=fold["valid"])
            for fold in splitter.folds(self.frame)
        ]

    def kfold_summaries(
        self,
        *,
        n_splits: int = 5,
        shuffle: bool = True,
        seed: int = 42,
        stratify: bool | str | None = None,
        group: bool | str | None = None,
    ) -> list[dict[str, Any]]:
        """Compute K-fold sizes and target shares without copying DataFrames."""
        splitter = KFoldSplitter(
            n_splits,
            shuffle=shuffle,
            seed=seed,
            stratify=self._column(stratify, self.target, "stratify"),
            group_col=self._column(group, self.group, "group"),
            key_col=self.key,
        )
        return splitter.fold_summaries(self.frame, target_col=self.target)

    def iter_kfold(self, **kwargs: Any) -> Iterator[Fold]:
        """Iterator form, for a loop that should not hold every fold at once."""
        yield from self.kfold(**kwargs)

    # -- persistence ---------------------------------------------------------
    def write(
        self, parts: Mapping[str, pl.DataFrame], directory: str | Path
    ) -> dict[str, Any]:
        """Write one parquet per role plus the manifest that pins the draw."""
        from kalibrium.splits import write_splits

        payload = write_splits(parts, directory)
        payload["dataset"] = self.summary()
        return payload

    # -- helpers -------------------------------------------------------------
    def _column(
        self, value: bool | str | None, default: str | None, role: str
    ) -> str | None:
        if value is True:
            if not default:
                raise SplitError(f"{role}=True needs Dataset.{role}")
            return default
        if isinstance(value, str):
            return value
        return None


def keep_groups_together_across(
    parts: Mapping[str, pl.DataFrame], group_col: str, key_col: str | None = None
) -> dict[str, pl.DataFrame]:
    """Move a straddling group into the later role: train -> valid -> test.

    A temporal cut is by date, so the same verbatim can land on both sides. The
    group moves forward, never backwards: chronology survives, and no group sits
    in two roles.
    """
    ordered = [role for role in ROLES if role in parts]
    moved = {role: parts[role].clone() for role in ordered}

    def group_strings(role: str) -> pl.Series:
        return moved[role][group_col].cast(pl.String).fill_null("nan")

    for earlier, later in zip(ordered, ordered[1:], strict=False):
        shared = set(group_strings(earlier).to_list()) & set(
            group_strings(later).to_list()
        )
        if not shared:
            continue
        mask = group_strings(earlier).is_in(list(shared)).fill_null(False)
        moved[later] = pl.concat([moved[later], moved[earlier].filter(mask)])
        moved[earlier] = moved[earlier].filter(~mask)
    if len(ordered) >= 3:
        first, last = ordered[0], ordered[-1]
        shared = set(group_strings(first).to_list()) & set(
            group_strings(last).to_list()
        )
        if shared:
            mask = group_strings(first).is_in(list(shared)).fill_null(False)
            moved[last] = pl.concat([moved[last], moved[first].filter(mask)])
            moved[first] = moved[first].filter(~mask)
    if key_col:
        seen: dict[str, str] = {}
        for role in ordered:
            key_values = moved[role][key_col].cast(pl.String).fill_null("nan")
            for value in key_values.to_list():
                previous = seen.get(value)
                if previous is not None:
                    raise SplitError(
                        f"{key_col}={value!r} appears in both {previous} and {role}"
                    )
                seen[value] = role
    return moved
