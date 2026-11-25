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
import pandas as pd

if TYPE_CHECKING:
    from ml_tool.store import Store

__all__ = [
    "ExplicitSplitter",
    "KFoldSplitter",
    "RandomSplitter",
    "SplitError",
    "SplitPlan",
    "TemporalSplitter",
    "describe_splits",
    "fold_frame",
    "read_source",
    "resolve_splits",
    "split_frame",
    "write_splits",
]

ROLES = ("train", "valid", "test")


class SplitError(ValueError):
    """A split that cannot be produced or that would leak rows."""


def _as_frame(value: Any) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise SplitError("splits work on pandas DataFrames")
    return value


def _fraction(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SplitError(f"{name} must be a number in [0, 1], got {value!r}") from exc
    if not 0.0 <= number < 1.0:
        raise SplitError(f"{name} must be in [0, 1), got {number}")
    return number


def _check_roles(parts: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    missing = [role for role in ("train", "test") if role not in parts]
    if missing:
        raise SplitError(f"a split needs {missing}; got {sorted(parts)}")
    empty = [role for role, frame in parts.items() if frame.empty]
    if empty:
        raise SplitError(f"empty split(s): {empty}")
    return {role: frame.reset_index(drop=True) for role, frame in parts.items()}


def _assert_disjoint(parts: Mapping[str, pd.DataFrame], key: str | None) -> None:
    """Refuse a split that repeats a row in two roles."""
    if not key:
        return
    seen: dict[Any, str] = {}
    for role, frame in parts.items():
        if key not in frame.columns:
            raise SplitError(f"key column {key!r} is absent from the {role} split")
        for value in frame[key].tolist():
            previous = seen.get(value)
            if previous is not None:
                raise SplitError(
                    f"{key}={value!r} appears in both {previous} and {role}"
                )
            seen[value] = role


@dataclass
class SplitPlan:
    """Everything needed to reproduce one split, stored next to the run."""

    method: str = "explicit"
    test_size: float = 0.2
    valid_size: float = 0.0
    seed: int = 42
    stratify: str | None = None
    group_col: str | None = None
    time_col: str | None = None
    key_col: str | None = None
    role_sources: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "test_size": self.test_size,
            "valid_size": self.valid_size,
            "seed": self.seed,
            "stratify": self.stratify,
            "group_col": self.group_col,
            "time_col": self.time_col,
            "key_col": self.key_col,
            "roles": dict(self.role_sources),
        }


class ExplicitSplitter:
    """Two or three sources, one per role: the train and test files are distinct."""

    method = "explicit"

    def __init__(self, parts: Mapping[str, pd.DataFrame]) -> None:
        self.parts = {role: _as_frame(frame).copy() for role, frame in parts.items()}

    def split(self, frame: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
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

    def split(self, frame: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
        data = _as_frame(frame).reset_index(drop=True)
        if data.empty:
            raise SplitError("cannot split an empty frame")
        if self.group_col is not None:
            parts = self._group_split(data)
        else:
            parts = self._row_split(data)
        _assert_disjoint(parts, self.key_col)
        return parts

    def _row_split(self, data: pd.DataFrame) -> dict[str, pd.DataFrame]:
        from sklearn.model_selection import train_test_split

        stratify = None
        if self.stratify and self.stratify in data.columns:
            stratify = data[self.stratify].astype(str)
            if stratify.value_counts().min() < 2:
                stratify = None
        rest, test = train_test_split(
            data,
            test_size=self.test_size,
            random_state=self.seed,
            shuffle=True,
            stratify=stratify,
        )
        parts: dict[str, pd.DataFrame] = {"test": test}
        if self.valid_size > 0:
            share = self.valid_size / (1.0 - self.test_size)
            train, valid = train_test_split(
                rest,
                test_size=share,
                random_state=self.seed,
                shuffle=True,
                stratify=rest[self.stratify].astype(str)
                if stratify is not None and self.stratify in rest.columns
                else None,
            )
            parts["train"] = train
            parts["valid"] = valid
        else:
            parts["train"] = rest
        return _check_roles(parts)

    def _group_split(self, data: pd.DataFrame) -> dict[str, pd.DataFrame]:
        if self.group_col not in data.columns:
            raise SplitError(f"group column {self.group_col!r} is absent")
        groups = np.array(sorted(data[self.group_col].dropna().unique()), dtype=object)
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
        parts = {
            "test": data[data[self.group_col].isin(test_groups)],
            "train": data[~data[self.group_col].isin(test_groups | valid_groups)],
        }
        if n_valid:
            parts["valid"] = data[data[self.group_col].isin(valid_groups)]
        return _check_roles(parts)


class TemporalSplitter:
    """Last ``test_size`` share of a time column becomes the test set."""

    method = "temporal"

    def __init__(
        self,
        time_col: str,
        test_size: float = 0.2,
        valid_size: float = 0.0,
        key_col: str | None = None,
    ) -> None:
        self.time_col = time_col
        self.test_size = _fraction(test_size, "test_size")
        self.valid_size = _fraction(valid_size, "valid_size")
        if self.test_size + self.valid_size >= 1.0:
            raise SplitError("test_size + valid_size must stay below 1")
        self.key_col = key_col

    def split(self, frame: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
        data = _as_frame(frame).copy()
        if self.time_col not in data.columns:
            raise SplitError(f"time column {self.time_col!r} is absent")
        data = data.sort_values(self.time_col, kind="stable").reset_index(drop=True)
        n_rows = len(data)
        n_test = max(1, int(round(n_rows * self.test_size)))
        n_valid = int(round(n_rows * self.valid_size))
        if n_test + n_valid >= n_rows:
            n_test = max(1, n_rows - n_valid - 1)
        test_start = n_rows - n_test
        valid_start = max(0, test_start - n_valid)
        parts = {
            "train": data.iloc[:valid_start] if n_valid else data.iloc[:test_start],
            "test": data.iloc[test_start:],
        }
        if n_valid:
            parts["valid"] = data.iloc[valid_start:test_start]
        parts = _check_roles(parts)
        _assert_disjoint(parts, self.key_col)
        return parts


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

    def folds(self, frame: pd.DataFrame | None = None) -> list[dict[str, pd.DataFrame]]:
        """Return one ``{"train", "valid"}`` pair per fold."""
        data = _as_frame(frame).reset_index(drop=True)
        if data.empty:
            raise SplitError("cannot fold an empty frame")
        indices = self._indices(data)
        output: list[dict[str, pd.DataFrame]] = []
        for fold, (train_index, valid_index) in enumerate(indices):
            parts = _check_roles(
                {
                    "train": data.iloc[train_index],
                    "test": data.iloc[valid_index],
                }
            )
            _assert_disjoint(parts, self.key_col)
            output.append(
                {"fold": fold, "train": parts["train"], "valid": parts["test"]}
            )
        return output

    def fold_summaries(
        self, frame: pd.DataFrame | None = None, *, target_col: str | None = None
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
        data = _as_frame(frame).reset_index(drop=True)
        if data.empty:
            raise SplitError("cannot fold an empty frame")
        indices = self._indices(data)

        key_codes: np.ndarray | None = None
        if self.key_col:
            if self.key_col not in data.columns:
                raise SplitError(
                    f"key column {self.key_col!r} is absent from the frame"
                )
            raw_keys = data[self.key_col]
            if raw_keys.dtype == object or pd.api.types.is_string_dtype(raw_keys):
                key_codes, key_uniques = pd.factorize(
                    raw_keys, sort=False, use_na_sentinel=False
                )
            else:
                key_codes = raw_keys.to_numpy()
                key_uniques = None
        else:
            key_uniques = None

        share_col = target_col or self.stratify
        target_codes: np.ndarray | None = None
        target_uniques: pd.Index | np.ndarray | None = None
        if share_col and share_col in data.columns:
            target_codes, target_uniques = pd.factorize(
                data[share_col].astype(str), sort=True
            )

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

    def split(self, frame: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
        """Fold 0 as a plain holdout, so a k-fold splitter drops into a holdout API."""
        fold = self.folds(frame)[0]
        return {"train": fold["train"], "valid": fold["valid"]}

    def _indices(self, data: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        from sklearn.model_selection import (
            GroupKFold,
            KFold,
            StratifiedGroupKFold,
            StratifiedKFold,
        )

        stratify = None
        if self.stratify:
            if self.stratify not in data.columns:
                raise SplitError(f"stratify column {self.stratify!r} is absent")
            stratify = data[self.stratify].astype(str).to_numpy()
            if (
                pd.Series(stratify).value_counts().min() < self.n_splits
                and not self.group_col
            ):
                # A class with fewer members than folds cannot be stratified;
                # falling back is better than dropping rows from a fold.
                stratify = None

        groups = None
        if self.group_col:
            if self.group_col not in data.columns:
                raise SplitError(f"group column {self.group_col!r} is absent")
            groups = data[self.group_col].astype(str).to_numpy()

        if groups is not None and stratify is not None:
            splitter = StratifiedGroupKFold(
                n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.seed
            )
            return list(splitter.split(data, stratify, groups))
        if groups is not None:
            splitter = GroupKFold(n_splits=self.n_splits)
            return list(splitter.split(data, groups=groups))
        if stratify is not None:
            splitter = StratifiedKFold(
                n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.seed
            )
            return list(splitter.split(data, stratify))
        splitter = KFold(
            n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.seed
        )
        return list(splitter.split(data))


def fold_frame(
    frame: pd.DataFrame,
    *,
    n_splits: int = 5,
    shuffle: bool = True,
    seed: int = 42,
    stratify: str | None = None,
    group_col: str | None = None,
    key_col: str | None = None,
) -> list[dict[str, pd.DataFrame]]:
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
    frame: pd.DataFrame,
    method: str = "random",
    test_size: float = 0.2,
    valid_size: float = 0.0,
    seed: int = 42,
    stratify: str | None = None,
    group_col: str | None = None,
    time_col: str | None = None,
    key_col: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Split one frame with the named method.

    ``percentage`` is an accepted alias of ``random``: both draw a share of the
    rows, and a study should not have to know which name the library prefers.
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
            time_col, test_size=test_size, valid_size=valid_size, key_col=key_col
        )
    else:
        raise SplitError(
            f"unknown split method {method!r}; expected percentage, random or temporal"
        )
    return splitter.split(frame)


# ---------------------------------------------------------------------------
# config resolution
# ---------------------------------------------------------------------------
def read_source(store: Store | None, source: str | Path) -> pd.DataFrame:
    """Read one dataset ref (``name@v2``) or one CSV/parquet path."""
    from ml_tool import datasets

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
) -> dict[str, pd.DataFrame]:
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
    method = str(spec.get("method", "random")).lower()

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
    )
    return parts


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def describe_splits(parts: Mapping[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """One row per role: size, share, first and last index."""
    from ml_tool.hashing import dataset_digest

    total = sum(len(frame) for frame in parts.values())
    rows: list[dict[str, Any]] = []
    for role, frame in parts.items():
        rows.append(
            {
                "role": role,
                "n_rows": int(len(frame)),
                "share": float(len(frame) / total) if total else 0.0,
                "n_cols": int(frame.shape[1]),
                "digest": dataset_digest(frame) if not frame.empty else "",
            }
        )
    return rows


def write_splits(
    parts: Mapping[str, pd.DataFrame],
    directory: str | Path,
    plan: SplitPlan | None = None,
) -> dict[str, Any]:
    """Write one parquet per role plus ``split.yaml`` into ``directory``."""
    from ml_tool import configs

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    for role, frame in parts.items():
        path = target / f"{role}.parquet"
        frame.to_parquet(path, index=False)
        files.append(path.name)
    summary = describe_splits(parts)
    payload = {
        "plan": plan.to_dict() if plan is not None else {"method": "explicit"},
        "roles": summary,
        "files": files,
    }
    (target / "split.yaml").write_text(configs.dump_yaml(payload), encoding="utf-8")
    return {"directory": str(target), "files": files, "roles": summary}
