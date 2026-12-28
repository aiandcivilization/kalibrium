"""Model-aware global importance: grouped block permutation and optional SAGE.

Addresses two classic blind spots of standard permutation importance:
1. Correlated twins dilute each other's importance toward zero when permuted
   individually. Passing ``clusters`` permutes each redundant group together.
2. Row-wise shuffling destroys autocorrelation in time series. Setting
   ``block_size > 1`` permutes contiguous temporal blocks instead.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from kalibrium.feature_selection.schemas import ImportanceRow

LossOrScoreFn = Callable[[np.ndarray, np.ndarray], float]


def _block_permutation_indices(
    n: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a length-``n`` permutation preserving contiguous temporal blocks."""
    if block_size <= 1 or block_size >= n:
        return rng.permutation(n)
    blocks = [np.arange(start, min(start + block_size, n)) for start in range(0, n, block_size)]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])


class GroupedPermutationImportance:
    """Cluster-level, block-aware permutation importance for ANY model & metric.

    Parameters
    ----------
    predict_fn:
        Callable mapping feature matrix ``X`` (``ndarray``) -> predictions.
    scorer:
        Callable ``(y_true, y_pred) -> float``. Can be any loss (e.g. Winkler
        score, pinball loss, MAE) or score (``R^2``).
    greater_is_better:
        If ``False`` (default, loss-oriented), positive ``mean_delta`` means
        permuting the group **worsened** (increased) the loss → important!
    n_repeats:
        Number of independent permutations used to estimate ``mean_delta`` and
        standard error ``se_delta``.
    block_size:
        Temporal block size (``1`` = i.i.d. rows; e.g. ``96`` = 1-day blocks for
        15-min solar data).
    noise_z:
        A group is flagged ``is_signal=True`` iff ``mean_delta > noise_z * se_delta``.
    seed:
        Random seed for reproducibility.
    """

    def __init__(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        scorer: LossOrScoreFn,
        *,
        greater_is_better: bool = False,
        n_repeats: int = 8,
        block_size: int = 1,
        noise_z: float = 1.96,
        seed: int = 42,
    ) -> None:
        if n_repeats < 1:
            raise ValueError(f"n_repeats must be >= 1, got {n_repeats}")
        self.predict_fn = predict_fn
        self.scorer = scorer
        self.greater_is_better = greater_is_better
        self.n_repeats = int(n_repeats)
        self.block_size = int(block_size)
        self.noise_z = float(noise_z)
        self.seed = int(seed)
        self.base_score_: float | None = None
        self.rows_: tuple[ImportanceRow, ...] = ()

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        feature_names: Sequence[str] | None = None,
        groups: Mapping[str, Sequence[str]] | None = None,
    ) -> GroupedPermutationImportance:
        arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        n, d = arr.shape
        names = list(feature_names) if feature_names is not None else [f"f{i}" for i in range(d)]
        if len(names) != d:
            raise ValueError(f"feature_names length ({len(names)}) != X.shape[1] ({d})")
        idx_by_name = {name: i for i, name in enumerate(names)}

        if groups is None:
            resolved_groups: dict[str, tuple[str, ...]] = {name: (name,) for name in names}
        else:
            resolved_groups = {
                gname: tuple(m for m in members if m in idx_by_name)
                for gname, members in groups.items()
            }
            resolved_groups = {k: v for k, v in resolved_groups.items() if v}

        base_pred = self.predict_fn(arr)
        base_score = float(self.scorer(y_arr, base_pred))
        self.base_score_ = base_score

        rng = np.random.default_rng(self.seed)
        rows: list[ImportanceRow] = []
        for gname, members in resolved_groups.items():
            cols = [idx_by_name[m] for m in members]
            deltas = np.empty(self.n_repeats, dtype=np.float64)
            work = arr.copy()
            for r in range(self.n_repeats):
                perm = _block_permutation_indices(n, self.block_size, rng)
                work[:, cols] = arr[perm][:, cols]
                score_perm = float(self.scorer(y_arr, self.predict_fn(work)))
                # Positive delta ALWAYS means "removing this group hurt performance".
                deltas[r] = (
                    base_score - score_perm
                    if self.greater_is_better
                    else score_perm - base_score
                )
                work[:, cols] = arr[:, cols]
            mean_d = float(np.mean(deltas))
            se_d = (
                float(np.std(deltas, ddof=1) / np.sqrt(self.n_repeats))
                if self.n_repeats > 1
                else 0.0
            )
            is_sig = bool(mean_d > self.noise_z * se_d) if se_d > 0 else bool(mean_d > 0.0)
            rows.append(
                ImportanceRow(
                    name=gname,
                    features=members,
                    mean_delta=round(mean_d, 6),
                    se_delta=round(se_d, 6),
                    repeats=self.n_repeats,
                    is_signal=is_sig,
                )
            )
        rows.sort(key=lambda row: row.mean_delta, reverse=True)
        self.rows_ = tuple(rows)
        return self


class SageImportanceAdapter:
    """Lazy pluggable wrapper around ``sage-importance`` (Covert et al., NeurIPS 2020).

    Optional extra: ``uv sync --extra feature-selection``. Fails with an
    explicit install command if ``sage`` is not installed; never crashes
    ``kalibrium.feature_selection`` on import.
    """

    def __init__(
        self,
        model: Any,
        *,
        loss: str = "mse",
        background_size: int = 256,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.loss = loss
        self.background_size = int(background_size)
        self.seed = int(seed)
        self.rows_: tuple[ImportanceRow, ...] = ()

    @staticmethod
    def _import_sage() -> Any:
        try:
            sage = importlib.import_module("sage")
        except ImportError as exc:
            raise ImportError(
                "SageImportanceAdapter requires optional package 'sage-importance'. "
                "Install it with: uv sync --extra feature-selection"
            ) from exc
        return sage

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        feature_names: Sequence[str] | None = None,
        groups: list[list[str]] | None = None,
        thresh: float = 0.025,
    ) -> SageImportanceAdapter:
        sage = self._import_sage()
        arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n, d = arr.shape
        names = list(feature_names) if feature_names is not None else [f"f{i}" for i in range(d)]

        # Evenly spaced background rows preserve coverage on ordered time series.
        bg_n = min(self.background_size, n)
        bg_idx = np.linspace(0, n - 1, bg_n, dtype=int)
        bg = arr[bg_idx]

        group_idx: list[list[int]] | None = None
        group_labels = names
        if groups is not None:
            idx_by_name = {name: i for i, name in enumerate(names)}
            group_idx = [[idx_by_name[m] for m in g if m in idx_by_name] for g in groups]
            group_labels = [g[0] for g in groups if g]

        imputer = sage.MarginalImputer(self.model, bg)
        estimator = sage.PermutationEstimator(
            imputer, loss=self.loss, groups=group_idx, random_state=self.seed
        )
        explanation = estimator(arr, y_arr, thresh=thresh, verbose=False)
        vals = np.asarray(explanation.values, dtype=np.float64)
        stds = np.asarray(explanation.std, dtype=np.float64)
        rows = [
            ImportanceRow(
                name=label,
                features=(tuple(groups[i]) if groups is not None else (label,)),
                mean_delta=round(float(vals[i]), 6),
                se_delta=round(float(stds[i]), 6),
                repeats=1,
                is_signal=bool(vals[i] > 1.96 * stds[i]),
            )
            for i, label in enumerate(group_labels)
        ]
        rows.sort(key=lambda r: r.mean_delta, reverse=True)
        self.rows_ = tuple(rows)
        return self
