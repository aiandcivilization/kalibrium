"""Minimum Redundancy Maximum Relevance (mRMR) selector using scikit-learn MI.

GPL-free implementation of Peng et al. (2005) ``MID`` (difference) and ``MIQ``
(quotient) criteria over ``sklearn.feature_selection.mutual_info_*``.
Preserves chronological subsampling order for time-series data and supports
protected features so domain-critical columns are never pruned.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from kalibrium.feature_selection.redundancy import _prepare_matrix, redundancy_matrix
from kalibrium.feature_selection.schemas import SelectionResult

MRMRMethod = Literal["mid", "miq"]
TaskKind = Literal["regression", "classification"]


class MRMRSelector:
    """Greedy mRMR feature selector with non-monotonic redundancy support.

    Blind-spot guard: mRMR is marginal/greedy, so pure synergistic interactions
    (e.g. XOR) can rank low. Pair it with :class:`GroupedPermutationImportance`
    on the downstream model before permanently discarding borderline features.
    """

    def __init__(
        self,
        *,
        k: int | None = None,
        method: MRMRMethod = "mid",
        task: TaskKind = "regression",
        redundancy_method: Literal["spearman", "chatterjee", "hybrid"] = "spearman",
        max_samples: int = 5000,
        n_neighbors: int = 5,
        seed: int = 42,
        protected: Sequence[str] = (),
    ) -> None:
        if method not in ("mid", "miq"):
            raise ValueError(f"Unknown mRMR method: {method!r}; expected 'mid' or 'miq'")
        if task not in ("regression", "classification"):
            raise ValueError(f"Unknown task: {task!r}")
        self.k = k
        self.method: MRMRMethod = method
        self.task: TaskKind = task
        self.redundancy_method = redundancy_method
        self.max_samples = int(max_samples)
        self.n_neighbors = int(n_neighbors)
        self.seed = int(seed)
        self.protected = tuple(protected)
        self.result_: SelectionResult | None = None

    def _clean_for_mi(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        valid_y = np.isfinite(y_arr)
        X_clean = np.asarray(X[valid_y], dtype=np.float64).copy()
        y_clean = y_arr[valid_y]
        for j in range(X_clean.shape[1]):
            col = X_clean[:, j]
            finite = np.isfinite(col)
            fill = float(np.median(col[finite])) if finite.any() else 0.0
            X_clean[~finite, j] = fill
        n = X_clean.shape[0]
        if n > self.max_samples and self.max_samples >= 20:
            # Evenly spaced indices preserve temporal coverage without shuffling.
            idx = np.linspace(0, n - 1, self.max_samples, dtype=int)
            X_clean = X_clean[idx]
            y_clean = y_clean[idx]
        return X_clean, y_clean

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        feature_names: Sequence[str] | None = None,
    ) -> MRMRSelector:
        arr, names = _prepare_matrix(X, feature_names)
        d = len(names)
        if d == 0:
            self.result_ = SelectionResult(
                method=self.method,
                task=self.task,
                selected=(),
                dropped=(),
                relevance={},
                scores={},
            )
            return self

        k_target = d if self.k is None else max(1, min(int(self.k), d))
        X_sub, y_sub = self._clean_for_mi(arr, y)
        if X_sub.shape[0] < self.n_neighbors + 2:
            raise ValueError(
                f"Need at least {self.n_neighbors + 2} finite rows for MI, got {X_sub.shape[0]}"
            )

        if self.task == "regression":
            rel_raw = mutual_info_regression(
                X_sub, y_sub, n_neighbors=self.n_neighbors, random_state=self.seed
            )
        else:
            rel_raw = mutual_info_classif(
                X_sub, y_sub.astype(int), n_neighbors=self.n_neighbors, random_state=self.seed
            )
        relevance = np.maximum(np.asarray(rel_raw, dtype=np.float64), 0.0)
        sim = redundancy_matrix(
            X_sub,
            method=self.redundancy_method,
            max_samples=self.max_samples,
            seed=self.seed,
        )

        idx_by_name = {name: i for i, name in enumerate(names)}
        selected_idx: list[int] = []
        scores_by_name: dict[str, float] = {}
        for p in self.protected:
            if p in idx_by_name and idx_by_name[p] not in selected_idx:
                i = idx_by_name[p]
                selected_idx.append(i)
                scores_by_name[p] = float(relevance[i])

        remaining = [i for i in range(d) if i not in selected_idx]
        eps = 1e-6
        while remaining and len(selected_idx) < k_target:
            if not selected_idx:
                best = max(remaining, key=lambda i: (relevance[i], -i))
                best_score = float(relevance[best])
            else:
                def _score(cand: int) -> float:
                    red = float(np.mean([sim[cand, s] for s in selected_idx]))
                    if self.method == "mid":
                        return float(relevance[cand] - red)
                    return float(relevance[cand] / (red + eps))

                best = max(remaining, key=lambda i: (_score(i), relevance[i], -i))
                best_score = _score(best)

            selected_idx.append(best)
            scores_by_name[names[best]] = round(best_score, 6)
            remaining.remove(best)

        selected_names = tuple(names[i] for i in selected_idx)
        dropped_names = tuple(names[i] for i in remaining)
        self.result_ = SelectionResult(
            method=self.method,
            task=self.task,
            selected=selected_names,
            dropped=dropped_names,
            relevance={names[i]: round(float(relevance[i]), 6) for i in range(d)},
            scores=scores_by_name,
        )
        return self

    def transform(
        self,
        X: np.ndarray,
        *,
        feature_names: Sequence[str] | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        if self.result_ is None:
            raise RuntimeError("MRMRSelector must be fitted before transform().")
        arr, names = _prepare_matrix(X, feature_names)
        idx_by_name = {name: i for i, name in enumerate(names)}
        keep_idx = [idx_by_name[name] for name in self.result_.selected]
        return arr[:, keep_idx], list(self.result_.selected)
