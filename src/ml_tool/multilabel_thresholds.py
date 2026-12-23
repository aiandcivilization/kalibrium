"""Multi-label probability calibration, threshold tuning and label hierarchy.

Multi-label classifiers output one independent Bernoulli probability per class,
unlike single-label softmax classifiers. Per-label calibration fits a Platt
logistic curve per column without row-renormalisation (arXiv:2609.26468 Sec. 3),
and per-label F1 thresholding includes optional rare-class shrinkage to reduce
Winner's Curse on small calibration splits (arXiv:1402.1892 Sec. 7).
"""

from __future__ import annotations

import pickle
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from sklearn.linear_model import LogisticRegression

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

_EPS = 1e-6


def _to_binary_matrix(values: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def tune_multilabel_thresholds(
    y_true: ArrayLike,
    proba: ArrayLike,
    *,
    grid: int = 81,
    low: float = 0.05,
    high: float = 0.95,
    min_support: int = 0,
    fallback: float = 0.5,
) -> NDArray[np.float64]:
    """Tune one decision threshold per label to maximise per-label F1.

    Vectorised across the candidate grid. When ``min_support > 0`` and a label's
    positive count ``k`` in the calibration slice satisfies ``0 < k <
    min_support``, the optimum ``t*`` is shrunk linearly toward ``fallback``
    (``w = k / min_support``) to curb Winner's Curse overfitting on rare tails
    (Lipton et al. 2014, arXiv:1402.1892 Sec. 7). Labels with zero positives keep
    ``high``.
    """
    truth = (_to_binary_matrix(y_true, "y_true") > 0.5).astype(int)
    scores = _to_binary_matrix(proba, "proba")
    if truth.shape != scores.shape:
        raise ValueError(
            f"shape mismatch: y_true {truth.shape} vs proba {scores.shape}"
        )
    if grid < 2 or not 0.0 <= low < high <= 1.0:
        raise ValueError(f"invalid grid bounds: grid={grid}, low={low}, high={high}")

    candidates = np.linspace(low, high, int(grid))
    thresholds = np.full(truth.shape[1], float(high), dtype=float)
    for col in range(truth.shape[1]):
        target = truth[:, col]
        support = int(target.sum())
        if support == 0:
            continue
        preds = scores[:, col : col + 1] >= candidates[None, :]
        tp = (preds & (target[:, None] == 1)).sum(axis=0).astype(float)
        fp = (preds & (target[:, None] == 0)).sum(axis=0).astype(float)
        fn = float(support) - tp
        denom = 2.0 * tp + fp + fn
        f1 = np.where(denom > 0.0, 2.0 * tp / np.where(denom > 0.0, denom, 1.0), 0.0)
        best = float(candidates[int(np.argmax(f1))])
        if min_support > 0 and support < min_support:
            weight = support / float(min_support)
            best = weight * best + (1.0 - weight) * float(fallback)
        thresholds[col] = best
    return thresholds


def apply_label_hierarchy(
    proba: ArrayLike,
    label_names: Sequence[str],
    hierarchy: Mapping[str, str],
) -> NDArray[np.float64]:
    """Clamp every child probability below its parent: ``p(child) <= p(parent)``.

    ``hierarchy`` maps ``child label -> parent label``. Unknown labels are
    ignored cleanly so a subset configuration does not fail at inference.
    """
    out = _to_binary_matrix(proba, "proba").copy()
    if not hierarchy:
        return out
    index = {str(name): idx for idx, name in enumerate(label_names)}
    for child, parent in hierarchy.items():
        if child in index and parent in index:
            c_idx, p_idx = index[child], index[parent]
            out[:, c_idx] = np.minimum(out[:, c_idx], out[:, p_idx])
    return out


class MultilabelPlattCalibrator:
    """Independent per-label Platt scaling for multi-label probabilities.

    Fits one binary logistic calibration curve ``sigmoid(a_c * logit(p_c) + b_c)``
    per label on a held-out calibration slice without cross-label softmax
    renormalisation (arXiv:2609.26468 Sec. 3). Serialisable to plain dicts for
    JSON storage alongside tuned thresholds.
    """

    def __init__(self, *, c_reg: float = 1.0) -> None:
        self.c_reg = float(c_reg)
        self.scales_: list[float] = []
        self.biases_: list[float] = []

    def fit(self, proba_cal: ArrayLike, y_cal: ArrayLike) -> MultilabelPlattCalibrator:
        """Fit per-label Platt slopes and intercepts on a calibration slice."""
        proba = _to_binary_matrix(proba_cal, "proba_cal")
        truth = (_to_binary_matrix(y_cal, "y_cal") > 0.5).astype(int)
        if proba.shape != truth.shape:
            raise ValueError(
                f"shape mismatch: proba_cal {proba.shape} vs y_cal {truth.shape}"
            )
        clipped = np.clip(proba, _EPS, 1.0 - _EPS)
        logits = np.log(clipped / (1.0 - clipped))
        scales: list[float] = []
        biases: list[float] = []
        for col in range(proba.shape[1]):
            y_col = truth[:, col]
            if y_col.min() == y_col.max():
                scales.append(1.0)
                biases.append(0.0)
                continue
            lr = LogisticRegression(C=self.c_reg, solver="lbfgs", max_iter=1000)
            lr.fit(logits[:, col : col + 1], y_col)
            scales.append(float(lr.coef_[0, 0]))
            biases.append(float(lr.intercept_[0]))
        self.scales_ = scales
        self.biases_ = biases
        return self

    def transform(self, proba: ArrayLike) -> NDArray[np.float64]:
        """Apply the learned per-label Platt curves to a probability matrix."""
        if not self.scales_:
            raise RuntimeError("MultilabelPlattCalibrator must be fitted first")
        matrix = _to_binary_matrix(proba, "proba")
        if matrix.shape[1] != len(self.scales_):
            raise ValueError(
                f"expected {len(self.scales_)} columns, got {matrix.shape[1]}"
            )
        clipped = np.clip(matrix, _EPS, 1.0 - _EPS)
        logits = np.log(clipped / (1.0 - clipped))
        scales = np.asarray(self.scales_, dtype=float)[None, :]
        biases = np.asarray(self.biases_, dtype=float)[None, :]
        z = np.clip(scales * logits + biases, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> dict[str, Any]:
        """Serialise Platt parameters to a JSON-safe dict."""
        return {
            "method": "multilabel_platt",
            "c_reg": self.c_reg,
            "scales": list(self.scales_),
            "biases": list(self.biases_),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MultilabelPlattCalibrator:
        """Restore a calibrator from a dict written by :meth:`to_dict`."""
        obj = cls(c_reg=float(payload.get("c_reg", 1.0)))
        obj.scales_ = [float(v) for v in payload["scales"]]
        obj.biases_ = [float(v) for v in payload["biases"]]
        return obj


class MultilabelThresholdOptimizer:
    """Scikit-learn style per-label binary threshold optimizer with optional hierarchy."""

    def __init__(
        self,
        *,
        grid: int = 81,
        low: float = 0.05,
        high: float = 0.95,
        min_support: int = 0,
        fallback: float = 0.5,
        hierarchy: Mapping[str, str] | None = None,
    ) -> None:
        self.grid = int(grid)
        self.low = float(low)
        self.high = float(high)
        self.min_support = int(min_support)
        self.fallback = float(fallback)
        self.hierarchy = dict(hierarchy) if hierarchy else {}
        self.classes_: list[str] | None = None
        self.thresholds_: np.ndarray | None = None
        self.fitted_: bool = False

    def fit(
        self,
        proba: ArrayLike,
        y: ArrayLike,
        classes: Sequence[str] | None = None,
    ) -> Self:
        """Tune per-label F1 thresholds on held-out multi-label probabilities."""
        scores = self._apply_hierarchy(_to_binary_matrix(proba, "proba"), classes)
        self.thresholds_ = tune_multilabel_thresholds(
            y,
            scores,
            grid=self.grid,
            low=self.low,
            high=self.high,
            min_support=self.min_support,
            fallback=self.fallback,
        )
        self.classes_ = (
            [str(label) for label in classes]
            if classes is not None
            else [str(i) for i in range(scores.shape[1])]
        )
        self.fitted_ = True
        return self

    def predict_proba(self, proba: ArrayLike) -> NDArray[np.float64]:
        """Return probability matrix after optional parent/child hierarchy clamping."""
        matrix = _to_binary_matrix(proba, "proba")
        return self._apply_hierarchy(matrix, self.classes_)

    def predict(self, proba: ArrayLike) -> NDArray[np.int64]:
        """Return binary multi-hot indicator predictions using fitted thresholds."""
        if not self.fitted_ or self.thresholds_ is None:
            raise RuntimeError("MultilabelThresholdOptimizer must be fitted first")
        scores = self.predict_proba(proba)
        if scores.shape[1] != self.thresholds_.size:
            raise ValueError(
                f"expected {self.thresholds_.size} columns, got {scores.shape[1]}"
            )
        return (scores >= self.thresholds_[None, :]).astype(np.int64)

    def fit_predict(
        self,
        proba: ArrayLike,
        y: ArrayLike,
        classes: Sequence[str] | None = None,
    ) -> NDArray[np.int64]:
        """Tune thresholds and binarise *proba* in one step."""
        return self.fit(proba, y, classes).predict(proba)

    def to_dict(self) -> dict[str, Any]:
        """Serialise tuned thresholds and hierarchy settings to a plain dict."""
        if not self.fitted_ or self.thresholds_ is None:
            raise RuntimeError(
                "MultilabelThresholdOptimizer must be fitted before serialising"
            )
        return {
            "grid": self.grid,
            "low": self.low,
            "high": self.high,
            "min_support": self.min_support,
            "fallback": self.fallback,
            "hierarchy": dict(self.hierarchy),
            "classes": list(self.classes_ or []),
            "thresholds": [float(v) for v in self.thresholds_.tolist()],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MultilabelThresholdOptimizer:
        """Restore an optimizer from :meth:`to_dict`."""
        obj = cls(
            grid=int(payload.get("grid", 81)),
            low=float(payload.get("low", 0.05)),
            high=float(payload.get("high", 0.95)),
            min_support=int(payload.get("min_support", 0)),
            fallback=float(payload.get("fallback", 0.5)),
            hierarchy=payload.get("hierarchy"),
        )
        obj.classes_ = [str(label) for label in payload.get("classes", [])] or None
        obj.thresholds_ = np.asarray(payload["thresholds"], dtype=float)
        obj.fitted_ = True
        return obj

    def save(self, path: str | Path) -> Path:
        """Pickle the optimizer to disk."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(self, handle)
        return target

    @classmethod
    def load(cls, path: str | Path) -> MultilabelThresholdOptimizer:
        """Load a pickled :class:`MultilabelThresholdOptimizer`."""
        source = Path(path).expanduser()
        with source.open("rb") as handle:
            loaded = pickle.load(handle)
        if not isinstance(loaded, cls):
            raise TypeError(f"{source} does not hold a {cls.__name__}")
        return loaded

    def _apply_hierarchy(
        self, matrix: NDArray[np.float64], classes: Sequence[str] | None
    ) -> NDArray[np.float64]:
        if not self.hierarchy or classes is None:
            return matrix
        return apply_label_hierarchy(matrix, classes, self.hierarchy)

    def __repr__(self) -> str:
        state = "fitted" if self.fitted_ else "unfitted"
        return f"MultilabelThresholdOptimizer(min_support={self.min_support}, {state})"
