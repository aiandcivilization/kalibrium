"""Multi-label probability calibration, threshold tuning and label hierarchy.

Multi-label classifiers output one independent Bernoulli probability per class,
unlike single-label softmax classifiers. Per-label calibration fits a Platt
logistic curve per column without row-renormalisation (arXiv:2609.26468 Sec. 3),
and per-label F1 thresholding includes optional rare-class shrinkage to reduce
Winner's Curse on small calibration splits (arXiv:1402.1892 Sec. 7).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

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
        raise ValueError(f"shape mismatch: y_true {truth.shape} vs proba {scores.shape}")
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
