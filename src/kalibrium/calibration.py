"""Probability calibration: temperature, Platt and isotonic scaling.

Every calibrator shares the same interface::

    calibrator = TemperatureScaler()
    calibrator.fit(proba_cal, y_cal, classes)  # fit on a calibration split
    proba_test = calibrator.transform(proba_test)

and can be persisted with ``save(path)`` / ``load(path)`` (pickle).

The three families are the ones described in section b.6 of the research
report:

* temperature scaling: one scalar ``T`` that divides the log probabilities,
  fitted by minimising the negative log likelihood over ``log T``;
* Platt scaling: one-vs-rest logistic regression on the per-class logit,
  then renormalisation of the rows;
* isotonic calibration: one-vs-rest isotonic regression, then renormalisation;
* beta calibration (Kull et al. 2017): logistic regression on ``ln p`` and
  ``-ln(1-p)``, one-vs-rest then renormalisation;
* Venn-Abers: inductive isotonic bounds, binary or one-vs-rest renormalised.

The metrics cover top-label and classwise ECE, MCE, multiclass Brier, log
loss and Spiegelhalter's binning-free z test.
"""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

_EPS = 1e-12
_MAX_TEMPERATURE_LOG = 3.0
_VALID_KINDS = ("top_label", "classwise")
_VALID_STRATEGIES = ("uniform", "quantile")


# --------------------------------------------------------------------------- #
# input validation
# --------------------------------------------------------------------------- #
def _as_proba(proba: ArrayLike, n_classes: int) -> NDArray[np.float64]:
    """Return a row-normalised ``(n, n_classes)`` probability matrix."""
    array = np.asarray(proba, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"proba must be 2D, got shape {array.shape}")
    if array.shape[1] != n_classes:
        raise ValueError(
            f"proba has {array.shape[1]} columns but {n_classes} classes were given"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("proba contains NaN or infinite values")
    array = np.clip(array, 0.0, None)
    total = array.sum(axis=1)
    empty = total <= 0.0
    if np.any(empty):
        array = array.copy()
        array[empty] = 1.0 / n_classes
        total = array.sum(axis=1)
    return array / total[:, None]


def _encode_labels(y: ArrayLike, classes: ArrayLike) -> NDArray[np.int64]:
    """Map labels to their column position in ``classes``."""
    labels = np.asarray(classes)
    array = np.asarray(y)
    if array.ndim != 1:
        raise ValueError(f"y_true must be 1D, got shape {array.shape}")
    encoded = np.full(array.shape, -1, dtype=np.int64)
    for position, label in enumerate(labels.tolist()):
        encoded[array == label] = position
    if np.any(encoded < 0):
        unknown = np.unique(array[encoded < 0]).tolist()
        raise ValueError(f"y_true holds labels absent from classes: {unknown}")
    return encoded


def _validate_inputs(
    y_true: ArrayLike, proba: ArrayLike, classes: ArrayLike
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[Any]]:
    """Encode ``y_true`` and check that ``proba`` matches ``classes``."""
    labels = np.asarray(classes)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("classes must be a non-empty 1D array")
    proba_array = _as_proba(proba, int(labels.size))
    if proba_array.shape[0] != np.asarray(y_true).size:
        raise ValueError("y_true and proba have different lengths")
    return _encode_labels(y_true, labels), proba_array, labels


def _renormalise(proba: NDArray[np.float64]) -> NDArray[np.float64]:
    """Clip to non-negative values and make every row sum to one."""
    array = np.clip(np.asarray(proba, dtype=float), 0.0, None)
    total = array.sum(axis=1)
    empty = total <= 0.0
    if np.any(empty):
        array = array.copy()
        array[empty] = 1.0 / array.shape[1]
        total = array.sum(axis=1)
    return array / total[:, None]


def _logit(proba: NDArray[np.float64]) -> NDArray[np.float64]:
    """Log-odds of a probability matrix, clipped to avoid infinities."""
    clipped = np.clip(proba, _EPS, 1.0 - _EPS)
    return np.log(clipped) - np.log1p(-clipped)


# --------------------------------------------------------------------------- #
# binning helpers
# --------------------------------------------------------------------------- #
def _bin_edges(
    scores: NDArray[np.float64], n_bins: int, strategy: str
) -> NDArray[np.float64]:
    """Return the bin edges for the uniform or quantile strategy."""
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    if strategy == "uniform":
        return np.linspace(0.0, 1.0, n_bins + 1)
    if strategy != "quantile":
        raise ValueError(f"strategy must be one of {_VALID_STRATEGIES}")
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(np.asarray(scores, dtype=float), quantiles))
    if edges.size < 2:
        return np.array([0.0, 1.0])
    if edges[0] > 0.0:
        edges = np.concatenate(([0.0], edges))
    if edges[-1] < 1.0:
        edges = np.concatenate((edges, [1.0]))
    return edges


def _bin_stats(
    scores: NDArray[np.float64],
    correct: NDArray[np.float64],
    edges: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Per-bin count, accuracy and mean confidence (NaN for empty bins)."""
    from kalibrium._numba_kernels import get_kernels

    kernels = get_kernels()
    if kernels is not None:
        return kernels["bin_stats_nb"](
            np.ascontiguousarray(scores, dtype=np.float64),
            np.ascontiguousarray(correct, dtype=np.float64),
            np.ascontiguousarray(edges, dtype=np.float64),
        )
    n_bins = edges.size - 1
    index = np.searchsorted(edges, scores, side="right") - 1
    index = np.clip(index, 0, n_bins - 1)
    count = np.bincount(index, minlength=n_bins).astype(float)
    hits = np.bincount(index, weights=correct, minlength=n_bins)
    mass = np.bincount(index, weights=scores, minlength=n_bins)
    accuracy = np.full(n_bins, np.nan)
    confidence = np.full(n_bins, np.nan)
    filled = count > 0
    accuracy[filled] = hits[filled] / count[filled]
    confidence[filled] = mass[filled] / count[filled]
    return count, accuracy, confidence


def _binary_curve(
    scores: NDArray[np.float64],
    correct: NDArray[np.float64],
    n_bins: int,
    strategy: str,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Return ``(edges, count, accuracy, confidence)`` for binary outcomes."""
    edges = _bin_edges(scores, n_bins, strategy)
    count, accuracy, confidence = _bin_stats(scores, correct, edges)
    return edges, count, accuracy, confidence


def _weighted_gap(
    count: NDArray[np.float64],
    accuracy: NDArray[np.float64],
    confidence: NDArray[np.float64],
) -> float:
    """Weighted mean |accuracy - confidence| over the non-empty bins."""
    filled = count > 0
    if not np.any(filled):
        return 0.0
    total = float(np.sum(count[filled]))
    if total <= 0.0:
        return 0.0
    gaps = np.abs(accuracy[filled] - confidence[filled])
    return float(np.sum(count[filled] * gaps) / total)


def _max_gap(
    count: NDArray[np.float64],
    accuracy: NDArray[np.float64],
    confidence: NDArray[np.float64],
) -> float:
    """Largest |accuracy - confidence| over the non-empty bins."""
    filled = count > 0
    if not np.any(filled):
        return 0.0
    return float(np.max(np.abs(accuracy[filled] - confidence[filled])))


def _top_label(
    y_idx: NDArray[np.int64], proba: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return top-label confidence and its 0/1 correctness indicator."""
    confidence = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_idx).astype(float)
    return confidence, correct


def _ece_top_label(
    y_idx: NDArray[np.int64],
    proba: NDArray[np.float64],
    n_bins: int,
    strategy: str,
) -> float:
    confidence, correct = _top_label(y_idx, proba)
    _, count, accuracy, conf = _binary_curve(confidence, correct, n_bins, strategy)
    return _weighted_gap(count, accuracy, conf)


def _ece_classwise(
    y_idx: NDArray[np.int64],
    proba: NDArray[np.float64],
    n_bins: int,
    strategy: str,
) -> float:
    total = 0.0
    for position in range(proba.shape[1]):
        correct = (y_idx == position).astype(float)
        _, count, accuracy, conf = _binary_curve(
            proba[:, position], correct, n_bins, strategy
        )
        total += _weighted_gap(count, accuracy, conf)
    return total / proba.shape[1]


# --------------------------------------------------------------------------- #
# calibration metrics
# --------------------------------------------------------------------------- #
def expected_calibration_error(
    y_true: ArrayLike,
    proba: ArrayLike,
    classes: ArrayLike,
    n_bins: int = 15,
    strategy: str = "uniform",
    kind: str = "top_label",
) -> float:
    """Expected calibration error of a multiclass probability matrix.

    ``kind="top_label"`` bins the top-label confidence against the correctness
    of the argmax prediction (the standard confidence ECE). ``kind="classwise"``
    computes the binary ECE of every class column and averages the results.
    ``strategy`` selects uniform or quantile bin edges.
    """
    if kind not in _VALID_KINDS:
        raise ValueError(f"kind must be one of {_VALID_KINDS}")
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(f"strategy must be one of {_VALID_STRATEGIES}")
    y_idx, proba_array, _ = _validate_inputs(y_true, proba, classes)
    if kind == "top_label":
        return _ece_top_label(y_idx, proba_array, n_bins, strategy)
    return _ece_classwise(y_idx, proba_array, n_bins, strategy)


def max_calibration_error(
    y_true: ArrayLike,
    proba: ArrayLike,
    classes: ArrayLike,
    n_bins: int = 15,
    strategy: str = "uniform",
    kind: str = "top_label",
) -> float:
    """Largest calibration gap over the non-empty bins (MCE)."""
    if kind not in _VALID_KINDS:
        raise ValueError(f"kind must be one of {_VALID_KINDS}")
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(f"strategy must be one of {_VALID_STRATEGIES}")
    y_idx, proba_array, _ = _validate_inputs(y_true, proba, classes)
    if kind == "classwise":
        worst = 0.0
        for position in range(proba_array.shape[1]):
            correct = (y_idx == position).astype(float)
            _, count, accuracy, conf = _binary_curve(
                proba_array[:, position], correct, n_bins, strategy
            )
            worst = max(worst, _max_gap(count, accuracy, conf))
        return worst
    confidence, correct = _top_label(y_idx, proba_array)
    _, count, accuracy, conf = _binary_curve(confidence, correct, n_bins, strategy)
    return _max_gap(count, accuracy, conf)


def reliability_curve(
    y_true: ArrayLike,
    proba: ArrayLike,
    classes: ArrayLike,
    n_bins: int = 15,
    strategy: str = "uniform",
) -> pl.DataFrame:
    """Top-label reliability curve.

    Columns: ``bin_lo, bin_hi, confidence, accuracy, count``. Empty bins are
    kept with ``count == 0`` and ``NaN`` confidence / accuracy so a plot can
    show the sparse confidence region. Duplicate quantile edges are merged,
    so the frame can hold fewer than ``n_bins`` rows.
    """
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(f"strategy must be one of {_VALID_STRATEGIES}")
    y_idx, proba_array, _ = _validate_inputs(y_true, proba, classes)
    confidence, correct = _top_label(y_idx, proba_array)
    edges, count, accuracy, conf = _binary_curve(confidence, correct, n_bins, strategy)
    return pl.DataFrame(
        {
            "bin_lo": edges[:-1],
            "bin_hi": edges[1:],
            "confidence": conf,
            "accuracy": accuracy,
            "count": count.astype(int),
        }
    )


def brier_score(y_true: ArrayLike, proba: ArrayLike, classes: ArrayLike) -> float:
    """Multiclass Brier score: mean squared error against the one-hot target."""
    y_idx, proba_array, _ = _validate_inputs(y_true, proba, classes)
    one_hot = np.zeros_like(proba_array)
    one_hot[np.arange(y_idx.size), y_idx] = 1.0
    return float(np.mean(np.sum((proba_array - one_hot) ** 2, axis=1)))


def spiegelhalter_test(y_true_binary: ArrayLike, p: ArrayLike) -> tuple[float, float]:
    """Spiegelhalter's z statistic and its two-sided p-value.

    Binning free: a perfectly calibrated binary forecaster gives ``z == 0``.
    ``y_true_binary`` holds 0/1 outcomes, ``p`` the predicted probability of 1.
    """
    y = np.asarray(y_true_binary, dtype=float).ravel()
    scores = np.asarray(p, dtype=float).ravel()
    if y.size != scores.size:
        raise ValueError("y_true_binary and p have different lengths")
    if y.size == 0:
        raise ValueError("empty input")
    numerator = float(np.sum((y - scores) * (1.0 - 2.0 * scores)))
    squared = (1.0 - 2.0 * scores) ** 2 * scores * (1.0 - scores)
    denominator = float(np.sqrt(np.sum(squared)))
    if not np.isfinite(denominator) or denominator <= 0.0:
        return 0.0, 1.0
    z_value = numerator / denominator
    p_value = float(2.0 * norm.sf(abs(z_value)))
    return float(z_value), p_value


def calibration_report(
    y_true: ArrayLike,
    proba: ArrayLike,
    classes: ArrayLike,
    n_bins: int = 15,
    strategy: str = "uniform",
) -> dict[str, float]:
    """One-dict calibration summary used by the CLI and the store."""
    y_idx, proba_array, labels = _validate_inputs(y_true, proba, classes)
    return {
        "ece_top": _ece_top_label(y_idx, proba_array, n_bins, strategy),
        "ece_classwise": _ece_classwise(y_idx, proba_array, n_bins, strategy),
        "mce": max_calibration_error(
            y_true, proba, classes, n_bins=n_bins, strategy=strategy
        ),
        "brier": brier_score(y_true, proba, classes),
        "log_loss": float(
            log_loss(y_idx, proba_array, labels=list(range(int(labels.size))))
        ),
    }


# --------------------------------------------------------------------------- #
# calibrators
# --------------------------------------------------------------------------- #
class BaseCalibrator(ABC):
    """Common ``fit`` / ``transform`` / ``save`` / ``load`` interface."""

    def __init__(self) -> None:
        self.classes_: NDArray[Any] | None = None
        self.n_classes_: int = 0
        self.fitted_: bool = False

    def fit(self, proba: ArrayLike, y: ArrayLike, classes: ArrayLike) -> Self:
        """Fit on a calibration split (never on the training split)."""
        y_idx, proba_array, labels = _validate_inputs(y, proba, classes)
        self.classes_ = labels
        self.n_classes_ = int(labels.size)
        self._fit(proba_array, y_idx)
        self.fitted_ = True
        return self

    @abstractmethod
    def _fit(self, proba: NDArray[np.float64], y_idx: NDArray[np.int64]) -> None:
        """Subclass hook: fit on validated probabilities and label indices."""

    @abstractmethod
    def _transform(self, proba: NDArray[np.float64]) -> NDArray[np.float64]:
        """Subclass hook: map validated probabilities to raw scores."""

    def transform(self, proba: ArrayLike) -> NDArray[np.float64]:
        """Return calibrated, row-normalised probabilities."""
        if not self.fitted_ or self.classes_ is None:
            raise RuntimeError(f"{type(self).__name__} must be fitted first")
        array = _as_proba(proba, self.n_classes_)
        return _renormalise(self._transform(array))

    def fit_transform(
        self, proba: ArrayLike, y: ArrayLike, classes: ArrayLike
    ) -> NDArray[np.float64]:
        """Fit then transform the same matrix (mostly for reports)."""
        return self.fit(proba, y, classes).transform(proba)

    def save(self, path: str | Path) -> Path:
        """Pickle the fitted calibrator and return the written path."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(self, handle)
        return target

    @classmethod
    def load(cls, path: str | Path) -> BaseCalibrator:
        """Read back a calibrator written by :meth:`save`."""
        source = Path(path).expanduser()
        with source.open("rb") as handle:
            loaded = pickle.load(handle)
        if not isinstance(loaded, cls):
            raise TypeError(f"{source} does not hold a {cls.__name__}")
        return loaded

    def __repr__(self) -> str:
        state = "fitted" if self.fitted_ else "unfitted"
        return f"{type(self).__name__}({state}, classes={self.n_classes_})"


class TemperatureScaler(BaseCalibrator):
    """Single temperature fitted by minimising the NLL over ``log T``.

    Works on ``log(proba)`` because trained models rarely expose their logits.
    """

    def __init__(self) -> None:
        super().__init__()
        self.temperature_: float = 1.0

    def _fit(self, proba: NDArray[np.float64], y_idx: NDArray[np.int64]) -> None:
        logits = np.log(np.clip(proba, _EPS, None))
        rows = np.arange(y_idx.size)

        def negative_log_likelihood(log_temperature: float) -> float:
            scaled = logits / np.exp(log_temperature)
            scaled = scaled - scaled.max(axis=1, keepdims=True)
            log_norm = logsumexp(scaled, axis=1)
            return float(-np.mean(scaled[rows, y_idx] - log_norm))

        result = minimize_scalar(
            negative_log_likelihood,
            bounds=(-_MAX_TEMPERATURE_LOG, _MAX_TEMPERATURE_LOG),
            method="bounded",
            options={"xatol": 1e-6},
        )
        if not result.success or not np.isfinite(result.x):
            self.temperature_ = 1.0
            return
        self.temperature_ = float(np.exp(result.x))

    def _transform(self, proba: NDArray[np.float64]) -> NDArray[np.float64]:
        logits = np.log(np.clip(proba, _EPS, None)) / self.temperature_
        logits = logits - logits.max(axis=1, keepdims=True)
        return np.exp(logits)


class OrdinalTemperatureScaler(BaseCalibrator):
    """Temperature scaling minimising Ranked Probability Score for ordered classes."""

    def __init__(self, nll_reg: float = 1e-3) -> None:
        super().__init__()
        self.nll_reg = float(nll_reg)
        self.temperature_: float = 1.0

    def _fit(self, proba: NDArray[np.float64], y_idx: NDArray[np.int64]) -> None:
        logits = np.log(np.clip(proba, _EPS, None))
        k_classes = proba.shape[1]
        rows = np.arange(y_idx.size)
        ranks = np.arange(k_classes - 1)[None, :]
        target_cdf = (y_idx[:, None] <= ranks).astype(np.float64)

        def objective(log_temperature: float) -> float:
            scaled = logits / np.exp(log_temperature)
            scaled = scaled - scaled.max(axis=1, keepdims=True)
            log_norm = logsumexp(scaled, axis=1)
            probs = np.exp(scaled - log_norm[:, None])
            pred_cdf = np.cumsum(probs, axis=1)[:, :-1]
            rps = float(np.mean((pred_cdf - target_cdf) ** 2))
            if self.nll_reg <= 0.0:
                return rps
            nll = float(-np.mean(scaled[rows, y_idx] - log_norm))
            return rps + self.nll_reg * nll

        result = minimize_scalar(
            objective,
            bounds=(-_MAX_TEMPERATURE_LOG, _MAX_TEMPERATURE_LOG),
            method="bounded",
            options={"xatol": 1e-6},
        )
        if not result.success or not np.isfinite(result.x):
            self.temperature_ = 1.0
            return
        self.temperature_ = float(np.exp(result.x))

    def _transform(self, proba: NDArray[np.float64]) -> NDArray[np.float64]:
        logits = np.log(np.clip(proba, _EPS, None)) / self.temperature_
        logits = logits - logits.max(axis=1, keepdims=True)
        return np.exp(logits)


class IsotonicRegressionCalibrator:
    """Monotonic post-hoc calibrator for continuous scalar regression (arXiv:1807.00263)."""

    def __init__(
        self,
        *,
        y_min: float | None = None,
        y_max: float | None = None,
    ) -> None:
        self.y_min = y_min
        self.y_max = y_max
        self._iso: IsotonicRegression | None = None
        self.fitted_: bool = False

    def fit(self, y_pred: ArrayLike, y_true: ArrayLike) -> Self:
        """Fit a non-decreasing calibration curve on a held-out calibration split."""
        preds = np.asarray(y_pred, dtype=float).ravel()
        truth = np.asarray(y_true, dtype=float).ravel()
        if preds.size != truth.size or preds.size == 0:
            raise ValueError(
                "y_pred and y_true must be non-empty 1D arrays of equal length"
            )
        iso = IsotonicRegression(
            y_min=self.y_min, y_max=self.y_max, out_of_bounds="clip"
        )
        iso.fit(preds, truth)
        self._iso = iso
        self.fitted_ = True
        return self

    def transform(self, y_pred: ArrayLike) -> NDArray[np.float64]:
        """Map raw scalar predictions to calibrated values."""
        if not self.fitted_ or self._iso is None:
            raise RuntimeError("IsotonicRegressionCalibrator must be fitted first")
        preds = np.asarray(y_pred, dtype=float).ravel()
        return np.asarray(self._iso.predict(preds), dtype=np.float64)

    def fit_transform(
        self, y_pred: ArrayLike, y_true: ArrayLike
    ) -> NDArray[np.float64]:
        """Fit on calibration predictions and return calibrated values."""
        return self.fit(y_pred, y_true).transform(y_pred)

    def save(self, path: str | Path) -> Path:
        """Persist this calibrator via pickle."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(self, handle)
        return target

    @classmethod
    def load(cls, path: str | Path) -> IsotonicRegressionCalibrator:
        """Reload a pickled :class:`IsotonicRegressionCalibrator`."""
        source = Path(path).expanduser()
        with source.open("rb") as handle:
            loaded = pickle.load(handle)
        if not isinstance(loaded, cls):
            raise TypeError(f"{source} does not hold a {cls.__name__}")
        return loaded


class PlattScaler(BaseCalibrator):
    """One-vs-rest logistic regression on the per-class logit."""

    def __init__(self, max_iter: int = 1000, regularization: float = 1.0) -> None:
        super().__init__()
        self.max_iter = max_iter
        self.regularization = regularization
        self._models: list[LogisticRegression | None] = []
        self._constants: list[float] = []

    def _fit(self, proba: NDArray[np.float64], y_idx: NDArray[np.int64]) -> None:
        logits = _logit(proba)
        self._models = []
        self._constants = []
        for position in range(self.n_classes_):
            target = (y_idx == position).astype(np.int64)
            if np.unique(target).size < 2:
                self._models.append(None)
                self._constants.append(float(target[0]))
                continue
            model = LogisticRegression(C=self.regularization, max_iter=self.max_iter)
            model.fit(logits[:, [position]], target)
            self._models.append(model)
            self._constants.append(0.0)

    def _transform(self, proba: NDArray[np.float64]) -> NDArray[np.float64]:
        logits = _logit(proba)
        columns: list[NDArray[np.float64]] = []
        for position, model in enumerate(self._models):
            if model is None:
                columns.append(np.full(logits.shape[0], self._constants[position]))
            else:
                positive = model.predict_proba(logits[:, [position]])[:, 1]
                columns.append(np.asarray(positive, dtype=float))
        return np.column_stack(columns)


class IsotonicCalibrator(BaseCalibrator):
    """One-vs-rest isotonic regression on the per-class probability."""

    def __init__(self) -> None:
        super().__init__()
        self._models: list[IsotonicRegression | None] = []
        self._constants: list[float] = []

    def _fit(self, proba: NDArray[np.float64], y_idx: NDArray[np.int64]) -> None:
        self._models = []
        self._constants = []
        for position in range(self.n_classes_):
            target = (y_idx == position).astype(float)
            if np.unique(target).size < 2:
                self._models.append(None)
                self._constants.append(float(target[0]))
                continue
            model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            model.fit(proba[:, position], target)
            self._models.append(model)
            self._constants.append(0.0)

    def _transform(self, proba: NDArray[np.float64]) -> NDArray[np.float64]:
        columns: list[NDArray[np.float64]] = []
        for position, model in enumerate(self._models):
            if model is None:
                columns.append(np.full(proba.shape[0], self._constants[position]))
            else:
                fitted = model.predict(proba[:, position])
                columns.append(np.asarray(fitted, dtype=float))
        return np.column_stack(columns)


class BetaCalibrator(BaseCalibrator):
    """Beta calibration (Kull et al. 2017), one-vs-rest then renormalise.

    The log-odds of each class are modelled as ``a*ln(p) - b*ln(1-p) + c``.
    sklearn's :class:`LogisticRegression` fits the two features
    ``[ln p, -ln(1-p)]`` with an intercept, so the binomial family of the
    paper is recovered without a constrained solver. One-vs-rest outputs are
    renormalised per row, exactly like :class:`PlattScaler`.
    """

    def __init__(self, max_iter: int = 1000, regularization: float = 1.0) -> None:
        super().__init__()
        self.max_iter = max_iter
        self.regularization = regularization
        self._models: list[LogisticRegression | None] = []
        self._constants: list[float] = []

    def _fit(self, proba: NDArray[np.float64], y_idx: NDArray[np.int64]) -> None:
        features = beta_features(proba)
        self._models = []
        self._constants = []
        for position in range(self.n_classes_):
            target = (y_idx == position).astype(np.int64)
            if np.unique(target).size < 2:
                self._models.append(None)
                self._constants.append(float(target[0]))
                continue
            model = LogisticRegression(C=self.regularization, max_iter=self.max_iter)
            model.fit(features[:, position, :], target)
            self._models.append(model)
            self._constants.append(0.0)

    def _transform(self, proba: NDArray[np.float64]) -> NDArray[np.float64]:
        features = beta_features(proba)
        columns: list[NDArray[np.float64]] = []
        for position, model in enumerate(self._models):
            if model is None:
                columns.append(np.full(features.shape[0], self._constants[position]))
            else:
                positive = model.predict_proba(features[:, position, :])[:, 1]
                columns.append(np.asarray(positive, dtype=float))
        return np.column_stack(columns)


def beta_features(proba: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the ``[ln p, -ln(1-p)]`` design matrix per class, shape ``(n, k, 2)``."""
    clipped = np.clip(np.asarray(proba, dtype=float), _EPS, 1.0 - _EPS)
    return np.stack([np.log(clipped), -np.log1p(-clipped)], axis=-1)


def _venn_abers_binary(
    p_cal: NDArray[np.float64],
    y_cal: NDArray[np.int64],
    p_test: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Inductive Venn-Abers probability for the positive class.

    Each test point is appended once as a positive and once as a negative
    calibration example; the two isotonic fits give the lower and upper
    probability bounds ``p0`` and ``p1``, and the calibrated value is
    ``p1 / (1 - p0 + p1)``.
    """
    base = np.asarray(p_cal, dtype=float).ravel()
    labels = np.asarray(y_cal, dtype=float).ravel()
    test = np.asarray(p_test, dtype=float).ravel()
    calibrated = np.empty(test.size, dtype=float)
    for index, value in enumerate(test):
        scores = np.append(base, value)
        negative = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        positive = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        p0 = float(negative.fit(scores, np.append(labels, 0.0)).predict([value])[0])
        p1 = float(positive.fit(scores, np.append(labels, 1.0)).predict([value])[0])
        denominator = 1.0 - p0 + p1
        calibrated[index] = p1 / denominator if denominator > 0.0 else value
    return np.clip(calibrated, 0.0, 1.0)


class VennAbersCalibrator(BaseCalibrator):
    """Inductive Venn-Abers calibration, binary or one-vs-rest multiclass.

    Binary problems return ``[1 - p, p]`` from a single Venn-Abers predictor,
    which is the canonical construction. Multiclass problems fit one
    one-vs-rest predictor per class and renormalise the row. The method is
    distribution-free and needs the calibration split only.
    """

    def __init__(self) -> None:
        super().__init__()
        self._p_cal: NDArray[np.float64] | None = None
        self._y_idx: NDArray[np.int64] | None = None

    def _fit(self, proba: NDArray[np.float64], y_idx: NDArray[np.int64]) -> None:
        self._p_cal = np.asarray(proba, dtype=float).copy()
        self._y_idx = np.asarray(y_idx, dtype=np.int64).copy()

    def _transform(self, proba: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._p_cal is None or self._y_idx is None:
            raise RuntimeError("VennAbersCalibrator must be fitted first")
        if self.n_classes_ == 2:
            positive = _venn_abers_binary(
                self._p_cal[:, 1], (self._y_idx == 1).astype(np.int64), proba[:, 1]
            )
            return np.column_stack([1.0 - positive, positive])
        columns = [
            _venn_abers_binary(
                self._p_cal[:, position],
                (self._y_idx == position).astype(np.int64),
                proba[:, position],
            )
            for position in range(self.n_classes_)
        ]
        return np.column_stack(columns)


class QuantileIsotonicCalibrator:
    """Monotone quantile recalibration fitted with binned pinball-loss PAVA.

    Purpose: correct systematic quantile bias/over-width on a held-out
    calibration split while keeping the mapping monotone in the input quantile.
    Logic: sort calibration predictions, aggregate them into equal-count bins,
    compute the empirical target-level quantile per bin, merge adjacent
    violating blocks with pool-adjacent-violators, then interpolate linearly
    between block centres. This is a Level-1 recalibrator (like isotonic
    probability calibration); it does not replace split-conformal finite-sample
    coverage guarantees, which live in :mod:`kalibrium.conformal`.

    Args:
        level: Target quantile in (0, 1).
        n_bins: Maximum number of equal-count calibration bins (>= 2).
        clip_bounds: Optional ``(lower, upper)`` physical output bounds.
    """

    def __init__(
        self,
        level: float = 0.5,
        *,
        n_bins: int = 20,
        clip_bounds: tuple[float | None, float | None] | None = None,
    ) -> None:
        if not 0.0 < float(level) < 1.0:
            raise ValueError("level must be in (0, 1)")
        if int(n_bins) != n_bins or n_bins < 2:
            raise ValueError("n_bins must be an integer >= 2")
        self.level = float(level)
        self.n_bins = int(n_bins)
        self.clip_bounds = clip_bounds
        self.q_knots_: NDArray[np.float64] | None = None
        self.y_knots_: NDArray[np.float64] | None = None
        self.n_cal_: int = 0
        self.fitted_: bool = False

    def _fit_blocks(
        self, q_pred: NDArray[np.float64], y_true: NDArray[np.float64]
    ) -> tuple[list[float], list[NDArray[np.float64]]]:
        """Create equal-count bins and merge non-monotone blocks via PAVA."""
        order = np.argsort(q_pred, kind="stable")
        q_sorted = q_pred[order]
        y_sorted = y_true[order]
        if q_sorted.size == 1 or float(q_sorted[0]) == float(q_sorted[-1]):
            return [float(np.mean(q_sorted))], [y_sorted]
        edges = np.quantile(q_sorted, np.linspace(0.0, 1.0, self.n_bins + 1))
        edges = np.unique(edges)
        block_q: list[float] = []
        block_y: list[NDArray[np.float64]] = []
        if edges.size <= 2:
            starts = [0, q_sorted.size]
        else:
            cuts = np.searchsorted(q_sorted, edges[1:-1], side="right")
            starts = [
                0,
                *[int(cut) for cut in cuts if 0 < cut < q_sorted.size],
                q_sorted.size,
            ]
        for left, right in zip(starts, starts[1:], strict=False):
            if right <= left:
                continue
            values = y_sorted[left:right]
            block_q.append(float(np.mean(q_sorted[left:right])))
            block_y.append(values)
        if not block_y:
            return [float(np.mean(q_sorted))], [y_sorted]
        index = 0
        while index < len(block_y) - 1:
            left_value = float(np.quantile(block_y[index], self.level))
            right_value = float(np.quantile(block_y[index + 1], self.level))
            if left_value <= right_value:
                index += 1
                continue
            weight_left = block_y[index].size
            weight_right = block_y[index + 1].size
            merged_q = (
                block_q[index] * weight_left + block_q[index + 1] * weight_right
            ) / (weight_left + weight_right)
            block_q[index] = merged_q
            block_y[index] = np.concatenate([block_y[index], block_y[index + 1]])
            del block_q[index + 1]
            del block_y[index + 1]
            if index > 0:
                index -= 1
        return block_q, block_y

    def fit(self, q_pred: ArrayLike, y_true: ArrayLike) -> Self:
        """Fit the monotone quantile map on a held-out calibration split.

        Args:
            q_pred: Predicted quantile values at ``level``.
            y_true: Observed targets aligned with ``q_pred``.

        Returns:
            ``self``.
        """
        predictions = np.asarray(q_pred, dtype=float).ravel()
        observed = np.asarray(y_true, dtype=float).ravel()
        if predictions.size != observed.size:
            raise ValueError("q_pred and y_true must have the same length")
        if predictions.size == 0:
            raise ValueError("calibration split is empty")
        if not (np.all(np.isfinite(predictions)) and np.all(np.isfinite(observed))):
            raise ValueError("q_pred and y_true must be finite")
        block_q, block_y = self._fit_blocks(predictions, observed)
        self.q_knots_ = np.asarray(block_q, dtype=float)
        self.y_knots_ = np.asarray(
            [float(np.quantile(values, self.level)) for values in block_y],
            dtype=float,
        )
        self.n_cal_ = int(observed.size)
        self.fitted_ = True
        return self

    def predict(self, q_pred: ArrayLike) -> NDArray[np.float64]:
        """Map new predicted quantiles to recalibrated quantiles."""
        if not self.fitted_ or self.q_knots_ is None or self.y_knots_ is None:
            raise RuntimeError("QuantileIsotonicCalibrator must be fitted first")
        predictions = np.asarray(q_pred, dtype=float).ravel()
        if predictions.size == 0:
            return np.empty(0, dtype=float)
        if not np.all(np.isfinite(predictions)):
            raise ValueError("q_pred must be finite")
        if self.q_knots_.size == 1:
            calibrated = np.full(predictions.shape, float(self.y_knots_[0]))
        else:
            calibrated = np.interp(predictions, self.q_knots_, self.y_knots_)
        if self.clip_bounds is not None:
            lo, hi = self.clip_bounds
            if lo is not None:
                calibrated = np.maximum(calibrated, float(lo))
            if hi is not None:
                calibrated = np.minimum(calibrated, float(hi))
        return np.asarray(calibrated, dtype=float)

    def fit_predict(self, q_pred: ArrayLike, y_true: ArrayLike) -> NDArray[np.float64]:
        """Fit then predict on the same calibration predictions."""
        return self.fit(q_pred, y_true).predict(q_pred)

    def __repr__(self) -> str:
        state = "fitted" if self.fitted_ else "unfitted"
        return (
            f"{type(self).__name__}({state}, level={self.level}, n_cal={self.n_cal_})"
        )


CALIBRATORS: dict[str, type[BaseCalibrator]] = {
    "temperature": TemperatureScaler,
    "ordinal_temperature": OrdinalTemperatureScaler,
    "platt": PlattScaler,
    "isotonic": IsotonicCalibrator,
    "beta": BetaCalibrator,
    "venn_abers": VennAbersCalibrator,
}
"""Name -> class registry used by the CLI and by config-driven training."""

REGRESSION_CALIBRATORS: dict[str, type[QuantileIsotonicCalibrator]] = {
    "isotonic_quantile": QuantileIsotonicCalibrator,
}
"""Name -> class registry for regression/quantile calibrators."""
