"""Conformal prediction: split classification and split / CQR regression.

Classification scores
---------------------
* ``lac``  (least ambiguous set-valued classifier): ``1 - p_c`` for every
  candidate label ``c``; the prediction set keeps labels with a small score.
* ``aps``  (adaptive prediction sets): cumulative probability mass of the
  labels sorted from the most to the least likely, evaluated at the rank of
  the candidate label. The default is the randomised form (a uniform draw
  subtracts a fraction of the candidate mass, MAPIE's
  ``include_last_label="randomized"``); the deterministic form is available
  with ``randomized=False`` and over-covers, which is why it is not the
  default.
* ``raps`` regularised APS: APS plus ``lambda * max(0, rank - k_reg)``.

A model with a single global ``qhat`` is *marginal*; ``mondrian=True`` fits one
``qhat`` per class so coverage also holds class by class. ``ordinal_contiguous``
turns a set into the smallest label interval that contains both the argmax and
every label that passed the threshold, so an ordinal target never yields a
hole such as ``{1, 4}`` without ``2`` and ``3``.

Prediction sets are never forced to contain the argmax: a set below the
threshold is empty, which is the statistically correct answer and is reported
by ``coverage_metrics`` as ``empty_rate``. Adding the argmax back would make
the empirical coverage follow model accuracy instead of the requested level.

Quantile
--------
The finite-sample corrected level ``ceil((n + 1) * (1 - alpha)) / n`` is used
with ``method="higher"`` so the split-conformal guarantee holds for finite
samples.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import pandas as pd

from .calibration import _as_proba, _encode_labels

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

_SCORES = ("lac", "aps", "raps")
_TOL = 1e-12


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def conformal_quantile(scores: ArrayLike, alpha: float) -> float:
    """Finite-sample corrected quantile of the calibration scores.

    ``alpha`` is the miscoverage level: ``confidence_level = 1 - alpha``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    values = np.sort(np.asarray(scores, dtype=float).ravel())
    n_scores = values.size
    if n_scores == 0:
        raise ValueError("cannot compute a conformal quantile without scores")
    level = math.ceil((n_scores + 1) * (1.0 - alpha)) / n_scores
    return float(np.quantile(values, min(level, 1.0), method="higher"))


def _check_level(confidence_level: float) -> float:
    level = float(confidence_level)
    if not 0.0 < level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")
    return level


def _as_boolean_sets(sets: ArrayLike, n_classes: int) -> NDArray[np.bool_]:
    """Validate a ``(n, n_classes)`` boolean membership matrix."""
    matrix = np.asarray(sets)
    if matrix.ndim != 2 or matrix.shape[1] != n_classes:
        raise ValueError(f"sets must be a (n, {n_classes}) matrix, got {matrix.shape}")
    return matrix.astype(bool)


def _make_contiguous(
    members: NDArray[np.bool_], argmax: NDArray[np.int64]
) -> NDArray[np.bool_]:
    """Fill each set to the smallest interval around its argmax."""
    contiguous = np.zeros_like(members)
    for row in range(members.shape[0]):
        included = np.flatnonzero(members[row])
        centre = int(argmax[row])
        if included.size == 0:
            contiguous[row, centre] = True
            continue
        low = min(int(included.min()), centre)
        high = max(int(included.max()), centre)
        contiguous[row, low : high + 1] = True
    return contiguous


# --------------------------------------------------------------------------- #
# classification
# --------------------------------------------------------------------------- #
class SplitConformalClassifier:
    """Split-conformal prediction sets for a pre-fitted multiclass model.

    Parameters
    ----------
    score:
        ``"lac"``, ``"aps"`` or ``"raps"``.
    confidence_level:
        Target marginal (or class-conditional) coverage, in ``(0, 1)``.
    mondrian:
        Fit one ``qhat`` per class instead of one global threshold. A class
        absent from the calibration split falls back to the global threshold.
    ordinal_contiguous:
        Return contiguous label intervals around the argmax.
    raps_lambda, raps_k_reg:
        RAPS regularisation strength and free-rank count.
    randomized:
        Use the randomised APS score (reduces set-size over-coverage).
        ``None`` (default) means randomised for ``"aps"`` and ``"raps"`` and
        irrelevant for ``"lac"``; pass ``False`` for the deterministic APS.
    seed:
        Seed of the randomisation generator, for reproducibility. The
        generator is reset before every ``predict_set`` call, so the same
        input and seed always produce the same sets.
    """

    def __init__(
        self,
        score: str = "lac",
        confidence_level: float = 0.9,
        mondrian: bool = False,
        ordinal_contiguous: bool = False,
        raps_lambda: float = 0.01,
        raps_k_reg: int = 1,
        randomized: bool | None = None,
        seed: int = 0,
    ) -> None:
        if score not in _SCORES:
            raise ValueError(f"score must be one of {_SCORES}")
        if raps_lambda < 0.0:
            raise ValueError("raps_lambda must be >= 0")
        if raps_k_reg < 0:
            raise ValueError("raps_k_reg must be >= 0")
        self.score = score
        self.confidence_level = _check_level(confidence_level)
        self.alpha = 1.0 - self.confidence_level
        self.mondrian = bool(mondrian)
        self.ordinal_contiguous = bool(ordinal_contiguous)
        self.raps_lambda = float(raps_lambda)
        self.raps_k_reg = int(raps_k_reg)
        # MAPIE's include_last_label="randomized" is the calibration-preserving
        # default for APS/RAPS; the deterministic form over-covers.
        self.randomized = score in ("aps", "raps") and (
            randomized is None or bool(randomized)
        )
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self.classes_: NDArray[Any] | None = None
        self.qhat: float | dict[Any, float] | None = None
        self._thresholds: NDArray[np.float64] | None = None
        self.n_cal_: int = 0

    # -- fitting ---------------------------------------------------------- #
    def conformalize(
        self, proba_cal: ArrayLike, y_cal: ArrayLike, classes: ArrayLike
    ) -> Self:
        """Calibrate the threshold(s) on a held-out split."""
        labels = np.asarray(classes)
        if labels.ndim != 1 or labels.size == 0:
            raise ValueError("classes must be a non-empty 1D array")
        proba = _as_proba(proba_cal, int(labels.size))
        y_idx = _encode_labels(y_cal, labels)
        if proba.shape[0] != y_idx.size:
            raise ValueError("proba_cal and y_cal have different lengths")
        self.classes_ = labels
        if self.randomized:
            self._rng = np.random.default_rng(self.seed)

        scores = self._scores(proba)
        cal_scores = scores[np.arange(y_idx.size), y_idx]
        global_qhat = conformal_quantile(cal_scores, self.alpha)

        thresholds = np.full(int(labels.size), global_qhat, dtype=float)
        if self.mondrian:
            per_class: dict[Any, float] = {}
            for position, label in enumerate(labels.tolist()):
                mask = y_idx == position
                value = (
                    conformal_quantile(cal_scores[mask], self.alpha)
                    if np.any(mask)
                    else global_qhat
                )
                thresholds[position] = value
                per_class[label] = value
            self.qhat = per_class
        else:
            self.qhat = global_qhat
        self._thresholds = thresholds
        self.n_cal_ = int(y_idx.size)
        return self

    # -- scoring ---------------------------------------------------------- #
    def _scores(self, proba: NDArray[np.float64]) -> NDArray[np.float64]:
        """Per-sample, per-candidate-label conformity scores."""
        if self.score == "lac":
            return 1.0 - proba
        order = np.argsort(-proba, axis=1, kind="stable")
        ordered = np.take_along_axis(proba, order, axis=1)
        cumulative = np.cumsum(ordered, axis=1)
        if self.randomized:
            draw = self._rng.uniform(size=(proba.shape[0], 1))
            cumulative = cumulative - draw * ordered
        if self.score == "raps":
            ranks = np.arange(1, proba.shape[1] + 1, dtype=float)
            penalty = self.raps_lambda * np.maximum(0.0, ranks - self.raps_k_reg)
            cumulative = cumulative + penalty[None, :]
        scores = np.empty_like(cumulative)
        np.put_along_axis(scores, order, cumulative, axis=1)
        return scores

    # -- prediction ------------------------------------------------------- #
    def predict_set(self, proba: ArrayLike) -> NDArray[np.bool_]:
        """Boolean ``(n, n_classes)`` membership matrix.

        A set is empty when no candidate reaches the calibrated threshold; that
        is the statistically valid answer and ``coverage_metrics`` reports it
        as ``empty_rate``. Forcing the argmax into every set would make the
        empirical coverage a function of model accuracy, not of the requested
        level, and break the conformal guarantee.

        With ``randomized=True`` the uniform draws are seeded from ``seed`` and
        the generator is reset on every call, so two calls on the same matrix
        return the same sets.
        """
        if self._thresholds is None or self.classes_ is None:
            raise RuntimeError("SplitConformalClassifier must be conformalized first")
        proba_array = _as_proba(proba, int(self.classes_.size))
        if self.randomized:
            self._rng = np.random.default_rng(self.seed)
        scores = self._scores(proba_array)
        members = scores <= self._thresholds[None, :] + _TOL
        if self.ordinal_contiguous:
            argmax = np.argmax(proba_array, axis=1)
            members = _make_contiguous(members, argmax)
        return members

    def label_sets(self, proba: ArrayLike) -> list[list[Any]]:
        """Prediction sets as lists of class labels (CLI friendly)."""
        members = self.predict_set(proba)
        if self.classes_ is None:
            raise RuntimeError("calibrator has no classes")
        labels = self.classes_.tolist()
        return [[labels[column] for column in np.flatnonzero(row)] for row in members]

    def fit(self, proba_cal: ArrayLike, y_cal: ArrayLike, classes: ArrayLike) -> Self:
        """Scikit-learn style alias for :meth:`conformalize`."""
        return self.conformalize(proba_cal, y_cal, classes)

    def save(self, path: str | Path) -> Path:
        """Pickle the fitted conformal predictor to *path*."""
        return _save_conformal(self, path)

    @classmethod
    def load(cls, path: str | Path) -> SplitConformalClassifier:
        """Reload a pickled :class:`SplitConformalClassifier`."""
        return _load_conformal(cls, path)


def rps_scores(proba: ArrayLike) -> NDArray[np.float64]:
    """Ranked Probability Score conformity matrix ``(n, K)`` for ordered classes.

    Implements ordinal conformity scoring from arXiv:2606.24959: for each
    candidate rank ``k``, measures ``mean((P(y <= m) - I[k <= m])^2)`` over
    cumulative thresholds ``m = 0 .. K-2``. Smaller values indicate higher
    ordinal compatibility, producing naturally contiguous intervals.
    """
    probs = np.asarray(proba, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError(f"proba must have shape (n, K >= 2), got {probs.shape}")
    k_classes = probs.shape[1]
    cdf_pred = np.cumsum(probs, axis=1)[:, :-1]
    ranks = np.arange(k_classes - 1)[None, :]
    targets = (np.arange(k_classes)[:, None] <= ranks).astype(np.float64)
    diff = cdf_pred[:, None, :] - targets[None, :, :]
    return np.mean(diff * diff, axis=2)


class RPSOrdinalConformal:
    """Split ordinal conformal predictor using Ranked Probability Score (arXiv:2606.24959).

    Yields prediction sets / contiguous ordinal intervals with finite-sample
    marginal coverage (or per-class Mondrian coverage when ``mondrian=True``).
    """

    def __init__(
        self,
        confidence_level: float = 0.9,
        *,
        mondrian: bool = False,
        ordinal_contiguous: bool = True,
    ) -> None:
        self.confidence_level = _check_level(confidence_level)
        self.alpha = 1.0 - self.confidence_level
        self.mondrian = bool(mondrian)
        self.ordinal_contiguous = bool(ordinal_contiguous)
        self.classes_: NDArray[Any] | None = None
        self.qhat: float | dict[Any, float] | None = None
        self._thresholds: NDArray[np.float64] | None = None
        self.n_cal_: int = 0

    def conformalize(
        self, proba_cal: ArrayLike, y_cal: ArrayLike, classes: ArrayLike
    ) -> Self:
        """Fit RPS conformity thresholds on a held-out calibration split."""
        labels = np.asarray(classes)
        if labels.ndim != 1 or labels.size < 2:
            raise ValueError("classes must be a 1D array with >= 2 ordered labels")
        proba = _as_proba(proba_cal, int(labels.size))
        y_idx = _encode_labels(y_cal, labels)
        if proba.shape[0] != y_idx.size:
            raise ValueError("proba_cal and y_cal have different lengths")
        self.classes_ = labels

        scores = rps_scores(proba)
        cal_scores = scores[np.arange(y_idx.size), y_idx]
        global_qhat = conformal_quantile(cal_scores, self.alpha)

        thresholds = np.full(int(labels.size), global_qhat, dtype=float)
        if self.mondrian:
            per_class: dict[Any, float] = {}
            for position, label in enumerate(labels.tolist()):
                mask = y_idx == position
                value = (
                    conformal_quantile(cal_scores[mask], self.alpha)
                    if np.any(mask)
                    else global_qhat
                )
                thresholds[position] = value
                per_class[label] = value
            self.qhat = per_class
        else:
            self.qhat = global_qhat
        self._thresholds = thresholds
        self.n_cal_ = int(y_idx.size)
        return self

    def predict_set(self, proba: ArrayLike) -> NDArray[np.bool_]:
        """Return boolean ``(n, K)`` prediction sets for ordered classes."""
        if self._thresholds is None or self.classes_ is None:
            raise RuntimeError("RPSOrdinalConformal must be conformalized first")
        proba_array = _as_proba(proba, int(self.classes_.size))
        scores = rps_scores(proba_array)
        members = scores <= self._thresholds[None, :] + _TOL
        if self.ordinal_contiguous:
            anchor = np.argmin(scores, axis=1)
            members = _make_contiguous(members, anchor)
        return members

    def label_sets(self, proba: ArrayLike) -> list[list[Any]]:
        """Prediction sets as lists of ordered class labels."""
        members = self.predict_set(proba)
        if self.classes_ is None:
            raise RuntimeError("RPSOrdinalConformal has no classes")
        labels = self.classes_.tolist()
        return [[labels[column] for column in np.flatnonzero(row)] for row in members]

    def fit(self, proba_cal: ArrayLike, y_cal: ArrayLike, classes: ArrayLike) -> Self:
        """Scikit-learn style alias for :meth:`conformalize`."""
        return self.conformalize(proba_cal, y_cal, classes)

    def save(self, path: str | Path) -> Path:
        """Pickle the fitted ordinal conformal predictor to *path*."""
        return _save_conformal(self, path)

    @classmethod
    def load(cls, path: str | Path) -> RPSOrdinalConformal:
        """Reload a pickled :class:`RPSOrdinalConformal`."""
        return _load_conformal(cls, path)


# --------------------------------------------------------------------------- #
# regression
# --------------------------------------------------------------------------- #
class SplitConformalRegressor:
    """Split conformal on absolute residuals, with a symmetric interval."""

    def __init__(self, confidence_level: float = 0.9) -> None:
        self.confidence_level = _check_level(confidence_level)
        self.alpha = 1.0 - self.confidence_level
        self.qhat: float | None = None
        self.n_cal_: int = 0

    def conformalize(self, y_pred_cal: ArrayLike, y_cal: ArrayLike) -> Self:
        """Calibrate ``qhat`` on the absolute residuals of a held-out split."""
        predicted = np.asarray(y_pred_cal, dtype=float).ravel()
        observed = np.asarray(y_cal, dtype=float).ravel()
        if predicted.size != observed.size:
            raise ValueError("y_pred_cal and y_cal have different lengths")
        self.qhat = conformal_quantile(np.abs(observed - predicted), self.alpha)
        self.n_cal_ = int(observed.size)
        return self

    def predict_interval(
        self, y_pred: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(lower, upper)`` for each point prediction."""
        if self.qhat is None:
            raise RuntimeError("SplitConformalRegressor must be conformalized")
        predicted = np.asarray(y_pred, dtype=float).ravel()
        return predicted - self.qhat, predicted + self.qhat

    def fit(self, y_pred_cal: ArrayLike, y_cal: ArrayLike) -> Self:
        """Scikit-learn style alias for :meth:`conformalize`."""
        return self.conformalize(y_pred_cal, y_cal)

    def predict(
        self, y_pred: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Scikit-learn style alias for :meth:`predict_interval`."""
        return self.predict_interval(y_pred)

    def save(self, path: str | Path) -> Path:
        """Pickle the fitted regressor to *path*."""
        return _save_conformal(self, path)

    @classmethod
    def load(cls, path: str | Path) -> SplitConformalRegressor:
        """Reload a pickled :class:`SplitConformalRegressor`."""
        return _load_conformal(cls, path)


class ConformalizedQuantileRegressor:
    """CQR: widen the predicted quantile interval by the calibration residual."""

    def __init__(self, confidence_level: float = 0.9) -> None:
        self.confidence_level = _check_level(confidence_level)
        self.alpha = 1.0 - self.confidence_level
        self.qhat: float | None = None
        self.n_cal_: int = 0

    def conformalize(
        self,
        q_lo_cal: ArrayLike,
        q_hi_cal: ArrayLike,
        y_cal: ArrayLike,
    ) -> Self:
        """Calibrate ``qhat`` from ``max(q_lo - y, y - q_hi)``."""
        low = np.asarray(q_lo_cal, dtype=float).ravel()
        high = np.asarray(q_hi_cal, dtype=float).ravel()
        observed = np.asarray(y_cal, dtype=float).ravel()
        if not low.size == high.size == observed.size:
            raise ValueError("q_lo_cal, q_hi_cal and y_cal must align")
        scores = np.maximum(low - observed, observed - high)
        self.qhat = conformal_quantile(scores, self.alpha)
        self.n_cal_ = int(observed.size)
        return self

    def predict_interval(
        self, q_lo: ArrayLike, q_hi: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the conformalized ``(lower, upper)`` interval."""
        if self.qhat is None:
            raise RuntimeError("ConformalizedQuantileRegressor must be conformalized")
        low = np.asarray(q_lo, dtype=float).ravel()
        high = np.asarray(q_hi, dtype=float).ravel()
        if low.size != high.size:
            raise ValueError("q_lo and q_hi have different lengths")
        return low - self.qhat, high + self.qhat

    def fit(self, q_lo_cal: ArrayLike, q_hi_cal: ArrayLike, y_cal: ArrayLike) -> Self:
        """Scikit-learn style alias for :meth:`conformalize`."""
        return self.conformalize(q_lo_cal, q_hi_cal, y_cal)

    def predict(
        self, q_lo: ArrayLike, q_hi: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Scikit-learn style alias for :meth:`predict_interval`."""
        return self.predict_interval(q_lo, q_hi)

    def save(self, path: str | Path) -> Path:
        """Pickle the fitted CQR predictor to *path*."""
        return _save_conformal(self, path)

    @classmethod
    def load(cls, path: str | Path) -> ConformalizedQuantileRegressor:
        """Reload a pickled :class:`ConformalizedQuantileRegressor`."""
        return _load_conformal(cls, path)


def _save_conformal(obj: Any, path: str | Path) -> Path:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        pickle.dump(obj, handle)
    return target


def _load_conformal[T](cls: type[T], path: str | Path) -> T:
    source = Path(path).expanduser()
    with source.open("rb") as handle:
        loaded = pickle.load(handle)
    if not isinstance(loaded, cls):
        raise TypeError(f"{source} does not hold a {cls.__name__}")
    return loaded


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def coverage_metrics(
    sets: ArrayLike, y_true: ArrayLike, classes: ArrayLike
) -> dict[str, float]:
    """Marginal coverage, mean set size, empty rate and singleton rate."""
    labels = np.asarray(classes)
    matrix = _as_boolean_sets(sets, int(labels.size))
    y_idx = _encode_labels(y_true, labels)
    if matrix.shape[0] != y_idx.size:
        raise ValueError("sets and y_true have different lengths")
    hits = matrix[np.arange(y_idx.size), y_idx]
    sizes = matrix.sum(axis=1)
    return {
        "coverage": float(np.mean(hits)),
        "mean_set_size": float(np.mean(sizes)),
        "empty_rate": float(np.mean(sizes == 0)),
        "singleton_rate": float(np.mean(sizes == 1)),
    }


def per_class_coverage(
    sets: ArrayLike, y_true: ArrayLike, classes: ArrayLike
) -> pd.DataFrame:
    """Class-conditional coverage, one row per class."""
    labels = np.asarray(classes)
    matrix = _as_boolean_sets(sets, int(labels.size))
    y_idx = _encode_labels(y_true, labels)
    if matrix.shape[0] != y_idx.size:
        raise ValueError("sets and y_true have different lengths")
    hits = matrix[np.arange(y_idx.size), y_idx]
    sizes = matrix.sum(axis=1)
    rows: list[dict[str, Any]] = []
    for position, label in enumerate(labels.tolist()):
        mask = y_idx == position
        count = int(mask.sum())
        rows.append(
            {
                "label": label,
                "n": count,
                "coverage": float(hits[mask].mean()) if count else float("nan"),
                "mean_set_size": (float(sizes[mask].mean()) if count else float("nan")),
            }
        )
    return pd.DataFrame(rows, columns=["label", "n", "coverage", "mean_set_size"])


def size_stratified_coverage(
    sets: ArrayLike, y_true: ArrayLike, classes: ArrayLike
) -> pd.DataFrame:
    """Coverage per observed set size (MAPIE's size-stratified coverage)."""
    labels = np.asarray(classes)
    matrix = _as_boolean_sets(sets, int(labels.size))
    y_idx = _encode_labels(y_true, labels)
    if matrix.shape[0] != y_idx.size:
        raise ValueError("sets and y_true have different lengths")
    hits = matrix[np.arange(y_idx.size), y_idx]
    sizes = matrix.sum(axis=1)
    rows: list[dict[str, Any]] = []
    for size in np.unique(sizes):
        mask = sizes == size
        rows.append(
            {
                "set_size": int(size),
                "n": int(mask.sum()),
                "coverage": float(hits[mask].mean()),
            }
        )
    return pd.DataFrame(rows, columns=["set_size", "n", "coverage"])


def interval_metrics(y: ArrayLike, lo: ArrayLike, hi: ArrayLike) -> dict[str, float]:
    """Empirical coverage and mean width of a regression interval."""
    observed = np.asarray(y, dtype=float).ravel()
    lower = np.asarray(lo, dtype=float).ravel()
    upper = np.asarray(hi, dtype=float).ravel()
    if not observed.size == lower.size == upper.size:
        raise ValueError("y, lo and hi must have the same length")
    covered = (observed >= lower) & (observed <= upper)
    return {
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(upper - lower)),
    }


def coverage_curve(
    proba_cal: ArrayLike,
    y_cal: ArrayLike,
    proba_test: ArrayLike,
    y_test: ArrayLike,
    classes: ArrayLike,
    levels: ArrayLike,
    score: str = "lac",
    randomized: bool | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Empirical coverage and set size over a grid of confidence levels.

    Args:
        score: ``"lac"``, ``"aps"`` or ``"raps"``.
        randomized: ``None`` keeps the calibration-preserving default (randomised
            for APS/RAPS, irrelevant for LAC); ``False`` requests the
            deterministic APS score, which over-covers.
        seed: Seed of the APS/RAPS randomisation.

    Returns:
        One row per level with ``level``, ``coverage``, ``mean_set_size`` and
        ``empty_rate``.
    """
    rows: list[dict[str, float]] = []
    for level in np.asarray(levels, dtype=float).ravel():
        classifier = SplitConformalClassifier(
            score=score,
            confidence_level=float(level),
            randomized=randomized,
            seed=seed,
        )
        classifier.conformalize(proba_cal, y_cal, classes)
        members = classifier.predict_set(proba_test)
        metrics = coverage_metrics(members, y_test, classes)
        rows.append(
            {
                "level": float(level),
                "coverage": metrics["coverage"],
                "mean_set_size": metrics["mean_set_size"],
                "empty_rate": metrics["empty_rate"],
            }
        )
    return pd.DataFrame(
        rows, columns=["level", "coverage", "mean_set_size", "empty_rate"]
    )
