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
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import polars as pl

from .calibration import _as_proba, _encode_labels

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

_SCORES = ("lac", "aps", "raps")
_TOL = 1e-12


def _save_conformal(obj: Any, path: str | Path) -> Path:
    """Pickle a fitted conformal predictor or helper object to *path*."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        pickle.dump(obj, handle)
    return target


def _load_conformal[T](cls: type[T], path: str | Path) -> T:
    """Reload a pickled object and verify it instantiates *cls*."""
    source = Path(path).expanduser()
    with source.open("rb") as handle:
        loaded = pickle.load(handle)
    if not isinstance(loaded, cls):
        raise TypeError(f"{source} does not hold a {cls.__name__}")
    return loaded


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def conformal_quantile(scores: ArrayLike, alpha: float) -> float:
    """Finite-sample corrected quantile of the calibration scores.

    Purpose: return the ((n + 1)(1 - alpha))-th order statistic so the
    split-conformal coverage guarantee holds for finite calibration sets.
    Logic: reject non-finite scores, return +inf when the required rank
    exceeds the sample size, and otherwise select the exact order statistic.

    Args:
        scores: Calibration conformity scores.
        alpha: Miscoverage level in (0, 1); confidence is 1 - alpha.

    Returns:
        Finite conformal threshold, or +inf when the calibration split is too
        small for the requested confidence level.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    raw = np.asarray(scores, dtype=float).ravel()
    if raw.size == 0:
        raise ValueError("cannot compute a conformal quantile without scores")
    if not np.all(np.isfinite(raw)):
        raise ValueError("calibration scores must be finite")
    values = np.sort(raw)
    n_scores = values.size
    rank = math.ceil((n_scores + 1) * (1.0 - alpha))
    if rank > n_scores:
        return float("inf")
    return float(values[max(rank - 1, 0)])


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
    """CQR with optional asymmetric, normalized, clipped and Mondrian modes.

    Purpose: calibrate quantile intervals on a disjoint calibration split while
    supporting heteroscedastic widths (normalized), separate tail residuals
    (asymmetric), per-group thresholds (Mondrian) and physical bounds.
    Logic: compute conformity scores from held-out residuals; widen lower and
    upper quantiles by the calibrated threshold(s) scaled by the local interval
    width; optionally clip to valid physical bounds and enforce ordering.

    Args:
        confidence_level: Target marginal coverage in (0, 1).
        asymmetric: Calibrate separate lower and upper tail thresholds.
        normalized: Divide residuals by the interval width before calibration
            (locally weighted CQR).
        scale_eps: Minimum scale used by normalized CQR.
        clip_bounds: Optional ``(lower, upper)`` physical clipping bounds;
            either side may be None.
    """

    def __init__(
        self,
        confidence_level: float = 0.9,
        *,
        asymmetric: bool = False,
        normalized: bool = False,
        scale_eps: float = 1e-6,
        clip_bounds: tuple[float | None, float | None] | None = None,
    ) -> None:
        self.confidence_level = _check_level(confidence_level)
        self.alpha = 1.0 - self.confidence_level
        self.asymmetric = bool(asymmetric)
        self.normalized = bool(normalized)
        self.scale_eps = float(scale_eps)
        if not np.isfinite(self.scale_eps) or self.scale_eps <= 0.0:
            raise ValueError("scale_eps must be finite and > 0")
        self.clip_bounds = clip_bounds
        self.qhat: (
            float | tuple[float, float] | dict[Any, float | tuple[float, float]] | None
        ) = None
        self._global_qhat: float | tuple[float, float] | None = None
        self.n_cal_: int = 0

    def _scales(
        self, low: NDArray[np.float64], high: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return per-row conformity score scales (1 for unnormalized CQR)."""
        if not self.normalized:
            return np.ones_like(low)
        return np.maximum(high - low, self.scale_eps)

    def _fit_one(
        self,
        low: NDArray[np.float64],
        high: NDArray[np.float64],
        observed: NDArray[np.float64],
    ) -> float | tuple[float, float]:
        """Fit global or asymmetric thresholds on one score subset."""
        scale = self._scales(low, high)
        if self.asymmetric:
            tail_alpha = self.alpha / 2.0
            q_lo = conformal_quantile((low - observed) / scale, tail_alpha)
            q_hi = conformal_quantile((observed - high) / scale, tail_alpha)
            return (q_lo, q_hi)
        scores = np.maximum(low - observed, observed - high) / scale
        return conformal_quantile(scores, self.alpha)

    def conformalize(
        self,
        q_lo_cal: ArrayLike,
        q_hi_cal: ArrayLike,
        y_cal: ArrayLike,
        groups: ArrayLike | None = None,
    ) -> Self:
        """Calibrate threshold(s) on a held-out, non-overlapping calibration split.

        Args:
            q_lo_cal: Predicted lower quantiles on the calibration split.
            q_hi_cal: Predicted upper quantiles on the calibration split.
            y_cal: Observed targets on the calibration split.
            groups: Optional group labels for Mondrian (group-conditional)
                thresholds; unseen groups fall back to the global threshold.

        Returns:
            ``self``.
        """
        low = np.asarray(q_lo_cal, dtype=float).ravel()
        high = np.asarray(q_hi_cal, dtype=float).ravel()
        observed = np.asarray(y_cal, dtype=float).ravel()
        if not low.size == high.size == observed.size:
            raise ValueError("q_lo_cal, q_hi_cal and y_cal must align")
        if low.size == 0:
            raise ValueError("calibration split is empty")
        if not (
            np.all(np.isfinite(low))
            and np.all(np.isfinite(high))
            and np.all(np.isfinite(observed))
        ):
            raise ValueError("calibration arrays must be finite")
        self._global_qhat = self._fit_one(low, high, observed)
        if groups is None:
            self.qhat = self._global_qhat
        else:
            group_arr = np.asarray(groups).ravel()
            if group_arr.size != observed.size:
                raise ValueError("groups must align with y_cal")
            per_group: dict[Any, float | tuple[float, float]] = {}
            for key in np.unique(group_arr):
                mask = group_arr == key
                clean_key = key.item() if isinstance(key, np.generic) else key
                per_group[clean_key] = self._fit_one(
                    low[mask], high[mask], observed[mask]
                )
            self.qhat = per_group
        self.n_cal_ = int(observed.size)
        return self

    def predict_interval(
        self,
        q_lo: ArrayLike,
        q_hi: ArrayLike,
        groups: ArrayLike | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the conformalized ``(lower, upper)`` interval.

        Args:
            q_lo: Predicted lower quantiles to adjust.
            q_hi: Predicted upper quantiles to adjust.
            groups: Optional group labels matching calibration groups.

        Returns:
            Arrays ``(lower, upper)`` clipped/ordered as configured.
        """
        if self._global_qhat is None:
            raise RuntimeError("ConformalizedQuantileRegressor must be conformalized")
        low = np.asarray(q_lo, dtype=float).ravel()
        high = np.asarray(q_hi, dtype=float).ravel()
        if low.size != high.size:
            raise ValueError("q_lo and q_hi have different lengths")
        scale = self._scales(low, high)
        adj_lo = np.empty_like(low)
        adj_hi = np.empty_like(high)
        if isinstance(self.qhat, dict) and groups is not None:
            group_arr = np.asarray(groups).ravel()
            if group_arr.size != low.size:
                raise ValueError("groups must align with q_lo")
            for idx, raw_key in enumerate(group_arr):
                key = raw_key.item() if isinstance(raw_key, np.generic) else raw_key
                threshold = self.qhat.get(key, self._global_qhat)
                if isinstance(threshold, tuple):
                    adj_lo[idx], adj_hi[idx] = threshold
                else:
                    adj_lo[idx] = adj_hi[idx] = threshold
        else:
            threshold = self._global_qhat
            if isinstance(threshold, tuple):
                adj_lo.fill(threshold[0])
                adj_hi.fill(threshold[1])
            else:
                adj_lo.fill(threshold)
                adj_hi.fill(threshold)
        out_lo = low - adj_lo * scale
        out_hi = high + adj_hi * scale
        if self.clip_bounds is not None:
            lo_bound, hi_bound = self.clip_bounds
            if lo_bound is not None:
                out_lo = np.maximum(out_lo, float(lo_bound))
                out_hi = np.maximum(out_hi, float(lo_bound))
            if hi_bound is not None:
                out_lo = np.minimum(out_lo, float(hi_bound))
                out_hi = np.minimum(out_hi, float(hi_bound))
        out_hi = np.maximum(out_hi, out_lo)
        return out_lo, out_hi

    def fit(
        self,
        q_lo_cal: ArrayLike,
        q_hi_cal: ArrayLike,
        y_cal: ArrayLike,
        groups: ArrayLike | None = None,
    ) -> Self:
        """Scikit-learn style alias for :meth:`conformalize`."""
        return self.conformalize(q_lo_cal, q_hi_cal, y_cal, groups=groups)

    def predict(
        self,
        q_lo: ArrayLike,
        q_hi: ArrayLike,
        groups: ArrayLike | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Scikit-learn style alias for :meth:`predict_interval`."""
        return self.predict_interval(q_lo, q_hi, groups=groups)

    def save(self, path: str | Path) -> Path:
        """Pickle the fitted CQR predictor to *path*."""
        return _save_conformal(self, path)

    @classmethod
    def load(cls, path: str | Path) -> ConformalizedQuantileRegressor:
        """Reload a pickled :class:`ConformalizedQuantileRegressor`."""
        return _load_conformal(cls, path)


class ConformalPIDRegressor:
    """Online PID / adaptive conformal interval-width controller.

    Purpose: maintain marginal coverage on non-stationary time series with
    delayed feedback by adjusting interval bounds from realised miscoverage.
    Logic: for each realised target, compute ``e_t = miss_t - alpha`` and
    update the additive interval offset with proportional, integral and
    derivative terms; a FIFO queue postpones updates by ``delay`` steps.

    Args:
        confidence_level: Target coverage in (0, 1).
        eta: Proportional gain on the current coverage error.
        integral_gain: Gain on the cumulative coverage error.
        derivative_gain: Gain on the error difference.
        delay: Number of feedback observations to buffer before applying an
            update (for example the day-ahead horizon in rows).
        clip_bounds: Optional ``(min_offset, max_offset)`` bounds on the
            interval expansion offset.
        initial_offset: Starting additive offset (0 gives base intervals).
    """

    def __init__(
        self,
        confidence_level: float = 0.9,
        *,
        eta: float = 0.05,
        integral_gain: float = 0.0,
        derivative_gain: float = 0.0,
        delay: int = 0,
        clip_bounds: tuple[float | None, float | None] | None = None,
        initial_offset: float = 0.0,
    ) -> None:
        self.confidence_level = _check_level(confidence_level)
        self.alpha = 1.0 - self.confidence_level
        self.eta = float(eta)
        self.integral_gain = float(integral_gain)
        self.derivative_gain = float(derivative_gain)
        if self.eta < 0.0 or self.integral_gain < 0.0 or self.derivative_gain < 0.0:
            raise ValueError("PID gains must be non-negative")
        if int(delay) != delay or delay < 0:
            raise ValueError("delay must be a non-negative integer")
        self.delay = int(delay)
        self.clip_bounds = clip_bounds
        self.offset = float(initial_offset)
        self.integral = 0.0
        self.previous_error = 0.0
        self.n_updates_: int = 0
        self._pending: deque[tuple[float, float, float]] = deque()

    def _apply_update(self, y_true: float, low: float, high: float) -> None:
        """Apply one PID update from a realised target and base interval."""
        miss = 1.0 if (y_true < low or y_true > high) else 0.0
        error = miss - self.alpha
        self.integral += error
        derivative = error - self.previous_error
        self.previous_error = error
        self.offset += (
            self.eta * error
            + self.integral_gain * self.integral
            + self.derivative_gain * derivative
        )
        if self.clip_bounds is not None:
            lo_bound, hi_bound = self.clip_bounds
            if lo_bound is not None:
                self.offset = max(self.offset, float(lo_bound))
            if hi_bound is not None:
                self.offset = min(self.offset, float(hi_bound))
        self.n_updates_ += 1

    def observe(self, y_true: ArrayLike, q_lo: ArrayLike, q_hi: ArrayLike) -> Self:
        """Feed realised targets and base intervals into the controller.

        Args:
            y_true: Observed targets (or a single scalar wrapped as 1-D).
            q_lo: Base lower bounds matching ``y_true``.
            q_hi: Base upper bounds matching ``y_true``.

        Returns:
            ``self``.
        """
        observed = np.asarray(y_true, dtype=float).ravel()
        low = np.asarray(q_lo, dtype=float).ravel()
        high = np.asarray(q_hi, dtype=float).ravel()
        if not observed.size == low.size == high.size:
            raise ValueError("y_true, q_lo and q_hi must align")
        if not (
            np.all(np.isfinite(observed))
            and np.all(np.isfinite(low))
            and np.all(np.isfinite(high))
        ):
            raise ValueError("feedback arrays must be finite")
        for truth, lo, hi in zip(observed, low, high, strict=True):
            if self.delay == 0:
                self._apply_update(float(truth), float(lo), float(hi))
            else:
                self._pending.append((float(truth), float(lo), float(hi)))
                while len(self._pending) > self.delay:
                    old_truth, old_lo, old_hi = self._pending.popleft()
                    self._apply_update(old_truth, old_lo, old_hi)
        return self

    def predict_interval(
        self, q_lo: ArrayLike, q_hi: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return base intervals widened or tightened by the current offset."""
        low = np.asarray(q_lo, dtype=float).ravel()
        high = np.asarray(q_hi, dtype=float).ravel()
        if low.size != high.size:
            raise ValueError("q_lo and q_hi must have the same length")
        out_lo = low - self.offset
        out_hi = high + self.offset
        out_hi = np.maximum(out_hi, out_lo)
        return out_lo, out_hi

    def save(self, path: str | Path) -> Path:
        """Pickle the online PID state to *path*."""
        return _save_conformal(self, path)

    @classmethod
    def load(cls, path: str | Path) -> ConformalPIDRegressor:
        """Reload a pickled :class:`ConformalPIDRegressor`."""
        return _load_conformal(cls, path)


def weighted_conformal_quantile(
    scores: ArrayLike, alpha: float, weights: ArrayLike | None = None
) -> float:
    """Weighted conformal quantile for non-exchangeable calibration samples.

    Purpose: give recent or distribution-shift-closer calibration samples more
    weight (NexCP/weighted conformal style). Logic: with no weights, delegate
    to :func:`conformal_quantile`; otherwise sort by score and return the first
    score whose normalised cumulative weight reaches ``1 - alpha``.

    Args:
        scores: Calibration conformity scores.
        alpha: Miscoverage level in (0, 1).
        weights: Optional non-negative finite weights aligned with scores.

    Returns:
        Weighted conformal threshold (or +inf when unweighted finite-sample
        rank exceeds the calibration size).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if weights is None:
        return conformal_quantile(scores, alpha)
    raw = np.asarray(scores, dtype=float).ravel()
    weight_array = np.asarray(weights, dtype=float).ravel()
    if raw.size == 0 or raw.size != weight_array.size:
        raise ValueError("scores and weights must be non-empty and aligned")
    if not (np.all(np.isfinite(raw)) and np.all(np.isfinite(weight_array))):
        raise ValueError("scores and weights must be finite")
    if np.any(weight_array < 0.0) or float(np.sum(weight_array)) <= 0.0:
        raise ValueError("weights must be non-negative with a positive sum")
    order = np.argsort(raw, kind="stable")
    sorted_scores = raw[order]
    sorted_weights = weight_array[order]
    cumulative = np.cumsum(sorted_weights) / float(np.sum(sorted_weights))
    target = 1.0 - alpha
    position = int(np.searchsorted(cumulative, target - 1e-12, side="left"))
    return float(sorted_scores[min(position, sorted_scores.size - 1)])


class WeightedConformalRegressor:
    """Split conformal regressor with optional calibration sample weights."""

    def __init__(self, confidence_level: float = 0.9) -> None:
        self.confidence_level = _check_level(confidence_level)
        self.alpha = 1.0 - self.confidence_level
        self.qhat: float | None = None
        self.n_cal_: int = 0

    def conformalize(
        self,
        y_pred_cal: ArrayLike,
        y_cal: ArrayLike,
        weights: ArrayLike | None = None,
    ) -> Self:
        """Calibrate absolute residuals with optional per-row weights."""
        predicted = np.asarray(y_pred_cal, dtype=float).ravel()
        observed = np.asarray(y_cal, dtype=float).ravel()
        if predicted.size != observed.size:
            raise ValueError("y_pred_cal and y_cal have different lengths")
        if not (np.all(np.isfinite(predicted)) and np.all(np.isfinite(observed))):
            raise ValueError("calibration arrays must be finite")
        self.qhat = weighted_conformal_quantile(
            np.abs(observed - predicted), self.alpha, weights=weights
        )
        self.n_cal_ = int(observed.size)
        return self

    def predict_interval(
        self, y_pred: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return symmetric ``(lower, upper)`` weighted-conformal intervals."""
        if self.qhat is None:
            raise RuntimeError("WeightedConformalRegressor must be conformalized")
        predicted = np.asarray(y_pred, dtype=float).ravel()
        return predicted - self.qhat, predicted + self.qhat

    def fit(
        self,
        y_pred_cal: ArrayLike,
        y_cal: ArrayLike,
        weights: ArrayLike | None = None,
    ) -> Self:
        """Scikit-learn style alias for :meth:`conformalize`."""
        return self.conformalize(y_pred_cal, y_cal, weights=weights)

    def predict(
        self, y_pred: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Scikit-learn style alias for :meth:`predict_interval`."""
        return self.predict_interval(y_pred)

    def save(self, path: str | Path) -> Path:
        """Pickle the calibrated weighted regressor to *path*."""
        return _save_conformal(self, path)

    @classmethod
    def load(cls, path: str | Path) -> WeightedConformalRegressor:
        """Reload a pickled :class:`WeightedConformalRegressor`."""
        return _load_conformal(cls, path)


class EnsembleConformalQuantileRegressor:
    """EnCQR-style ensemble CQR aggregating member quantile forecasts.

    Purpose: reduce variance from bootstrap/ensemble quantile models before
    applying CQR calibration (Jensen et al., arXiv:2202.08756). Logic:
    aggregate each row's member lower/upper quantiles with a configurable
    quantile (default median), then delegate calibration and prediction to
    :class:`ConformalizedQuantileRegressor`.

    Args:
        confidence_level: Target coverage in (0, 1).
        member_quantile: Quantile used across ensemble members (0.5 median).
        **cqr_options: Forwarded to ``ConformalizedQuantileRegressor``
            (``asymmetric``, ``normalized``, ``clip_bounds``).
    """

    def __init__(
        self,
        confidence_level: float = 0.9,
        *,
        member_quantile: float = 0.5,
        **cqr_options: Any,
    ) -> None:
        if not 0.0 <= float(member_quantile) <= 1.0:
            raise ValueError("member_quantile must be in [0, 1]")
        self.member_quantile = float(member_quantile)
        self.cqr_ = ConformalizedQuantileRegressor(
            confidence_level=confidence_level, **cqr_options
        )
        self.confidence_level = self.cqr_.confidence_level
        self.qhat: (
            float | tuple[float, float] | dict[Any, float | tuple[float, float]] | None
        ) = None
        self.n_cal_: int = 0

    def _aggregate(self, values: ArrayLike, name: str) -> NDArray[np.float64]:
        """Aggregate 1-D bounds or (n, members) ensemble bounds per row."""
        array = np.asarray(values, dtype=float)
        if array.ndim == 1:
            return array
        if array.ndim == 2:
            return np.quantile(array, self.member_quantile, axis=1)
        raise ValueError(f"{name} must be 1-D or 2-D, got shape {array.shape}")

    def conformalize(
        self,
        q_lo_cal: ArrayLike,
        q_hi_cal: ArrayLike,
        y_cal: ArrayLike,
        groups: ArrayLike | None = None,
    ) -> Self:
        """Aggregate ensemble bounds and calibrate CQR on a held-out split."""
        low = self._aggregate(q_lo_cal, "q_lo_cal")
        high = self._aggregate(q_hi_cal, "q_hi_cal")
        self.cqr_.conformalize(low, high, y_cal, groups=groups)
        self.qhat = self.cqr_.qhat
        self.n_cal_ = self.cqr_.n_cal_
        return self

    def predict_interval(
        self,
        q_lo: ArrayLike,
        q_hi: ArrayLike,
        groups: ArrayLike | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Aggregate ensemble bounds and return the CQR interval."""
        low = self._aggregate(q_lo, "q_lo")
        high = self._aggregate(q_hi, "q_hi")
        return self.cqr_.predict_interval(low, high, groups=groups)

    def fit(
        self,
        q_lo_cal: ArrayLike,
        q_hi_cal: ArrayLike,
        y_cal: ArrayLike,
        groups: ArrayLike | None = None,
    ) -> Self:
        """Scikit-learn style alias for :meth:`conformalize`."""
        return self.conformalize(q_lo_cal, q_hi_cal, y_cal, groups=groups)

    def predict(
        self,
        q_lo: ArrayLike,
        q_hi: ArrayLike,
        groups: ArrayLike | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Scikit-learn style alias for :meth:`predict_interval`."""
        return self.predict_interval(q_lo, q_hi, groups=groups)

    def save(self, path: str | Path) -> Path:
        """Pickle the fitted ensemble CQR predictor to *path*."""
        return _save_conformal(self, path)

    @classmethod
    def load(cls, path: str | Path) -> EnsembleConformalQuantileRegressor:
        """Reload a pickled :class:`EnsembleConformalQuantileRegressor`."""
        return _load_conformal(cls, path)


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
) -> pl.DataFrame:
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
    return pl.DataFrame(rows, schema=["label", "n", "coverage", "mean_set_size"])


def size_stratified_coverage(
    sets: ArrayLike, y_true: ArrayLike, classes: ArrayLike
) -> pl.DataFrame:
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
    return pl.DataFrame(rows, schema=["set_size", "n", "coverage"])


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
) -> pl.DataFrame:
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
    return pl.DataFrame(
        rows,
        schema={
            "level": pl.Float64,
            "coverage": pl.Float64,
            "mean_set_size": pl.Float64,
            "empty_rate": pl.Float64,
        },
    )
