"""Per-class multiplicative thresholds for multiclass probabilities.

The decision rule is the one used in the CatBoost study::

    prediction = argmax(proba / thresholds)

A threshold below 1 makes its class easier to predict, above 1 makes it rarer.
The whole vector is scale invariant (multiplying every threshold by the same
constant does not change any prediction), so results are returned normalised to a
geometric mean of 1.

:func:`optimize_class_thresholds` searches without optuna: a seeded random search
in log space followed by a deterministic coordinate refinement, reusing
:func:`kalibrium.metrics.classification_metrics` for scoring.
"""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from kalibrium.metrics import classification_metrics

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

# metric name -> (key returned by classification_metrics, sign)
SCORE_KEYS: dict[str, tuple[str, float]] = {
    "f1_macro": ("f1_macro", 1.0),
    "f1": ("f1_macro", 1.0),
    "macro_f1": ("f1_macro", 1.0),
    "f1_weighted": ("f1_weighted", 1.0),
    "accuracy": ("accuracy", 1.0),
    "balanced_accuracy": ("balanced_accuracy", 1.0),
    "precision_macro": ("precision_macro", 1.0),
    "recall_macro": ("recall_macro", 1.0),
    "cohen_kappa": ("cohen_kappa", 1.0),
    "qwk": ("qwk", 1.0),
    "mae_ordinal": ("mae_ordinal", -1.0),
}

# multiplicative steps tried around the current value during refinement
REFINEMENT_GRIDS: tuple[tuple[float, ...], ...] = (
    (0.60, 0.75, 0.85, 0.92, 0.96, 1.00, 1.04, 1.08, 1.15, 1.25, 1.40, 1.60),
    (0.98, 0.99, 0.995, 1.00, 1.005, 1.01, 1.02),
)


def predict_with_thresholds(
    proba: np.ndarray,
    classes: Sequence[Any],
    thresholds: Mapping[Any, float] | Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Predict ``argmax(proba / thresholds)`` and return the original class labels.

    Args:
        proba: Array ``(n_samples, n_classes)``; columns follow ``classes`` order.
        classes: Class label for each probability column.
        thresholds: Mapping ``label -> threshold`` or one value per class. Labels
            missing from a mapping default to 1.0.

    Returns:
        Object array of predicted class labels.
    """
    class_list = list(classes)
    probabilities = _as_probability_matrix(proba, len(class_list))
    vector = threshold_vector(thresholds, class_list)
    winners = np.argmax(probabilities / vector, axis=1)
    return np.asarray(class_list, dtype=object)[winners]


def threshold_vector(
    thresholds: Mapping[Any, float] | Sequence[float] | np.ndarray,
    classes: Sequence[Any],
) -> np.ndarray:
    """Expand a threshold mapping or sequence to one positive float per class."""
    if isinstance(thresholds, Mapping):
        vector = np.asarray(
            [_lookup(thresholds, label) for label in classes], dtype=float
        )
    else:
        vector = np.asarray(list(thresholds), dtype=float)
        if vector.shape != (len(classes),):
            raise ValueError(
                f"expected {len(classes)} thresholds, got shape {vector.shape}"
            )
    if not np.all(np.isfinite(vector)) or np.any(vector <= 0):
        raise ValueError("every threshold must be finite and > 0")
    return vector


def optimize_class_thresholds(
    y_true: Sequence[Any] | np.ndarray,
    proba: np.ndarray,
    classes: Sequence[Any],
    metric: str = "f1_macro",
    n_trials: int = 200,
    bounds: tuple[float, float] = (0.5, 1.5),
    seed: int = 42,
) -> dict[Any, float]:
    """Maximise a metric over per-class multiplicative thresholds.

    Args:
        y_true: True labels.
        proba: Array ``(n_samples, n_classes)``, columns in ``classes`` order.
        classes: Class labels.
        metric: One of :data:`SCORE_KEYS` (``f1_macro``, ``f1_weighted``,
            ``accuracy``, ``balanced_accuracy``, ``precision_macro``,
            ``recall_macro``, ``cohen_kappa``, ``qwk``, ``mae_ordinal``).
        n_trials: Random candidates drawn in log space before refinement.
        bounds: Inclusive search range of every threshold.
        seed: Seed of the random search; refinement is deterministic.

    Returns:
        ``{label: threshold}`` normalised to a geometric mean of 1. The argmax
        baseline (all thresholds 1.0) is always evaluated first, so the search
        never returns a vector that scored below it on the same data (up to
        floating-point ties).

    Raises:
        ValueError: Unknown metric, invalid bounds, or a metric that the labels
            cannot support (for example ``qwk`` with a ``"ND"`` label).
    """
    class_list = list(classes)
    if not class_list:
        raise ValueError("classes must not be empty")
    if n_trials < 0:
        raise ValueError(f"n_trials must be >= 0, got {n_trials}")
    lower, upper = _validate_bounds(bounds)
    score_fn = _score_function(metric)
    probabilities = _as_probability_matrix(proba, len(class_list))
    truth = np.asarray(list(y_true), dtype=object)
    if truth.size != probabilities.shape[0]:
        raise ValueError(
            f"{truth.size} labels for {probabilities.shape[0]} probability rows"
        )

    best = np.ones(len(class_list), dtype=float)
    best_score = score_fn(
        truth, predict_with_thresholds(probabilities, class_list, best)
    )
    rng = np.random.default_rng(seed)
    log_bounds = (math.log(lower), math.log(upper))
    for _ in range(n_trials):
        candidate = np.exp(rng.uniform(log_bounds[0], log_bounds[1], len(class_list)))
        candidate_score = score_fn(
            truth, predict_with_thresholds(probabilities, class_list, candidate)
        )
        if candidate_score > best_score:
            best, best_score = candidate, candidate_score
    best, _ = _coordinate_refine(
        probabilities, class_list, truth, best, best_score, score_fn, lower, upper
    )
    normalised = best / float(np.exp(np.mean(np.log(best))))
    return {
        label: float(value) for label, value in zip(class_list, normalised, strict=True)
    }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _coordinate_refine(
    probabilities: np.ndarray,
    classes: Sequence[Any],
    truth: np.ndarray,
    start: np.ndarray,
    start_score: float,
    score_fn: Callable[[np.ndarray, np.ndarray], float],
    lower: float,
    upper: float,
) -> tuple[np.ndarray, float]:
    """Sweep one threshold at a time over shrinking multiplicative grids."""
    best = start.copy()
    best_score = start_score
    for grid in REFINEMENT_GRIDS:
        for _ in range(2):
            improved = False
            for index in range(best.size):
                candidate_value, candidate_score = _best_step(
                    probabilities,
                    classes,
                    truth,
                    best,
                    best_score,
                    score_fn,
                    index,
                    grid,
                    lower,
                    upper,
                )
                if candidate_score > best_score + 1e-12:
                    best[index] = candidate_value
                    best_score = candidate_score
                    improved = True
            if not improved:
                break
    return best, best_score


def _best_step(
    probabilities: np.ndarray,
    classes: Sequence[Any],
    truth: np.ndarray,
    current: np.ndarray,
    current_score: float,
    score_fn: Callable[[np.ndarray, np.ndarray], float],
    index: int,
    grid: Sequence[float],
    lower: float,
    upper: float,
) -> tuple[float, float]:
    """Best value of a single threshold on one grid, keeping the current one."""
    best_value = float(current[index])
    best_score = current_score
    for factor in grid:
        candidate_value = float(np.clip(current[index] * factor, lower, upper))
        if math.isclose(candidate_value, current[index], rel_tol=1e-12):
            continue
        candidate = current.copy()
        candidate[index] = candidate_value
        candidate_score = score_fn(
            truth, predict_with_thresholds(probabilities, classes, candidate)
        )
        if candidate_score > best_score + 1e-12:
            best_value, best_score = candidate_value, candidate_score
    return best_value, best_score


def _score_function(metric: str) -> Callable[[np.ndarray, np.ndarray], float]:
    """Build ``(y_true, y_pred) -> float`` for a named metric."""
    name = metric.lower()
    if name not in SCORE_KEYS:
        raise ValueError(f"unknown metric {metric!r}; choose from {sorted(SCORE_KEYS)}")
    key, sign = SCORE_KEYS[name]

    def score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        values = classification_metrics(y_true, y_pred)
        if key not in values:
            raise ValueError(f"metric {metric!r} needs labels castable to numbers")
        return sign * float(values[key])

    return score


def _as_probability_matrix(proba: np.ndarray, n_classes: int) -> np.ndarray:
    """Validate a ``(n, n_classes)`` probability matrix."""
    matrix = np.asarray(proba, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != n_classes:
        raise ValueError(f"proba must be (n, {n_classes}), got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("proba contains non-finite values")
    return matrix


def _lookup(thresholds: Mapping[Any, float], label: Any) -> float:
    """Threshold for a label, accepting a key written as ``1`` or ``"1"``."""
    if label in thresholds:
        return float(thresholds[label])
    wanted = str(_unwrap(label))
    for key, value in thresholds.items():
        if str(_unwrap(key)) == wanted:
            return float(value)
    return 1.0


def _unwrap(value: Any) -> Any:
    """Unwrap numpy scalars to plain Python values."""
    return value.item() if isinstance(value, np.generic) else value


def _validate_bounds(bounds: tuple[float, float]) -> tuple[float, float]:
    """Check the threshold search range."""
    if len(bounds) != 2:
        raise ValueError(f"bounds must hold two values, got {bounds!r}")
    lower, upper = float(bounds[0]), float(bounds[1])
    if not 0.0 < lower <= upper:
        raise ValueError(f"bounds must satisfy 0 < lower <= upper, got {bounds!r}")
    return lower, upper


class ThresholdOptimizer:
    """Scikit-learn style per-class multiplicative threshold optimizer.

    Tunes thresholds ``t`` on a validation/calibration split so predictions follow
    ``argmax(proba / t)`` toward the target metric without distorting the underlying
    calibrated probabilities.
    """

    def __init__(
        self,
        metric: str = "f1_macro",
        *,
        n_trials: int = 200,
        bounds: tuple[float, float] = (0.5, 1.5),
        seed: int = 42,
    ) -> None:
        _score_function(metric)
        _validate_bounds(bounds)
        if n_trials < 0:
            raise ValueError(f"n_trials must be >= 0, got {n_trials}")
        self.metric = str(metric)
        self.n_trials = int(n_trials)
        self.bounds = (float(bounds[0]), float(bounds[1]))
        self.seed = int(seed)
        self.classes_: list[Any] | None = None
        self.thresholds_: dict[Any, float] | None = None
        self.vector_: np.ndarray | None = None
        self.fitted_: bool = False

    def fit(
        self,
        proba: ArrayLike,
        y: ArrayLike,
        classes: Sequence[Any] | None = None,
    ) -> Self:
        """Fit per-class thresholds on held-out probabilities and labels."""
        matrix = np.asarray(proba, dtype=float)
        if matrix.ndim != 2:
            raise ValueError(f"proba must be 2D, got shape {matrix.shape}")
        labels_arr = np.asarray(y, dtype=object).ravel()
        if classes is None:
            resolved_classes: list[Any] = list(range(matrix.shape[1]))
        else:
            resolved_classes = list(classes)
        thresholds = optimize_class_thresholds(
            labels_arr,
            matrix,
            resolved_classes,
            metric=self.metric,
            n_trials=self.n_trials,
            bounds=self.bounds,
            seed=self.seed,
        )
        self.classes_ = resolved_classes
        self.thresholds_ = thresholds
        self.vector_ = threshold_vector(thresholds, resolved_classes)
        self.fitted_ = True
        return self

    def decision_function(self, proba: ArrayLike) -> np.ndarray:
        """Return threshold-rescaled scores before argmax."""
        if not self.fitted_ or self.classes_ is None or self.vector_ is None:
            raise RuntimeError("ThresholdOptimizer must be fitted first")
        matrix = _as_probability_matrix(
            np.asarray(proba, dtype=float), len(self.classes_)
        )
        return matrix / self.vector_[None, :]

    def predict(self, proba: ArrayLike) -> np.ndarray:
        """Predict class labels using the fitted multiplicative thresholds."""
        if not self.fitted_ or self.classes_ is None or self.vector_ is None:
            raise RuntimeError("ThresholdOptimizer must be fitted first")
        return predict_with_thresholds(
            np.asarray(proba, dtype=float), self.classes_, self.vector_
        )

    def fit_predict(
        self,
        proba: ArrayLike,
        y: ArrayLike,
        classes: Sequence[Any] | None = None,
    ) -> np.ndarray:
        """Fit thresholds and predict on the same probability matrix."""
        return self.fit(proba, y, classes).predict(proba)

    def score(self, proba: ArrayLike, y: ArrayLike) -> float:
        """Evaluate the configured objective metric on predicted labels."""
        score_fn = _score_function(self.metric)
        truth = np.asarray(y, dtype=object).ravel()
        return float(score_fn(truth, self.predict(proba)))

    def to_dict(self) -> dict[str, Any]:
        """Serialise optimizer configuration and learned thresholds to JSON-safe dict."""
        if not self.fitted_ or self.classes_ is None or self.thresholds_ is None:
            raise RuntimeError("ThresholdOptimizer must be fitted before serialising")
        return {
            "metric": self.metric,
            "n_trials": self.n_trials,
            "bounds": list(self.bounds),
            "seed": self.seed,
            "classes": [_unwrap(label) for label in self.classes_],
            "thresholds": {
                str(_unwrap(label)): float(val)
                for label, val in self.thresholds_.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ThresholdOptimizer:
        """Restore a fitted optimizer from :meth:`to_dict`."""
        bounds = payload.get("bounds", (0.5, 1.5))
        obj = cls(
            metric=str(payload.get("metric", "f1_macro")),
            n_trials=int(payload.get("n_trials", 200)),
            bounds=(float(bounds[0]), float(bounds[1])),
            seed=int(payload.get("seed", 42)),
        )
        classes = list(payload["classes"])
        raw_thresh = dict(payload["thresholds"])
        thresholds = {label: _lookup(raw_thresh, label) for label in classes}
        obj.classes_ = classes
        obj.thresholds_ = thresholds
        obj.vector_ = threshold_vector(thresholds, classes)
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
    def load(cls, path: str | Path) -> ThresholdOptimizer:
        """Load a pickled :class:`ThresholdOptimizer`."""
        source = Path(path).expanduser()
        with source.open("rb") as handle:
            loaded = pickle.load(handle)
        if not isinstance(loaded, cls):
            raise TypeError(f"{source} does not hold a {cls.__name__}")
        return loaded

    def __repr__(self) -> str:
        state = "fitted" if self.fitted_ else "unfitted"
        return f"ThresholdOptimizer(metric={self.metric!r}, {state})"
