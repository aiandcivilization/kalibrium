"""Composable scikit-learn style post-processing pipeline.

Chains probability calibration, optional multiplicative class thresholding, and
optional conformal prediction sets/intervals behind a single ``fit`` /
``predict_proba`` / ``predict`` / ``predict_set`` / ``evaluate`` / ``save`` API.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from .calibration import CALIBRATORS, BaseCalibrator, calibration_report
from .conformal import RPSOrdinalConformal, SplitConformalClassifier, coverage_metrics
from .metrics import classification_metrics
from .thresholds import ThresholdOptimizer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

__all__ = ["PostProcessingPipeline"]


class PostProcessingPipeline:
    """Composable ``calibrator -> thresholds -> conformal`` estimator pipeline.

    Accepts either names from :data:`kalibrium.calibration.CALIBRATORS` / conformal
    scores (``"lac"``, ``"aps"``, ``"raps"``, ``"rps"``) or already-configured
    estimator instances so both config-driven studies and interactive notebooks
    reuse the exact same decision pipeline.
    """

    def __init__(
        self,
        *,
        calibrator: BaseCalibrator | str | None = "temperature",
        thresholds: ThresholdOptimizer | bool | None = None,
        threshold_metric: str = "f1_macro",
        conformal: SplitConformalClassifier | RPSOrdinalConformal | str | None = None,
        confidence_level: float = 0.9,
        mondrian: bool = False,
        ordinal_contiguous: bool = False,
    ) -> None:
        self.calibrator_spec = calibrator
        self.thresholds_spec = thresholds
        self.threshold_metric = str(threshold_metric)
        self.conformal_spec = conformal
        self.confidence_level = float(confidence_level)
        self.mondrian = bool(mondrian)
        self.ordinal_contiguous = bool(ordinal_contiguous)

        self.calibrator_: BaseCalibrator | None = _resolve_calibrator(calibrator)
        self.thresholds_: ThresholdOptimizer | None = _resolve_thresholds(
            thresholds, metric=self.threshold_metric
        )
        self.conformal_: SplitConformalClassifier | RPSOrdinalConformal | None = (
            _resolve_conformal(
                conformal,
                confidence_level=self.confidence_level,
                mondrian=self.mondrian,
                ordinal_contiguous=self.ordinal_contiguous,
            )
        )
        self.classes_: NDArray[Any] | None = None
        self.fitted_: bool = False

    def fit(
        self,
        proba_cal: ArrayLike,
        y_cal: ArrayLike,
        classes: Sequence[Any] | np.ndarray,
        *,
        proba_thresh: ArrayLike | None = None,
        y_thresh: ArrayLike | None = None,
    ) -> Self:
        """Fit calibration, optional thresholds, and optional conformal sets.

        When *proba_thresh* and *y_thresh* are provided, threshold tuning uses
        that separate validation slice on calibrated probabilities; otherwise it
        uses the same calibration slice.
        """
        labels = np.asarray(list(classes))
        if labels.ndim != 1 or labels.size == 0:
            raise ValueError("classes must be a non-empty 1D sequence")
        self.classes_ = labels

        cal_probs = np.asarray(proba_cal, dtype=float)
        if self.calibrator_ is not None:
            cal_probs = self.calibrator_.fit_transform(cal_probs, y_cal, labels)

        if self.thresholds_ is not None:
            thresh_probs = (
                self.predict_proba_raw(proba_thresh)
                if proba_thresh is not None
                else cal_probs
            )
            thresh_y = y_thresh if y_thresh is not None else y_cal
            self.thresholds_.fit(thresh_probs, thresh_y, classes=labels.tolist())

        if self.conformal_ is not None:
            self.conformal_.conformalize(cal_probs, y_cal, labels)

        self.fitted_ = True
        return self

    def predict_proba_raw(self, proba: ArrayLike) -> NDArray[np.float64]:
        """Apply calibration when enabled, without requiring full pipeline fit."""
        matrix = np.asarray(proba, dtype=float)
        if self.calibrator_ is not None and self.calibrator_.fitted_:
            return self.calibrator_.transform(matrix)
        return matrix

    def predict_proba(self, proba: ArrayLike) -> NDArray[np.float64]:
        """Return calibrated probabilities (or validated input when uncalibrated)."""
        self._require_fitted()
        return self.predict_proba_raw(proba)

    def predict(self, proba: ArrayLike) -> NDArray[Any]:
        """Predict class labels via thresholds when fitted, else calibrated argmax."""
        self._require_fitted()
        calibrated = self.predict_proba_raw(proba)
        if self.thresholds_ is not None:
            return self.thresholds_.predict(calibrated)
        assert self.classes_ is not None
        return np.asarray(self.classes_, dtype=object)[np.argmax(calibrated, axis=1)]

    def predict_set(self, proba: ArrayLike) -> NDArray[np.bool_]:
        """Return boolean conformal prediction set matrix ``(n, K)``."""
        self._require_fitted()
        if self.conformal_ is None:
            raise RuntimeError("PostProcessingPipeline has no conformal predictor")
        return self.conformal_.predict_set(self.predict_proba_raw(proba))

    def predict_label_sets(self, proba: ArrayLike) -> list[list[Any]]:
        """Return conformal prediction sets as lists of class labels."""
        self._require_fitted()
        if self.conformal_ is None:
            raise RuntimeError("PostProcessingPipeline has no conformal predictor")
        return self.conformal_.label_sets(self.predict_proba_raw(proba))

    def evaluate(
        self, proba: ArrayLike, y_true: Sequence[Any] | np.ndarray
    ) -> dict[str, Any]:
        """Score classification, probability calibration, and optional conformal coverage."""
        self._require_fitted()
        assert self.classes_ is not None
        calibrated = self.predict_proba_raw(proba)
        y_pred = self.predict(proba)
        report: dict[str, Any] = {
            "classification": classification_metrics(
                list(y_true), y_pred, labels=self.classes_.tolist()
            ),
            "calibration": calibration_report(y_true, calibrated, self.classes_),
        }
        if self.conformal_ is not None:
            sets = self.conformal_.predict_set(calibrated)
            report["conformal"] = coverage_metrics(sets, y_true, self.classes_)
        return report

    def save(self, path: str | Path) -> Path:
        """Pickle the fitted post-processing pipeline to disk."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(self, handle)
        return target

    @classmethod
    def load(cls, path: str | Path) -> PostProcessingPipeline:
        """Reload a pickled :class:`PostProcessingPipeline`."""
        source = Path(path).expanduser()
        with source.open("rb") as handle:
            loaded = pickle.load(handle)
        if not isinstance(loaded, cls):
            raise TypeError(f"{source} does not hold a {cls.__name__}")
        return loaded

    def _require_fitted(self) -> None:
        if not self.fitted_ or self.classes_ is None:
            raise RuntimeError("PostProcessingPipeline must be fitted first")

    def __repr__(self) -> str:
        state = "fitted" if self.fitted_ else "unfitted"
        return (
            f"PostProcessingPipeline(calibrator={type(self.calibrator_).__name__ if self.calibrator_ else None}, "
            f"thresholds={self.thresholds_ is not None}, "
            f"conformal={type(self.conformal_).__name__ if self.conformal_ else None}, {state})"
        )


def _resolve_calibrator(spec: BaseCalibrator | str | None) -> BaseCalibrator | None:
    if spec is None or isinstance(spec, BaseCalibrator):
        return spec
    key = str(spec).lower()
    if key not in CALIBRATORS:
        raise ValueError(
            f"unknown calibrator {spec!r}; choose from {sorted(CALIBRATORS)}"
        )
    return CALIBRATORS[key]()


def _resolve_thresholds(
    spec: ThresholdOptimizer | bool | None, *, metric: str
) -> ThresholdOptimizer | None:
    if spec is None or spec is False:
        return None
    if spec is True:
        return ThresholdOptimizer(metric=metric)
    return spec


def _resolve_conformal(
    spec: SplitConformalClassifier | RPSOrdinalConformal | str | None,
    *,
    confidence_level: float,
    mondrian: bool,
    ordinal_contiguous: bool,
) -> SplitConformalClassifier | RPSOrdinalConformal | None:
    if spec is None or isinstance(
        spec, (SplitConformalClassifier, RPSOrdinalConformal)
    ):
        return spec
    key = str(spec).lower()
    if key == "rps":
        return RPSOrdinalConformal(
            confidence_level=confidence_level,
            mondrian=mondrian,
            ordinal_contiguous=ordinal_contiguous or True,
        )
    return SplitConformalClassifier(
        score=key,
        confidence_level=confidence_level,
        mondrian=mondrian,
        ordinal_contiguous=ordinal_contiguous,
    )
