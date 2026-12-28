"""Class-imbalance diagnostics and remedies.

The module answers three questions in order:

1. *How bad is it?* :func:`diagnose_imbalance` returns a validated
   :class:`ImbalanceReport` with counts, shares, per-class imbalance ratios, a
   normalised Shannon entropy, the minority classes and the effective number of
   samples per class (Cui et al., 2019).
2. *What should I do first?* :func:`recommend_strategy` returns an ordered list
   of :class:`Recommendation` for one model family.  Splitting and metric choice
   come first, reweighting next, threshold moving and resampling after that, and
   calibration last because class weights distort probabilities.
3. *How do I implement it?* :func:`compute_class_weights`, :func:`sample_weights`,
   :func:`random_oversample`, :func:`random_undersample`, :func:`smote`,
   :func:`model_imbalance_params` and :func:`prior_shift_correction` produce the
   concrete objects the training code consumes.

Severity cut-offs (documented, deterministic)::

    none      imbalance_ratio < 1.5
    mild      1.5 <= imbalance_ratio < 3
    moderate  3 <= imbalance_ratio < 10
    severe    10 <= imbalance_ratio < 30
    extreme   imbalance_ratio >= 30

``imbalance_ratio`` is ``max(class counts) / min(class counts)``.  When the
normalised entropy is below 0.6 the label distribution is also concentrated, so
the ratio-based band is escalated by one level (never beyond ``extreme``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

Severity = Literal["none", "mild", "moderate", "severe", "extreme"]
Task = Literal["multiclass", "binary"]

SEVERITY_BANDS: tuple[tuple[str, float, float], ...] = (
    ("none", 1.0, 1.5),
    ("mild", 1.5, 3.0),
    ("moderate", 3.0, 10.0),
    ("severe", 10.0, 30.0),
    ("extreme", 30.0, float("inf")),
)
"""``(name, lower_bound, upper_bound)`` with the lower bound included."""

ENTROPY_ESCALATION = 0.6
"""Below this normalised entropy the severity is escalated by one band."""

MODEL_FAMILIES = ("catboost", "lightgbm", "xgboost", "sklearn", "torch")

WEIGHT_METHODS = ("balanced", "sqrt_balanced", "effective_number", "inverse_freq")


# ---------------------------------------------------------------------------
# report objects
# ---------------------------------------------------------------------------
class ClassProfile(BaseModel):
    """One row of the per-class diagnosis."""

    model_config = ConfigDict(extra="forbid")

    label: str
    count: int
    share: float
    imbalance_ratio: float = Field(description="majority count / this class count")
    effective_number: float = Field(description="(1 - beta**count) / (1 - beta)")
    is_minority: bool = Field(description="share below 1 / (2 * n_classes)")


class ImbalanceReport(BaseModel):
    """Validated diagnosis of a label vector."""

    model_config = ConfigDict(extra="forbid")

    task: Task
    n_samples: int
    n_classes: int
    counts: dict[str, int]
    shares: dict[str, float]
    imbalance_ratio: float
    per_class_ir: dict[str, float]
    normalized_entropy: float = Field(description="Shannon entropy / log(n_classes)")
    minority_classes: list[str]
    effective_number: dict[str, float]
    majority_class: str
    minority_class: str
    profiles: list[ClassProfile]
    severity: Severity
    severity_rule: str
    notes: str


class Recommendation(BaseModel):
    """One ordered remedy with its rationale and ready-to-use parameters."""

    model_config = ConfigDict(extra="forbid")

    name: str
    rationale: str
    params: dict[str, Any]
    priority: int = Field(description="1 = apply first")


# ---------------------------------------------------------------------------
# diagnosis
# ---------------------------------------------------------------------------
def diagnose_imbalance(
    y: Sequence[Any] | np.ndarray, task: Task = "multiclass"
) -> ImbalanceReport:
    """Profile the class distribution of ``y``.

    Args:
        y: Label vector.
        task: ``"binary"`` requires exactly two labels; ``"multiclass"`` accepts
            two or more.

    Returns:
        :class:`ImbalanceReport` with counts, shares, ratios, entropy, minority
        classes and effective numbers.

    Raises:
        ValueError: empty vector, unsupported task, or a binary task with a
            number of classes other than two.
    """
    if task not in ("multiclass", "binary"):
        raise ValueError(f"task must be 'multiclass' or 'binary', got {task!r}")
    labels, counts = np.unique(np.asarray(y).ravel(), return_counts=True)
    if labels.size == 0:
        raise ValueError("y is empty")
    if task == "binary" and labels.size != 2:
        raise ValueError(f"binary task needs 2 classes, got {labels.size}")

    n = int(counts.sum())
    n_classes = int(labels.size)
    keys = [_label_key(label) for label in labels]
    count_map = {key: int(count) for key, count in zip(keys, counts, strict=False)}
    share_map = {key: float(count / n) for key, count in count_map.items()}
    counts = np.asarray(counts, dtype=float)
    ib_ratio = float(counts.max() / counts.min())

    probs = counts / n
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-300, None))))
    normalized_entropy = float(entropy / np.log(n_classes)) if n_classes > 1 else 0.0

    minority_cut = 1.0 / (2.0 * n_classes)
    effective = effective_number(counts, beta=0.999)
    majority_count = float(counts.max())
    profiles = [
        ClassProfile(
            label=key,
            count=int(count),
            share=float(share),
            imbalance_ratio=majority_count / float(count),
            effective_number=float(eff),
            is_minority=bool(share < minority_cut),
        )
        for key, count, share, eff in zip(keys, counts, probs, effective, strict=False)
    ]
    severity = severity_from_ratio(ib_ratio, normalized_entropy)
    minority = [profile.label for profile in profiles if profile.is_minority]
    majority_class = keys[int(np.argmax(counts))]
    minority_class = keys[int(np.argmin(counts))]

    notes = (
        f"{len(minority)} of {n_classes} classes hold less than "
        f"1/(2K) = {minority_cut:.1%} of the rows; "
        f"effective samples range from {effective.min():.1f} to {effective.max():.1f}."
    )
    return ImbalanceReport(
        task=task,
        n_samples=n,
        n_classes=n_classes,
        counts=count_map,
        shares=share_map,
        imbalance_ratio=ib_ratio,
        per_class_ir={profile.label: profile.imbalance_ratio for profile in profiles},
        normalized_entropy=normalized_entropy,
        minority_classes=minority,
        effective_number={
            profile.label: profile.effective_number for profile in profiles
        },
        majority_class=majority_class,
        minority_class=minority_class,
        profiles=profiles,
        severity=severity,
        severity_rule=(
            "imbalance_ratio bands 1.5 / 3 / 10 / 30, escalated one level when "
            f"normalised entropy < {ENTROPY_ESCALATION}"
        ),
        notes=notes,
    )


def severity_from_ratio(
    imbalance_ratio: float, normalized_entropy: float | None = None
) -> Severity:
    """Map an imbalance ratio to a severity band, optionally escalating on entropy."""
    names = [band[0] for band in SEVERITY_BANDS]
    index = 0
    for position, (_, lower, upper) in enumerate(SEVERITY_BANDS):
        if lower <= imbalance_ratio < upper:
            index = position
            break
    else:
        index = len(SEVERITY_BANDS) - 1
    if (
        normalized_entropy is not None
        and normalized_entropy < ENTROPY_ESCALATION
        and 0 < index < len(SEVERITY_BANDS) - 1
    ):
        index += 1
    return names[index]  # type: ignore[return-value]


def effective_number(counts: Sequence[float], beta: float = 0.999) -> np.ndarray:
    """Effective number of samples per class (Cui et al., CVPR 2019)."""
    values = np.asarray(counts, dtype=float)
    if not 0.0 <= beta < 1.0:
        raise ValueError(f"beta must be in [0, 1), got {beta}")
    if beta == 0.0:
        return values.copy()
    return (1.0 - np.power(beta, values)) / (1.0 - beta)


# ---------------------------------------------------------------------------
# recommendations
# ---------------------------------------------------------------------------
_NAMES = {
    "split": "Stratified splitting",
    "metrics": "Imbalance-aware metrics",
    "reweight": "Loss reweighting",
    "threshold": "Threshold moving",
    "resample": "Resampling",
    "ensemble": "Balanced ensemble",
    "calibration": "Post-hoc calibration",
}


def recommend_strategy(
    report: ImbalanceReport,
    n_samples: int,
    model: str = "catboost",
    has_text: bool = False,
) -> list[Recommendation]:
    """Order the remedies for one model family.

    The order is fixed by design: split, metrics, reweighting, threshold moving,
    resampling, ensemble, calibration.  Calibration comes last because class
    weights and resampling both distort the probability scale.

    Args:
        report: Output of :func:`diagnose_imbalance`.
        n_samples: Number of rows available for training.
        model: One of ``catboost``, ``lightgbm``, ``xgboost``, ``sklearn``,
            ``torch``.
        has_text: True when the feature matrix contains raw text.  It disables
            SMOTE and heavy undersampling advice.

    Returns:
        Recommendations sorted by ``priority`` (1 first).
    """
    family = model.lower()
    if family not in MODEL_FAMILIES:
        raise ValueError(f"model must be one of {MODEL_FAMILIES}, got {model!r}")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    moderate = report.severity in ("moderate", "severe", "extreme")
    recs = [
        _split_recommendation(report),
        _metrics_recommendation(report),
        _reweight_recommendation(report, family),
        _threshold_recommendation(report),
        _resample_recommendation(report, n_samples, has_text),
        _ensemble_recommendation(report),
        _calibration_recommendation(report),
    ]
    if not moderate:
        # Mild imbalance: resampling and ensembles cost more than they return.
        recs = [
            rec
            for rec in recs
            if rec.name not in (_NAMES["resample"], _NAMES["ensemble"])
        ]
    for priority, rec in enumerate(recs, start=1):
        rec.priority = priority
    return recs


def _split_recommendation(report: ImbalanceReport) -> Recommendation:
    return Recommendation(
        name=_NAMES["split"],
        rationale=(
            "A random split can leave a minority class under-represented in the "
            "validation fold; stratifying keeps the shares stable and makes the "
            "per-class metrics comparable across folds."
        ),
        params={
            "splitter": "StratifiedKFold",
            "n_splits": 5,
            "shuffle": True,
            "random_state": 42,
            "stratify": "y",
            "holdout": {"test_size": 0.2, "stratify": "y"},
        },
        priority=1,
    )


def _metrics_recommendation(report: ImbalanceReport) -> Recommendation:
    primary = "pr_auc" if report.task == "binary" else "f1_macro"
    report_metrics = [
        "balanced_accuracy",
        "f1_macro",
        "precision_macro",
        "recall_macro",
    ]
    if report.task == "binary":
        report_metrics.append("average_precision")
    else:
        report_metrics.append("roc_auc_ovr")
    ordinal_hint = ""
    if report.n_classes >= 3 and all(_looks_numeric(key) for key in report.counts):
        ordinal_hint = (
            " Labels are numeric and ordered: also report QWK and MAE-ordinal."
        )
    return Recommendation(
        name=_NAMES["metrics"],
        rationale=(
            "Accuracy rewards the majority class. Balanced accuracy, macro F1 and "
            "PR-AUC weight every class equally; QWK is the ordinal variant."
            + ordinal_hint
        ),
        params={
            "primary": primary,
            "report": report_metrics,
            "avoid": ["accuracy", "micro_f1"],
            "helper": "kalibrium.metrics.classification_metrics",
        },
        priority=2,
    )


def _reweight_recommendation(report: ImbalanceReport, model: str) -> Recommendation:
    if model == "catboost":
        scheme = (
            "Balanced"
            if report.severity in ("moderate", "severe", "extreme")
            else "SqrtBalanced"
        )
        params: dict[str, Any] = {"auto_class_weights": scheme}
        fallback = {"class_weights": "explicit list in sorted label order"}
    elif model == "lightgbm":
        params = {"class_weight": "balanced"}
        fallback = {"is_unbalance": True}
    elif model == "xgboost":
        if report.task == "binary":
            positive = report.counts[report.minority_class]
            params = {
                "scale_pos_weight": float((report.n_samples - positive) / positive)
            }
        else:
            params = {"sample_weight": "per-row weights from compute_class_weights"}
        fallback = {"sample_weight": "per-row weights"}
    elif model == "sklearn":
        params = {"class_weight": "balanced"}
        fallback = {"class_weight": "explicit dict in sorted label order"}
    else:
        params = {"loss": "cross_entropy", "weight": "class weights tensor"}
        fallback = {"loss": "focal", "gamma": 2.0}
    return Recommendation(
        name=_NAMES["reweight"],
        rationale=(
            "Reweighting changes the loss, not the data: each class contributes "
            "the same total gradient mass. CatBoost offers Balanced (full inverse "
            "frequency) and SqrtBalanced (softer); explicit weights give exact "
            "control and effective-number weights shrink the head classes."
        ),
        params={"primary": params, "fallback": fallback},
        priority=3,
    )


def _threshold_recommendation(report: ImbalanceReport) -> Recommendation:
    return Recommendation(
        name=_NAMES["threshold"],
        rationale=(
            "A 0.5 decision rule is biased towards the majority class. Moving the "
            "per-class multiplicative thresholds trades precision for recall and "
            "often recovers macro F1 without retraining."
        ),
        params={
            "function": "kalibrium.thresholds.optimize_class_thresholds",
            "metric": "f1_macro",
            "bounds": (0.5, 1.5),
            "n_trials": 200,
            "note": "tune on a held-out fold, never on test",
        },
        priority=4,
    )


def _resample_recommendation(
    report: ImbalanceReport, n_samples: int, has_text: bool
) -> Recommendation:
    if has_text:
        params: dict[str, Any] = {
            "primary": "random_oversample",
            "avoid": "smote (raw text has no metric space)",
            "helper": "kalibrium.imbalance.random_oversample",
        }
        rationale = "SMOTE needs numeric Euclidean features; with text, duplicate minority rows."
    elif n_samples < 5000:
        params = {
            "primary": "smote",
            "k": 5,
            "seed": 42,
            "helper": "kalibrium.imbalance.smote",
        }
        rationale = (
            "The table is small enough that synthesising minority rows adds "
            "information instead of noise."
        )
    else:
        params = {
            "primary": "random_undersample",
            "keep_ratio": 1.0,
            "seed": 42,
            "helper": "kalibrium.imbalance.random_undersample",
        }
        rationale = (
            "With many rows, dropping majority rows is cheaper than synthesising "
            "minority ones and keeps every original observation."
        )
    params["severity"] = report.severity
    return Recommendation(
        name=_NAMES["resample"],
        rationale=rationale
        + " Resample inside each CV fold only, never before splitting.",
        params=params,
        priority=5,
    )


def _ensemble_recommendation(report: ImbalanceReport) -> Recommendation:
    return Recommendation(
        name=_NAMES["ensemble"],
        rationale=(
            "Balanced bagging trains each estimator on a majority-undersampled "
            "bootstrap; averaging removes the variance that a single undersample "
            "introduces and needs no synthetic rows."
        ),
        params={
            "technique": "balanced bagging",
            "n_estimators": 10,
            "sampling": "undersample majority per estimator",
            "base_model": "any estimator with sample_weight support",
            "note": "Slower than reweighting; use when reweighting under-fits.",
        },
        priority=6,
    )


def _calibration_recommendation(report: ImbalanceReport) -> Recommendation:
    return Recommendation(
        name=_NAMES["calibration"],
        rationale=(
            "Class weights, resampling and threshold moving all change the "
            "predicted probabilities. Calibrate on a clean holdout before any "
            "downstream decision that consumes probabilities."
        ),
        params={
            "function": "kalibrium.calibration.TemperatureScaler",
            "alternatives": ["IsotonicCalibrator", "PlattScaler"],
            "fit_on": "held-out fold not used for weights or threshold search",
            "check": "kalibrium.calibration.calibration_report",
        },
        priority=7,
    )


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------
def compute_class_weights(
    y: Sequence[Any] | np.ndarray,
    method: str = "balanced",
    beta: float = 0.999,
) -> dict[Any, float]:
    """Per-class weights keyed by the original labels.

    Methods:
        ``balanced``: ``n / (K * count_c)`` (mean sample weight is exactly 1).
        ``sqrt_balanced``: square root of balanced, rescaled to mean 1.
        ``effective_number``: ``(1 - beta) / (1 - beta**count_c)`` rescaled to
            mean 1 (Cui et al., 2019).
        ``inverse_freq``: ``1 / count_c`` rescaled to mean 1.

    Args:
        y: Label vector.
        method: One of :data:`WEIGHT_METHODS`.
        beta: Effective-number hyper-parameter.

    Returns:
        Dict mapping each label to its positive weight.
    """
    if method not in WEIGHT_METHODS:
        raise ValueError(f"method must be one of {WEIGHT_METHODS}, got {method!r}")
    labels, counts = np.unique(np.asarray(y).ravel(), return_counts=True)
    if labels.size == 0:
        raise ValueError("y is empty")
    counts = counts.astype(float)
    n = counts.sum()
    k = float(labels.size)

    if method == "balanced":
        weights = n / (k * counts)
    elif method == "sqrt_balanced":
        weights = np.sqrt(n / (k * counts))
        weights = _rescale_to_mean_one(weights, counts)
    elif method == "effective_number":
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"beta must be in [0, 1), got {beta}")
        weights = (1.0 - beta) / (1.0 - np.power(beta, counts))
        weights = _rescale_to_mean_one(weights, counts)
    else:
        weights = 1.0 / counts
        weights = _rescale_to_mean_one(weights, counts)

    return {
        _python_scalar(label): float(weight)
        for label, weight in zip(labels, weights, strict=False)
    }


def sample_weights(
    y: Sequence[Any] | np.ndarray, class_weights: Mapping[Any, float]
) -> np.ndarray:
    """Expand per-class weights into one weight per row.

    Raises:
        KeyError: a label of ``y`` has no weight.
    """
    values = np.asarray(y).ravel()
    try:
        mapping = {
            _python_scalar(label): float(weight)
            for label, weight in class_weights.items()
        }
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid class_weights: {exc}") from exc
    missing = {_python_scalar(label) for label in np.unique(values)} - set(mapping)
    if missing:
        raise KeyError(f"no weight for labels: {sorted(map(str, missing))}")
    return np.asarray([mapping[_python_scalar(label)] for label in values], dtype=float)


def _rescale_to_mean_one(weights: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Scale weights so the weighted mean over rows equals one."""
    mean = float(np.sum(weights * counts) / counts.sum())
    if mean <= 0:
        raise ValueError("weights collapse to zero")
    return weights / mean


# ---------------------------------------------------------------------------
# resampling
# ---------------------------------------------------------------------------
def random_oversample(
    X: pl.DataFrame | np.ndarray,
    y: Sequence[Any] | np.ndarray,
    seed: int = 42,
) -> tuple[pl.DataFrame | np.ndarray, np.ndarray]:
    """Duplicate random minority rows up to the majority count."""
    return_as_frame = isinstance(X, pl.DataFrame)
    frame = _as_frame(X)
    labels = np.asarray(y).ravel()
    _check_lengths(frame, labels)
    rng = np.random.default_rng(seed)
    labels_unique, counts = np.unique(labels, return_counts=True)
    target = int(counts.max())
    picks = [np.arange(labels.size)]
    for label, count in zip(labels_unique, counts, strict=False):
        if count >= target:
            continue
        extra = rng.choice(
            np.where(labels == label)[0], size=target - count, replace=True
        )
        picks.append(extra)
    index = np.concatenate(picks)
    rng.shuffle(index)
    return _take(frame, index, return_as_frame), labels[index]


def random_undersample(
    X: pl.DataFrame | np.ndarray,
    y: Sequence[Any] | np.ndarray,
    seed: int = 42,
) -> tuple[pl.DataFrame | np.ndarray, np.ndarray]:
    """Drop random majority rows down to the minority count."""
    return_as_frame = isinstance(X, pl.DataFrame)
    frame = _as_frame(X)
    labels = np.asarray(y).ravel()
    _check_lengths(frame, labels)
    rng = np.random.default_rng(seed)
    _, counts = np.unique(labels, return_counts=True)
    target = int(counts.min())
    picks = []
    for label in np.unique(labels):
        index = np.where(labels == label)[0]
        picks.append(rng.choice(index, size=target, replace=False))
    index = np.concatenate(picks)
    rng.shuffle(index)
    return _take(frame, index, return_as_frame), labels[index]


def smote(
    X: pl.DataFrame | np.ndarray,
    y: Sequence[Any] | np.ndarray,
    k: int = 5,
    seed: int = 42,
) -> tuple[pl.DataFrame | np.ndarray, np.ndarray]:
    """Synthetic Minority Over-sampling Technique, numpy implementation.

    For each minority row the algorithm picks one of its ``k`` nearest
    same-class neighbours and creates ``x + u * (x_neighbour - x)`` with
    ``u ~ U(0, 1)``.  Features are standardised only to compute distances; the
    synthetic rows are returned in the original units.

    Args:
        X: Numeric feature matrix (no NaN, no text).
        y: Label vector.
        k: Neighbours per minority row (clamped to ``count - 1``).
        seed: RNG seed.

    Raises:
        TypeError: non-numeric or non-finite features.
        ValueError: fewer than two rows in a minority class.
    """
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    return_as_frame = isinstance(X, pl.DataFrame)
    frame = _as_frame(X)
    labels = np.asarray(y).ravel()
    _check_lengths(frame, labels)
    values = frame.to_numpy()
    if values.dtype.kind not in "iuf":
        raise TypeError("SMOTE needs a numeric feature matrix")
    if not np.isfinite(values).all():
        raise ValueError("SMOTE needs finite features; impute NaN first")

    rng = np.random.default_rng(seed)
    unique, counts = np.unique(labels, return_counts=True)
    target = int(counts.max())
    scaled = StandardScaler().fit_transform(values)
    synthetic: list[np.ndarray] = []
    synthetic_labels: list[Any] = []

    for label, count in zip(unique, counts, strict=False):
        if count >= target:
            continue
        if count < 2:
            raise ValueError(
                f"class {label!r} has a single row; SMOTE cannot interpolate"
            )
        members = np.where(labels == label)[0]
        neighbours = NearestNeighbors(n_neighbors=min(k + 1, count)).fit(
            scaled[members]
        )
        _, indices = neighbours.kneighbors(scaled[members])
        needed = target - count
        base = rng.integers(0, count, size=needed)
        choices = indices[base, rng.integers(1, indices.shape[1], size=needed)]
        gap = rng.random((needed, 1))
        synthetic.append(
            values[members[base]]
            + gap * (values[members[choices]] - values[members[base]])
        )
        synthetic_labels.extend([label] * needed)

    if not synthetic:
        index = np.arange(labels.size)
        return _take(frame, index, return_as_frame), labels.copy()

    extra = np.vstack(synthetic)
    extra_labels = np.asarray(synthetic_labels)
    if return_as_frame:
        extra_frame = pl.DataFrame(extra, schema=frame.columns)
        combined: pl.DataFrame | np.ndarray = pl.concat(
            [frame, extra_frame], how="vertical_relaxed"
        )
    else:
        combined = np.vstack([values, extra])
    combined_labels = np.concatenate([labels, extra_labels])
    index = np.arange(combined_labels.size)
    rng.shuffle(index)
    if return_as_frame:
        result = combined[index]
    else:
        result = np.asarray(combined)[index]
    return result, combined_labels[index]


# ---------------------------------------------------------------------------
# model parameters and prior shift
# ---------------------------------------------------------------------------
def model_imbalance_params(
    strategy: str, model: str, y: Sequence[Any] | np.ndarray
) -> dict[str, Any]:
    """Translate a strategy name into model-family parameters.

    Strategies:
        ``none``: empty dict.
        ``auto_balanced``: CatBoost ``auto_class_weights="Balanced"``,
            LightGBM/sklearn ``class_weight="balanced"``, XGBoost binary
            ``scale_pos_weight``, XGBoost multiclass ``sample_weight``.
        ``sqrt_balanced``: CatBoost ``auto_class_weights="SqrtBalanced"``,
            explicit square-root weights elsewhere.
        ``class_weights`` / ``inverse_freq`` / ``effective_number``: explicit
            per-class weights (dict for LightGBM/sklearn, list for CatBoost and
            torch, per-row ``sample_weight`` for XGBoost multiclass).
        ``is_unbalance``: LightGBM flag only.
        ``scale_pos_weight``: XGBoost/LightGBM binary ratio.
        ``focal_loss``: torch and LightGBM configuration.
        ``sample_weight``: per-row weights for any family.

    Args:
        strategy: Strategy name (case and dash insensitive).
        model: One of :data:`MODEL_FAMILIES`.
        y: Label vector.

    Returns:
        Dict of constructor or ``fit`` parameters.
    """
    family = model.lower()
    if family not in MODEL_FAMILIES:
        raise ValueError(f"model must be one of {MODEL_FAMILIES}, got {model!r}")
    name = strategy.lower().replace("-", "_").replace(" ", "_")
    labels = np.unique(np.asarray(y).ravel())
    binary = labels.size == 2
    counts = {label: int((np.asarray(y).ravel() == label).sum()) for label in labels}
    ordered = [_python_scalar(label) for label in labels]

    if name in ("none", "off"):
        return {}

    if name == "sample_weight":
        return {
            "sample_weight": sample_weights(y, compute_class_weights(y, "balanced"))
        }

    if name == "auto_balanced":
        if family == "catboost":
            return {"auto_class_weights": "Balanced"}
        if family in ("lightgbm", "sklearn"):
            return {"class_weight": "balanced"}
        if family == "xgboost":
            if binary:
                negative, positive = sorted(counts.values())
                return {"scale_pos_weight": float(negative / positive)}
            return {
                "sample_weight": sample_weights(y, compute_class_weights(y, "balanced"))
            }
        return {
            "loss": "cross_entropy",
            "class_weights": [
                compute_class_weights(y, "balanced")[label] for label in ordered
            ],
        }

    if name in ("sqrt_balanced", "auto_sqrt_balanced"):
        weights = compute_class_weights(y, "sqrt_balanced")
        if family == "catboost" and name == "auto_sqrt_balanced":
            return {"auto_class_weights": "SqrtBalanced"}
        return _explicit_params(family, y, weights, ordered)

    if name == "is_unbalance":
        if family != "lightgbm":
            raise ValueError("is_unbalance is a LightGBM option")
        return {"is_unbalance": True}

    if name == "scale_pos_weight":
        if not binary:
            raise ValueError("scale_pos_weight needs a binary target")
        if family not in ("xgboost", "lightgbm"):
            raise ValueError("scale_pos_weight is an XGBoost/LightGBM option")
        negative, positive = sorted(counts.values())
        return {"scale_pos_weight": float(negative / positive)}

    if name == "focal_loss":
        if family == "torch":
            return {
                "loss": "focal",
                "gamma": 2.0,
                "alpha": "class weights tensor",
            }
        if family == "lightgbm":
            return {
                "objective": "binary" if binary else "multiclass",
                "focal_gamma": 2.0,
            }
        if family == "xgboost":
            return {
                "objective": "binary:logistic" if binary else "multi:softprob",
                "focal_gamma": 2.0,
            }
        raise ValueError(f"focal_loss is not wired for {family}")

    method = "balanced" if name in ("class_weights", "auto_class_weights") else name
    if method not in WEIGHT_METHODS:
        raise ValueError(f"unknown strategy {strategy!r}")
    return _explicit_params(family, y, compute_class_weights(y, method), ordered)


def _explicit_params(
    family: str,
    y: Sequence[Any] | np.ndarray,
    weights: Mapping[Any, float],
    ordered: list[Any],
) -> dict[str, Any]:
    """Shape explicit per-class weights for one model family."""
    if family == "catboost":
        return {"class_weights": [float(weights[label]) for label in ordered]}
    if family == "lightgbm":
        return {"class_weight": {label: float(weights[label]) for label in ordered}}
    if family == "sklearn":
        return {"class_weight": {label: float(weights[label]) for label in ordered}}
    if family == "xgboost":
        return {"sample_weight": sample_weights(y, weights)}
    return {
        "loss": "cross_entropy",
        "class_weights": [float(weights[label]) for label in ordered],
    }


def prior_shift_correction(
    proba: Sequence[float] | np.ndarray,
    train_priors: Sequence[float],
    target_priors: Sequence[float],
) -> np.ndarray:
    """Re-weight probabilities for deployment priors (Saerens et al., 2002).

    The adjustment multiplies each class probability by
    ``target_prior / train_prior`` and renormalises.  For a 1-D binary input the
    value is read as ``P(class 1)`` and the same rule is applied in odds space.

    Args:
        proba: ``(n,)`` binary probabilities or ``(n, K)`` class probabilities.
        train_priors: Class priors seen during training.  Renormalised if needed.
        target_priors: Priors expected at deployment.

    Returns:
        Corrected probabilities with the same shape as ``proba``.
    """
    p = np.asarray(proba, dtype=float)
    train = _normalise_priors(train_priors)
    target = _normalise_priors(target_priors)
    if train.size != target.size:
        raise ValueError("train_priors and target_priors must have the same length")
    eps = 1e-12
    ratio = np.clip(target, eps, None) / np.clip(train, eps, None)

    if p.ndim == 2:
        if p.shape[1] != train.size:
            raise ValueError(
                f"proba has {p.shape[1]} columns, priors have {train.size}"
            )
        adjusted = p * ratio
        total = adjusted.sum(axis=1, keepdims=True)
        return np.divide(
            adjusted,
            total,
            out=np.full_like(adjusted, 1.0 / train.size),
            where=total > 0,
        )

    if p.ndim == 1:
        if train.size != 2:
            raise ValueError("1-D proba needs exactly two priors")
        clipped = np.clip(p, eps, 1.0 - eps)
        odds = clipped / (1.0 - clipped) * (ratio[1] / ratio[0])
        return odds / (1.0 + odds)

    raise ValueError(f"proba must be 1-D or 2-D, got shape {p.shape}")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _normalise_priors(priors: Sequence[float]) -> np.ndarray:
    values = np.asarray(priors, dtype=float).ravel()
    if values.size == 0:
        raise ValueError("priors are empty")
    if np.any(values < 0):
        raise ValueError("priors must be non-negative")
    total = float(values.sum())
    if total <= 0:
        raise ValueError("priors must sum to a positive value")
    return values / total


def _as_frame(X: pl.DataFrame | np.ndarray) -> pl.DataFrame:
    if isinstance(X, pl.DataFrame):
        return X
    values = np.asarray(X)
    if values.ndim != 2:
        raise ValueError("X must be a 2-D array or DataFrame")
    return pl.DataFrame(values)


def _take(
    frame: pl.DataFrame, index: np.ndarray, return_as_frame: bool
) -> pl.DataFrame | np.ndarray:
    if return_as_frame:
        return frame[index]
    return frame.to_numpy()[index]


def _check_lengths(frame: pl.DataFrame, labels: np.ndarray) -> None:
    if frame.height != labels.size:
        raise ValueError(f"X has {frame.height} rows but y has {labels.size}")


def _label_key(label: Any) -> str:
    return str(_python_scalar(label))


def _python_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _looks_numeric(label: str) -> bool:
    try:
        float(label)
    except (TypeError, ValueError):
        return False
    return True
