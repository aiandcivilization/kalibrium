"""Probabilistic forecasting: quantile models, QRA, CRPS, PIT and coverage.

The module covers two families of uncertainty:

* **Regression quantiles** — parameter builders for CatBoost/LightGBM/XGBoost,
  crossing repair, Quantile Regression Averaging (the predico ``09_solar_qra``
  meta-model), the pinball/CRPS/Winkler/PIT metrics and coverage tables.
* **Classification probabilities** — entropy, margin, top-k confidence and a
  one-row-per-observation predictive summary.

Conventions:
    ``q_preds`` is ``(n,)`` for a single quantile or ``(n, n_quantiles)`` with
    the columns in the same order as ``quantiles``.  Quantile levels are
    strictly increasing inside ``(0, 1)``.

CRPS from a quantile grid is the trapezoidal integral of twice the pinball
loss, renormalised over the levels actually provided.  With three levels
(q10/q50/q90) it is an approximation, not the exact CRPS.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl
from ml_tool.metrics import pinball_loss, winkler_score

DEFAULT_QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)


# ---------------------------------------------------------------------------
# model parameters
# ---------------------------------------------------------------------------
def catboost_quantile_params(
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    iterations: int = 2000,
    learning_rate: float = 0.05,
) -> dict[str, Any]:
    """CatBoost ``MultiQuantile`` parameters (one model, all levels).

    ``loss_function`` and ``eval_metric`` both use the
    ``MultiQuantile:alpha=q1,q2,...`` string; predictions come back as one
    column per quantile in the given order.
    """
    levels = _validate_quantiles(quantiles)
    spec = "MultiQuantile:alpha=" + ",".join(_fmt_level(level) for level in levels)
    return {
        "loss_function": spec,
        "eval_metric": spec,
        "iterations": int(iterations),
        "learning_rate": float(learning_rate),
        "verbose": False,
    }


def lightgbm_quantile_params(
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    learning_rate: float = 0.05,
) -> dict[str, Any]:
    """LightGBM quantile parameters (one model per level, horizon list)."""
    levels = _validate_quantiles(quantiles)
    return {
        "objective": "quantile",
        "alpha": [float(level) for level in levels],
        "metric": "quantile",
        "learning_rate": float(learning_rate),
        "verbose": -1,
    }


def xgboost_quantile_params(
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    learning_rate: float = 0.05,
) -> dict[str, Any]:
    """XGBoost quantile parameters (one model per level)."""
    levels = _validate_quantiles(quantiles)
    return {
        "objective": "reg:quantileerror",
        "quantile_alpha": [float(level) for level in levels],
        "learning_rate": float(learning_rate),
        "tree_method": "hist",
    }


# ---------------------------------------------------------------------------
# crossing repair
# ---------------------------------------------------------------------------
def fix_quantile_crossing(q_preds: Any, method: str = "sort") -> np.ndarray:
    """Enforce non-decreasing predictions across quantile levels.

    Args:
        q_preds: ``(n,)`` or ``(n, q)`` quantile predictions.
        method: ``"sort"`` sorts the levels of each row; ``"isotonic"`` applies
            pool-adjacent-violators so the result is the closest monotone
            sequence in least squares.

    Returns:
        Array with the same shape, monotone along the last axis.

    Raises:
        ValueError: unknown method or non-2-D input.
    """
    matrix = np.asarray(q_preds, dtype=float)
    if matrix.ndim == 1:
        return matrix.copy()
    if matrix.ndim != 2:
        raise ValueError(f"q_preds must be 1-D or 2-D, got shape {matrix.shape}")
    if method == "sort":
        return np.sort(matrix, axis=1)
    if method == "isotonic":
        return np.vstack([_pava_increasing(row) for row in matrix])
    raise ValueError(f"method must be 'sort' or 'isotonic', got {method!r}")


def _pava_increasing(values: np.ndarray) -> np.ndarray:
    """Pool adjacent violators for a non-decreasing isotonic fit."""
    blocks: list[list[float]] = []
    for value in np.asarray(values, dtype=float):
        blocks.append([float(value), 1.0])
        while len(blocks) >= 2 and blocks[-2][0] > blocks[-1][0]:
            right = blocks.pop()
            left = blocks.pop()
            weight = left[1] + right[1]
            merged = (left[0] * left[1] + right[0] * right[1]) / weight
            blocks.append([merged, weight])
    output: list[float] = []
    for mean, weight in blocks:
        output.extend([mean] * round(weight))
    return np.asarray(output, dtype=float)


# ---------------------------------------------------------------------------
# Quantile Regression Averaging
# ---------------------------------------------------------------------------
class QuantileRegressionAveraging:
    """QRA meta-model: linearly combine member quantiles per target level.

    From the predico ``09_solar_qra`` experiment: base models produce OOF
    quantile predictions, and one :class:`sklearn.linear_model.QuantileRegressor`
    per level learns the averaging weights on those OOF predictions.  L1
    regularisation (``alpha``) also selects members.

    Args:
        quantiles: Target levels, strictly increasing.
        alpha: L1 penalty of ``QuantileRegressor`` (0 disables).
        solver: ``"highs"`` from scikit-learn; a scipy LP fallback runs if the
            solver is unavailable.
        fix_crossing: ``"sort"``, ``"isotonic"`` or ``None`` applied to
            predictions.

    Example:
        >>> qra = QuantileRegressionAveraging([0.1, 0.5, 0.9])
        >>> qra.fit({"model_a": preds_a, "model_b": preds_b}, y)
        >>> qra.predict({"model_a": preds_a_test, "model_b": preds_b_test}).shape
        (n, 3)
    """

    def __init__(
        self,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        alpha: float = 0.05,
        solver: str = "highs",
        fix_crossing: str | None = "sort",
    ) -> None:
        self.quantiles = _validate_quantiles(quantiles)
        self.alpha = float(alpha)
        if self.alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.solver = str(solver)
        if fix_crossing not in (None, "sort", "isotonic"):
            raise ValueError("fix_crossing must be None, 'sort' or 'isotonic'")
        self.fix_crossing = fix_crossing
        self.models_: dict[float, Any] = {}
        self.coef_: dict[float, np.ndarray] = {}
        self.intercept_: dict[float, float] = {}
        self.feature_names_: list[str] = []
        self.n_members_: int = 0
        self.n_quantiles_: int = len(self.quantiles)
        self.n_features_in_: int = 0

    def fit(
        self,
        member_preds: Mapping[str, Any] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        quantiles: Sequence[float] | None = None,
    ) -> QuantileRegressionAveraging:
        """Learn one quantile regressor per target level.

        Args:
            member_preds: Mapping ``name -> (n,) or (n, q)`` or a 3-D array
                ``(n, members, q)``.
            y: Observed target.
            quantiles: Optional override of the constructor levels; it sets the
                expected number of columns per member.

        Returns:
            ``self``.
        """
        if quantiles is not None:
            self.quantiles = _validate_quantiles(quantiles)
            self.n_quantiles_ = len(self.quantiles)
        matrix, names = _member_matrix(member_preds, self.n_quantiles_)
        target = np.asarray(y, dtype=float).ravel()
        if target.size != matrix.shape[0]:
            raise ValueError(
                f"member_preds has {matrix.shape[0]} rows but y has {target.size}"
            )
        if not np.isfinite(matrix).all() or not np.isfinite(target).all():
            raise ValueError("member_preds and y must be finite")

        self.feature_names_ = names
        self.n_features_in_ = matrix.shape[1]
        self.n_members_ = matrix.shape[1] // self.n_quantiles_
        self.models_ = {}
        self.coef_ = {}
        self.intercept_ = {}
        for index, level in enumerate(self.quantiles):
            columns = slice(index * self.n_members_, (index + 1) * self.n_members_)
            design = matrix[:, columns]
            try:
                from sklearn.linear_model import QuantileRegressor

                model: Any = QuantileRegressor(
                    quantile=float(level), alpha=self.alpha, solver=self.solver
                )
                model.fit(design, target)
                coef = np.asarray(model.coef_, dtype=float)
                intercept = float(model.intercept_)
            except Exception:  # solver or scipy missing: fall back to our LP
                coef, intercept = _quantile_lp(design, target, float(level))
                model = None
            self.models_[float(level)] = model
            self.coef_[float(level)] = coef
            self.intercept_[float(level)] = intercept
        return self

    def predict(self, member_preds: Mapping[str, Any] | np.ndarray) -> np.ndarray:
        """Predict every quantile for new member predictions."""
        if not self.coef_:
            raise RuntimeError("call fit before predict")
        matrix, names = _member_matrix(member_preds, self.n_quantiles_)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError(
                f"expected {self.n_features_in_} member features, got {matrix.shape[1]}"
            )
        if names != self.feature_names_:
            raise ValueError(
                "member_preds layout changed since fit; pass the same members in "
                f"the same order (fit: {self.feature_names_}, predict: {names})"
            )
        predictions = np.column_stack(
            [
                matrix[:, index * self.n_members_ : (index + 1) * self.n_members_]
                @ self.coef_[level]
                + self.intercept_[level]
                for index, level in enumerate(self.quantiles)
            ]
        )
        if self.fix_crossing:
            predictions = fix_quantile_crossing(predictions, self.fix_crossing)
        return predictions

    def coef_frame(self) -> pl.DataFrame:
        """One row per member and target level."""
        if not self.coef_:
            raise RuntimeError("call fit first")
        rows = []
        for index, level in enumerate(self.quantiles):
            block = self.feature_names_[
                index * self.n_members_ : (index + 1) * self.n_members_
            ]
            for name, weight in zip(block, self.coef_[level], strict=False):
                rows.append(
                    {"quantile": level, "feature": name, "weight": float(weight)}
                )
        return pl.DataFrame(rows)


def _member_matrix(
    member_preds: Mapping[str, Any] | np.ndarray, n_quantiles: int
) -> tuple[np.ndarray, list[str]]:
    """Flatten member predictions to ``(n, members * n_quantiles)``.

    Columns are grouped by target quantile first: ``[m1_q0, m2_q0, m1_q1,
    m2_q1, ...]``.  Each quantile regressor therefore reads one contiguous
    block, one column per member.
    """
    members: list[tuple[str, np.ndarray]] = []
    n_rows: int | None = None

    def add(name: str, values: Any) -> None:
        nonlocal n_rows
        array = np.asarray(values, dtype=float)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        if array.ndim != 2:
            raise ValueError(f"member {name!r} must be 1-D or 2-D")
        if array.shape[1] != n_quantiles:
            raise ValueError(
                f"member {name!r} has {array.shape[1]} columns, expected {n_quantiles}"
            )
        if n_rows is None:
            n_rows = array.shape[0]
        elif array.shape[0] != n_rows:
            raise ValueError("all members must have the same number of rows")
        members.append((name, array))

    if isinstance(member_preds, Mapping):
        for name, values in member_preds.items():
            add(str(name), values)
    else:
        array = np.asarray(member_preds, dtype=float)
        if array.ndim == 3:
            for index in range(array.shape[1]):
                add(f"member{index}", array[:, index, :])
        elif array.ndim == 2 and n_quantiles == 1:
            for index in range(array.shape[1]):
                add(f"member{index}", array[:, index])
        else:
            raise ValueError(
                "array member_preds must be 3-D (n, members, quantiles), or 2-D "
                "with a single quantile; use a mapping otherwise"
            )
    if not members:
        raise ValueError("member_preds is empty")

    columns: list[np.ndarray] = []
    names: list[str] = []
    for quantile_index in range(n_quantiles):
        for name, array in members:
            columns.append(array[:, quantile_index])
            names.append(f"{name}_q{quantile_index}")
    return np.column_stack(columns), names


def _quantile_lp(
    design: np.ndarray, target: np.ndarray, level: float
) -> tuple[np.ndarray, float]:
    """Pinball-loss LP fallback used when scikit-learn cannot solve.

    Purpose: fit an intercept alongside the member weights so the fallback has
    the same affine model as sklearn's QuantileRegressor.
    Logic: append a column of ones to the design, solve the pinball LP, then
    split the full coefficient vector into member weights and intercept.

    Args:
        design: Row-major member prediction matrix without an intercept column.
        target: Observed target vector.
        level: Quantile level in (0, 1).

    Returns:
        ``(coef, intercept)`` matching the sklearn fit contract.
    """
    from scipy.optimize import linprog

    n_rows, n_features = design.shape
    full_design = np.hstack([design, np.ones((n_rows, 1), dtype=float)])
    identity = np.eye(n_rows)
    equality = np.hstack([full_design, identity, -identity])
    n_params = n_features + 1
    cost = np.concatenate(
        [np.zeros(n_params), level * np.ones(n_rows), (1.0 - level) * np.ones(n_rows)]
    )
    bounds = [(None, None)] * n_params + [(0.0, None)] * (2 * n_rows)
    result = linprog(
        cost,
        A_eq=equality,
        b_eq=target,
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"quantile LP failed: {result.message}")
    full_coef = np.asarray(result.x[:n_params], dtype=float)
    return full_coef[:n_features], float(full_coef[-1])


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def crps_from_quantiles(
    y: Sequence[float] | np.ndarray,
    q_preds: Any,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> float:
    """Approximate CRPS from a quantile grid.

    ``CRPS = 2 * integral_0^1 QL(q) dq``; the integral is a trapezoidal sum over
    the provided levels, renormalised so the weights sum to one.
    """
    matrix = _as_quantile_matrix(q_preds, quantiles)
    target = _as_target(y, matrix.shape[0])
    levels = _validate_quantiles(quantiles)
    losses = np.asarray(
        [
            pinball_loss(target, matrix[:, index], level)
            for index, level in enumerate(levels)
        ]
    )
    weights = _trapezoid_weights(levels)
    return float(2.0 * np.sum(weights * losses))


def pinball_by_quantile(
    y: Sequence[float] | np.ndarray,
    q_preds: Any,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> pl.DataFrame:
    """Pinball loss, observed coverage and bias per quantile level."""
    matrix = _as_quantile_matrix(q_preds, quantiles)
    target = _as_target(y, matrix.shape[0])
    levels = _validate_quantiles(quantiles)
    rows = []
    for index, level in enumerate(levels):
        predictions = matrix[:, index]
        rows.append(
            {
                "quantile": float(level),
                "pinball": float(pinball_loss(target, predictions, level)),
                "mean_prediction": float(np.mean(predictions)),
                "observed_coverage": float(np.mean(target <= predictions)),
                "bias": float(np.mean(predictions) - np.mean(target)),
            }
        )
    return pl.DataFrame(rows)


def interval_score(
    y: Sequence[float] | np.ndarray,
    lo: Sequence[float] | np.ndarray,
    hi: Sequence[float] | np.ndarray,
    alpha: float = 0.2,
) -> float:
    """Mean Winkler interval score (width plus outside penalties)."""
    return float(winkler_score(y, lo, hi, alpha))


def pit_values(
    y: Sequence[float] | np.ndarray,
    q_preds: Any,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> np.ndarray:
    """Probability integral transform from the predicted quantile function.

    The predicted CDF is the piecewise-linear interpolation of
    ``(predicted value -> nominal level)``.  Crossing rows are sorted first.
    """
    matrix = fix_quantile_crossing(_as_quantile_matrix(q_preds, quantiles), "sort")
    target = _as_target(y, matrix.shape[0])
    levels = _validate_quantiles(quantiles)
    if levels.size < 2:
        raise ValueError("pit_values needs at least two quantile levels")
    return np.asarray(
        [
            float(np.interp(value, row, levels, left=0.0, right=1.0))
            for value, row in zip(target, matrix, strict=False)
        ]
    )


def quantile_reliability(
    y: Sequence[float] | np.ndarray,
    q_preds: Any,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> pl.DataFrame:
    """Nominal level versus empirical ``P(y <= q_pred)``."""
    matrix = _as_quantile_matrix(q_preds, quantiles)
    target = _as_target(y, matrix.shape[0])
    levels = _validate_quantiles(quantiles)
    observed = [
        float(np.mean(target <= matrix[:, index])) for index in range(levels.size)
    ]
    return pl.DataFrame(
        {
            "nominal": levels,
            "observed": observed,
            "deviation": np.asarray(observed) - levels,
        }
    )


def coverage_by_group(
    y: Sequence[float] | np.ndarray,
    lo: Sequence[float] | np.ndarray,
    hi: Sequence[float] | np.ndarray,
    groups: Sequence[Any] | np.ndarray,
) -> pl.DataFrame:
    """Empirical coverage and width of ``[lo, hi]`` per group.

    Returns:
        DataFrame with ``group``, ``n``, ``coverage``, ``mean_width`` and
        ``missed``, sorted by group.
    """
    low = np.asarray(lo, dtype=float).ravel()
    high = np.asarray(hi, dtype=float).ravel()
    target = np.asarray(y, dtype=float).ravel()
    keys = np.asarray(groups).ravel()
    if not (low.size == high.size == target.size == keys.size):
        raise ValueError("y, lo, hi and groups must have the same length")
    frame = pl.DataFrame(
        {
            "group": keys,
            "covered": (target >= low) & (target <= high),
            "width": high - low,
        }
    )
    return (
        frame.group_by("group")
        .agg(
            pl.len().cast(pl.Int64).alias("n"),
            pl.col("covered").cast(pl.Float64).mean().alias("coverage"),
            pl.col("width").mean().alias("mean_width"),
            (~pl.col("covered")).cast(pl.Int64).sum().alias("missed"),
        )
        .sort("group", nulls_last=True)
    )


def grouped_quantile_metrics(
    frame: pl.DataFrame,
    y_col: str,
    q_cols: Sequence[str],
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    group_col: str | Sequence[str] = (),
    alpha: float = 0.2,
) -> pl.DataFrame:
    """Per-group quantile forecast diagnostics for time-series slices.

    Purpose: expose Winkler, coverage, interval width, pinball and CRPS by
    day, hour, lead time or regime without duplicating metric formulas in labs.
    Logic: group the frame, then score each group with the same interval-score
    and quantile-loss primitives used by the scalar report.

    Args:
        frame: Polars DataFrame containing target, quantile predictions and
            grouping columns.
        y_col: Observed target column.
        q_cols: Quantile prediction columns in increasing level order.
        quantiles: Levels matching ``q_cols``.
        group_col: One grouping column or a sequence of grouping columns; an
            empty sequence scores the whole frame as one group.
        alpha: Miscoverage level for the central Winkler interval.

    Returns:
        Polars DataFrame with group columns, ``n``, ``winkler``,
        ``coverage``, ``mean_width``, ``pinball_mean`` and ``crps``.
    """
    if not isinstance(frame, pl.DataFrame):
        raise TypeError("grouped_quantile_metrics requires a polars DataFrame")
    levels = _validate_quantiles(quantiles)
    if len(q_cols) != levels.size:
        raise ValueError("q_cols and quantiles must have the same length")
    required = [y_col, *q_cols]
    group_cols = (
        [group_col] if isinstance(group_col, str) and group_col else list(group_col)
    )
    required.extend(group_cols)
    missing = sorted(name for name in required if name not in frame.columns)
    if missing:
        raise ValueError(f"missing column(s) in frame: {missing}")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    lower_level = alpha / 2.0
    upper_level = 1.0 - alpha / 2.0
    lower_idx = int(np.argmin(np.abs(levels - lower_level)))
    upper_idx = int(np.argmin(np.abs(levels - upper_level)))
    if not np.isclose(levels[lower_idx], lower_level) or not np.isclose(
        levels[upper_idx], upper_level
    ):
        raise ValueError(
            "quantiles must include the central interval bounds "
            f"({lower_level:g}, {upper_level:g}) for alpha={alpha:g}"
        )

    def score(part: pl.DataFrame) -> dict[str, Any]:
        observed = part[y_col].cast(pl.Float64).to_numpy()
        matrix = part.select(list(q_cols)).to_numpy().astype(float)
        low = matrix[:, lower_idx]
        high = matrix[:, upper_idx]
        covered = (observed >= low) & (observed <= high)
        pinball = float(
            np.mean(
                [
                    pinball_loss(observed, matrix[:, index], float(level))
                    for index, level in enumerate(levels)
                ]
            )
        )
        return {
            "n": int(part.height),
            "winkler": float(interval_score(observed, low, high, alpha)),
            "coverage": float(np.mean(covered)) if observed.size else float("nan"),
            "mean_width": float(np.mean(high - low)) if observed.size else float("nan"),
            "pinball_mean": pinball,
            "crps": float(crps_from_quantiles(observed, matrix, levels)),
        }

    if not group_cols:
        return pl.DataFrame([score(frame)])
    rows: list[dict[str, Any]] = []
    for part in frame.partition_by(group_cols, maintain_order=True, as_dict=False):
        row: dict[str, Any] = {name: part[name][0] for name in group_cols}
        row.update(score(part))
        rows.append(row)
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows).sort(group_cols, nulls_last=True)


def quantile_metrics_report(
    y: Sequence[float] | np.ndarray,
    q_preds: Any,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> dict[str, Any]:
    """One dictionary with every quantile-forecast diagnostic.

    Keys: ``n``, ``quantiles``, ``pinball_mean``, ``pinball``, ``coverage``,
    ``crps``, ``crossing_rate``, ``interval_80``, ``interval_90`` (each with
    ``coverage``, ``mean_width``, ``winkler`` or ``None``) and ``pit``
    (``mean``, ``ks_stat``, ``ks_pvalue``, ``tail_mass``).

    Note: the PIT KS statistic is distorted for coarse quantile grids fewer
    than five levels because ``pit_values`` linearly interpolates between
    the supplied quantiles. Prefer grouped calibration diagnostics there.
    """
    matrix = _as_quantile_matrix(q_preds, quantiles)
    target = _as_target(y, matrix.shape[0])
    levels = _validate_quantiles(quantiles)
    pinball = pinball_by_quantile(target, matrix, levels)
    reliability = quantile_reliability(target, matrix, levels)

    crossing_rate = 0.0
    if matrix.shape[1] > 1:
        crossing_rate = float(np.mean(np.diff(matrix, axis=1) < 0))

    pit = pit_values(target, matrix, levels)
    from scipy.stats import kstest

    ks = kstest(pit, "uniform")
    report: dict[str, Any] = {
        "n": int(target.size),
        "quantiles": [float(level) for level in levels],
        "pinball_mean": float(pinball["pinball"].mean()),
        "pinball": {
            _level_key(level): float(value)
            for level, value in zip(levels, pinball["pinball"], strict=False)
        },
        "coverage": {
            _level_key(level): float(value)
            for level, value in zip(levels, reliability["observed"], strict=False)
        },
        "crps": float(crps_from_quantiles(target, matrix, levels)),
        "crossing_rate": crossing_rate,
        "pit": {
            "mean": float(np.mean(pit)),
            "ks_stat": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "tail_mass": float(np.mean((pit < 0.05) | (pit > 0.95))),
        },
        "interval_80": _interval_block(matrix, levels, target, 0.8),
        "interval_90": _interval_block(matrix, levels, target, 0.9),
    }
    return report


# ---------------------------------------------------------------------------
# classification probabilities
# ---------------------------------------------------------------------------
def entropy(proba: Any, normalize: bool = False) -> np.ndarray:
    """Shannon entropy of each row (nats), optionally divided by ``log K``."""
    matrix = _as_probabilities(proba)
    clipped = np.clip(matrix, 1e-300, 1.0)
    values = -np.sum(clipped * np.log(clipped), axis=1)
    if normalize and matrix.shape[1] > 1:
        values = values / np.log(matrix.shape[1])
    return values


def margin(proba: Any) -> np.ndarray:
    """Difference between the top-1 and top-2 probabilities."""
    matrix = _as_probabilities(proba)
    if matrix.shape[1] < 2:
        return np.ones(matrix.shape[0])
    top2 = -np.sort(-matrix, axis=1)[:, :2]
    return top2[:, 0] - top2[:, 1]


def top_k_confidence(proba: Any, k: int = 2) -> np.ndarray:
    """Sum of the ``k`` largest class probabilities."""
    matrix = _as_probabilities(proba)
    if k < 1:
        raise ValueError("k must be >= 1")
    k = min(int(k), matrix.shape[1])
    return np.sort(matrix, axis=1)[:, -k:].sum(axis=1)


def predictive_summary(
    proba: Any, classes: Sequence[Any] | None = None
) -> pl.DataFrame:
    """One row per observation: predicted class, confidence, margin, entropy."""
    matrix = _as_probabilities(proba)
    labels = (
        [str(label) for label in classes]
        if classes is not None
        else [str(index) for index in range(matrix.shape[1])]
    )
    if len(labels) != matrix.shape[1]:
        raise ValueError("classes length must match the probability columns")
    order = np.argsort(-matrix, axis=1)
    top = order[:, 0]
    second = order[:, 1] if matrix.shape[1] > 1 else order[:, 0]
    return pl.DataFrame(
        {
            "predicted_class": [labels[index] for index in top],
            "confidence": matrix[np.arange(matrix.shape[0]), top],
            "second_class": [labels[index] for index in second],
            "second_probability": matrix[np.arange(matrix.shape[0]), second],
            "margin": margin(matrix),
            "entropy": entropy(matrix, normalize=True),
            "top2_confidence": top_k_confidence(matrix, 2),
        }
    )


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------
def _validate_quantiles(quantiles: Sequence[float]) -> np.ndarray:
    levels = np.asarray(list(quantiles), dtype=float).ravel()
    if levels.size == 0:
        raise ValueError("quantiles is empty")
    if np.any(levels <= 0.0) or np.any(levels >= 1.0):
        raise ValueError("quantiles must lie strictly inside (0, 1)")
    if np.any(np.diff(levels) <= 0):
        raise ValueError("quantiles must be strictly increasing")
    return levels


def _as_quantile_matrix(q_preds: Any, quantiles: Sequence[float]) -> np.ndarray:
    levels = _validate_quantiles(quantiles)
    matrix = np.asarray(q_preds, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError(f"q_preds must be 1-D or 2-D, got shape {matrix.shape}")
    if matrix.shape[1] != levels.size:
        raise ValueError(
            f"q_preds has {matrix.shape[1]} columns but {levels.size} quantiles"
        )
    if matrix.shape[0] == 0:
        raise ValueError("q_preds is empty")
    return matrix


def _as_target(y: Sequence[float] | np.ndarray, expected: int) -> np.ndarray:
    target = np.asarray(y, dtype=float).ravel()
    if target.size != expected:
        raise ValueError(f"y has {target.size} rows but q_preds has {expected}")
    if not np.isfinite(target).all():
        raise ValueError("y contains non-finite values")
    return target


def _trapezoid_weights(levels: np.ndarray) -> np.ndarray:
    """Trapezoidal quadrature weights normalised to sum to one."""
    if levels.size == 1:
        return np.ones(1)
    weights = np.empty(levels.size, dtype=float)
    weights[0] = (levels[1] - levels[0]) / 2.0
    weights[-1] = (levels[-1] - levels[-2]) / 2.0
    if levels.size > 2:
        weights[1:-1] = (levels[2:] - levels[:-2]) / 2.0
    total = float(weights.sum())
    return weights / total if total > 0 else np.full(levels.size, 1.0 / levels.size)


def _interval_block(
    matrix: np.ndarray, levels: np.ndarray, target: np.ndarray, nominal: float
) -> dict[str, float] | None:
    """Coverage, width and Winkler for the exact two levels of ``nominal``."""
    alpha = 1.0 - nominal
    lower_level = alpha / 2.0
    upper_level = 1.0 - alpha / 2.0
    lower = np.where(np.isclose(levels, lower_level, atol=1e-9))[0]
    upper = np.where(np.isclose(levels, upper_level, atol=1e-9))[0]
    if lower.size == 0 or upper.size == 0:
        return None
    low = matrix[:, int(lower[0])]
    high = matrix[:, int(upper[0])]
    return {
        "coverage": float(np.mean((target >= low) & (target <= high))),
        "mean_width": float(np.mean(high - low)),
        "winkler": float(winkler_score(target, low, high, alpha)),
    }


def _level_key(level: float) -> str:
    return f"{level:.2f}".rstrip("0").rstrip(".")


def _fmt_level(level: float) -> str:
    return f"{level:g}"


def _as_probabilities(proba: Any) -> np.ndarray:
    matrix = np.asarray(proba, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError(f"proba must be 2-D, got shape {matrix.shape}")
    if matrix.shape[1] < 2:
        raise ValueError("proba needs at least two class columns")
    if np.any(matrix < 0):
        raise ValueError("proba contains negative values")
    return matrix
