"""Reusable time-series feature engineering primitives.

Purpose: provide one leakage-aware, configuration-driven feature builder for
tabular forecasting studies so labs and production projects do not re-implement
lags, rolling statistics, calendar and Fourier features.

Logic: every temporal feature is computed on a copy sorted by group and time,
uses only values at or before ``t - horizon`` (the shifted base series), then
the original row order is restored. Input columns are never overwritten.

Args:
    frame: Polars DataFrame containing one or more time series.
    spec: :class:`TimeSeriesFeatureSpec` describing the generated features.

Returns:
    A new Polars DataFrame with the original columns plus prefixed time-series
    feature columns.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from math import pi
from typing import Any

import polars as pl

__all__ = [
    "CALENDAR_FEATURES",
    "ROLLING_STATS",
    "TimeSeriesFeatureSpec",
    "add_time_series_features",
    "audit_feature_leakage",
]

ROLLING_STATS = ("mean", "std", "min", "max", "median", "sum", "q10", "q90")
CALENDAR_FEATURES = (
    "second",
    "minute",
    "hour",
    "weekday",
    "dayofyear",
    "month",
    "quarter",
    "week",
    "day",
    "is_weekend",
    "is_month_start",
    "is_month_end",
)
_CYCLIC_PERIODS: dict[str, float] = {
    "second": 60.0,
    "minute": 60.0,
    "hour": 24.0,
    "weekday": 7.0,
    "dayofyear": 365.25,
    "month": 12.0,
    "quarter": 4.0,
    "week": 53.0,
}


def _as_str_tuple(value: Sequence[str], name: str) -> tuple[str, ...]:
    """Normalize a string sequence to a unique tuple and validate its type."""
    if isinstance(value, str):
        value = (value,)
    items = tuple(dict.fromkeys(str(item) for item in value))
    if any(not item for item in items):
        raise ValueError(f"{name} must not contain empty strings")
    return items


def _as_int_tuple(value: Sequence[int], name: str) -> tuple[int, ...]:
    """Normalize a positive-integer sequence to a unique sorted tuple."""
    if isinstance(value, int):
        value = (value,)
    items: list[int] = []
    for raw in value:
        if isinstance(raw, bool):
            raise TypeError(f"{name} must contain positive integers, got bool")
        number = int(raw)
        if number <= 0:
            raise ValueError(f"{name} must contain positive integers, got {raw!r}")
        if number not in items:
            items.append(number)
    return tuple(sorted(items))


def _as_float_tuple(value: Sequence[float], name: str) -> tuple[float, ...]:
    """Normalize a positive-float sequence to a unique sorted tuple."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = (float(value),)
    items: list[float] = []
    for raw in value:
        if isinstance(raw, bool):
            raise TypeError(f"{name} must contain positive numbers, got bool")
        number = float(raw)
        if number <= 0.0:
            raise ValueError(f"{name} must contain positive numbers, got {raw!r}")
        if number not in items:
            items.append(number)
    return tuple(sorted(items))


@dataclass(frozen=True)
class TimeSeriesFeatureSpec:
    """Declaration of reusable time-series features for one frame schema.

    Args:
        time_col: Timestamp or numeric time column used for ordering and
            calendar/Fourier features.
        columns: Numeric columns to lag, difference and aggregate. Base values
            at row ``t`` are never used; all operations start at ``t-horizon``.
        group_cols: Optional entity columns; every feature is computed inside
            each group so several time series can share one frame.
        horizon: Minimum number of steps between the current row and the latest
            usable observation. ``1`` means lag 1 / value at ``t-1`` is the most
            recent allowed value; ``96`` models a 24-hour horizon at 15 minutes.
        lags: Positive lags (in rows) to materialize as ``t-k`` values. Every
            lag must be at least ``horizon``.
        differences: Positive gaps ``k`` for ``x[t-horizon] - x[t-horizon-k]``.
        pct_changes: Positive gaps ``k`` for percentage changes on the same
            shifted base series.
        rolling_windows: Window sizes (in rows) over the shifted base series.
        rolling_stats: Statistics computed for every rolling window.
        expanding_stats: Cumulative statistics over the shifted base series.
        ewma_spans: Spans for exponentially weighted mean and standard deviation.
        calendar_features: Calendar fields derived from ``time_col``.
        cyclic_features: Calendar fields encoded as sine/cosine pairs.
        fourier_periods: Periods for Fourier sine/cosine terms. Periods are in
            hours when ``time_col`` is temporal, or in the column unit when it
            is numeric.
        fourier_terms: Number of harmonic orders for each Fourier period.
        prefix: Prefix for every generated feature column.
        fill_null: Optional constant replacing nulls in generated features.
        rolling_min_samples: Optional minimum non-null observations for a
            rolling window; defaults to the window size.
    """

    time_col: str
    columns: tuple[str, ...] = ()
    group_cols: tuple[str, ...] = ()
    horizon: int = 1
    lags: tuple[int, ...] = (1,)
    differences: tuple[int, ...] = ()
    pct_changes: tuple[int, ...] = ()
    rolling_windows: tuple[int, ...] = ()
    rolling_stats: tuple[str, ...] = ("mean", "std", "min", "max")
    expanding_stats: tuple[str, ...] = ()
    ewma_spans: tuple[int, ...] = ()
    calendar_features: tuple[str, ...] = ()
    cyclic_features: tuple[str, ...] = ()
    fourier_periods: tuple[float, ...] = ()
    fourier_terms: int = 1
    prefix: str = "ts"
    fill_null: float | None = None
    rolling_min_samples: int | None = None
    pct_change_eps: float = 1e-6
    check_duplicates: bool = True
    expected_freq: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", _as_str_tuple(self.columns, "columns"))
        object.__setattr__(
            self, "group_cols", _as_str_tuple(self.group_cols, "group_cols")
        )
        object.__setattr__(self, "lags", _as_int_tuple(self.lags, "lags"))
        object.__setattr__(
            self, "differences", _as_int_tuple(self.differences, "differences")
        )
        object.__setattr__(
            self, "pct_changes", _as_int_tuple(self.pct_changes, "pct_changes")
        )
        object.__setattr__(
            self,
            "rolling_windows",
            _as_int_tuple(self.rolling_windows, "rolling_windows"),
        )
        object.__setattr__(
            self, "rolling_stats", _as_str_tuple(self.rolling_stats, "rolling_stats")
        )
        object.__setattr__(
            self,
            "expanding_stats",
            _as_str_tuple(self.expanding_stats, "expanding_stats"),
        )
        object.__setattr__(
            self, "ewma_spans", _as_int_tuple(self.ewma_spans, "ewma_spans")
        )
        object.__setattr__(
            self,
            "calendar_features",
            _as_str_tuple(self.calendar_features, "calendar_features"),
        )
        object.__setattr__(
            self,
            "cyclic_features",
            _as_str_tuple(self.cyclic_features, "cyclic_features"),
        )
        object.__setattr__(
            self,
            "fourier_periods",
            _as_float_tuple(self.fourier_periods, "fourier_periods"),
        )

        if not str(self.time_col).strip():
            raise ValueError("time_col must be non-empty")
        if (
            isinstance(self.horizon, bool)
            or int(self.horizon) != self.horizon
            or self.horizon < 1
        ):
            raise ValueError("horizon must be a positive integer")
        if any(lag < self.horizon for lag in self.lags):
            raise ValueError("every lag must be greater than or equal to horizon")
        unknown_stats = sorted(
            (set(self.rolling_stats) | set(self.expanding_stats)) - set(ROLLING_STATS)
        )
        if unknown_stats:
            raise ValueError(
                f"unknown rolling/expanding statistic(s): {unknown_stats}; allowed: {ROLLING_STATS}"
            )
        if any(span < 2 for span in self.ewma_spans):
            raise ValueError("ewma_spans must be >= 2")
        unknown_calendar = sorted(
            (set(self.calendar_features) | set(self.cyclic_features))
            - set(CALENDAR_FEATURES)
        )
        if unknown_calendar:
            raise ValueError(
                f"unknown calendar feature(s): {unknown_calendar}; allowed: {CALENDAR_FEATURES}"
            )
        if (
            isinstance(self.fourier_terms, bool)
            or int(self.fourier_terms) != self.fourier_terms
            or self.fourier_terms < 1
        ):
            raise ValueError("fourier_terms must be >= 1")
        if self.rolling_min_samples is not None:
            if isinstance(self.rolling_min_samples, bool) or (
                int(self.rolling_min_samples) != self.rolling_min_samples
            ):
                raise ValueError("rolling_min_samples must be a positive integer")
            if self.rolling_min_samples < 1:
                raise ValueError("rolling_min_samples must be >= 1")
            if self.rolling_windows and self.rolling_min_samples > min(
                self.rolling_windows
            ):
                raise ValueError(
                    "rolling_min_samples cannot exceed the smallest rolling window"
                )
        if self.fill_null is not None:
            if isinstance(self.fill_null, bool) or not isinstance(
                self.fill_null, (int, float)
            ):
                raise ValueError("fill_null must be numeric or None")
            if not math.isfinite(float(self.fill_null)):
                raise ValueError("fill_null must be finite")
        if (
            isinstance(self.pct_change_eps, bool)
            or not isinstance(self.pct_change_eps, (int, float))
            or not math.isfinite(float(self.pct_change_eps))
            or self.pct_change_eps < 0.0
        ):
            raise ValueError("pct_change_eps must be finite and >= 0")
        if self.expected_freq is not None:
            self._parse_frequency(self.expected_freq)
        if not str(self.prefix).strip():
            raise ValueError("prefix must be non-empty")
        if not self.columns and any(
            (
                self.lags,
                self.differences,
                self.pct_changes,
                self.rolling_windows,
                self.expanding_stats,
                self.ewma_spans,
            )
        ):
            raise ValueError(
                "columns must be non-empty when temporal column features are requested"
            )

    @staticmethod
    def _parse_frequency(value: str) -> float:
        """Parse a short duration such as 15m, 1h or 1d into seconds."""
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(s|m|h|d)\s*", str(value))
        if not match:
            raise ValueError("expected_freq must look like 15s, 15m, 1h or 1d")
        amount = float(match.group(1))
        if amount <= 0.0:
            raise ValueError("expected_freq must be positive")
        factor = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}[match.group(2)]
        return amount * factor

    def _validate_timeline(self, work: pl.DataFrame, sort_cols: list[str]) -> None:
        """Reject duplicate timestamps and optionally irregular spacing."""
        if self.check_duplicates:
            duplicate_count = (
                work.group_by(sort_cols).len().filter(pl.col("len") > 1).height
            )
            if duplicate_count:
                raise ValueError(
                    f"duplicate timestamp(s) found on {sort_cols!r}; "
                    "deduplicate or aggregate before building lag features"
                )
        if self.expected_freq is None:
            return
        if not work.schema[self.time_col].is_temporal():
            raise TypeError("expected_freq requires a temporal time_col")
        expected = self._parse_frequency(self.expected_freq)
        diff_expr = pl.col(self.time_col).diff()
        if self.group_cols:
            diff_expr = diff_expr.over(list(self.group_cols))
        diffs = (
            work.select(diff_expr.dt.total_seconds().alias("_seconds"))["_seconds"]
            .drop_nulls()
            .to_numpy()
        )
        if diffs.size and bool((abs(diffs - expected) > 1e-6).any()):
            raise ValueError(
                f"irregular timestamps: expected spacing {self.expected_freq}"
            )

    def feature_names(self, frame: pl.DataFrame) -> list[str]:
        """Return generated feature names in deterministic emission order."""
        names: list[str] = []
        prefix = self.prefix
        for column in self.columns:
            names.extend(f"{prefix}_lag_{column}_{lag}" for lag in self.lags)
            names.extend(f"{prefix}_diff_{column}_{gap}" for gap in self.differences)
            names.extend(f"{prefix}_pct_{column}_{gap}" for gap in self.pct_changes)
            for window in self.rolling_windows:
                names.extend(
                    f"{prefix}_roll_{stat}_{window}_{column}"
                    for stat in self.rolling_stats
                )
            names.extend(
                f"{prefix}_exp_{stat}_{column}" for stat in self.expanding_stats
            )
            for span in self.ewma_spans:
                names.extend(
                    (
                        f"{prefix}_ewm_mean_{span}_{column}",
                        f"{prefix}_ewm_std_{span}_{column}",
                    )
                )
        names.extend(f"{prefix}_cal_{name}" for name in self.calendar_features)
        for name in self.cyclic_features:
            names.extend((f"{prefix}_cyc_{name}_sin", f"{prefix}_cyc_{name}_cos"))
        for period in self.fourier_periods:
            label = _format_period(period)
            for order in range(1, self.fourier_terms + 1):
                names.extend(
                    (
                        f"{prefix}_fourier_{label}_k{order}_sin",
                        f"{prefix}_fourier_{label}_k{order}_cos",
                    )
                )
        if len(names) != len(set(names)):
            raise ValueError(
                "generated feature names collide; choose a different prefix"
            )
        return names

    def transform(
        self, frame: pl.DataFrame, *, include_input: bool = True
    ) -> pl.DataFrame:
        """Compute every declared feature on ``frame`` without mutating it."""
        _validate_frame(frame, self)
        generated_names = self.feature_names(frame)
        existing = set(frame.columns)
        collision = sorted(existing.intersection(generated_names))
        if collision:
            raise ValueError(f"generated feature name(s) already exist: {collision}")
        if not generated_names:
            return frame.clone() if include_input else frame.select([])

        temp = f"{self.prefix}__row_order__"
        while temp in frame.columns:
            temp = f"_{temp}"
        work = frame.with_row_index(temp)
        sort_cols = (
            [*self.group_cols, self.time_col] if self.group_cols else [self.time_col]
        )
        work = work.sort(sort_cols, maintain_order=True, nulls_last=True)
        self._validate_timeline(work, sort_cols)
        groups = list(self.group_cols)
        exprs: list[pl.Expr] = []
        exprs.extend(self._column_exprs(groups))
        exprs.extend(self._calendar_exprs())
        exprs.extend(self._cyclic_exprs())
        exprs.extend(self._fourier_exprs(work))
        result = work.with_columns(exprs).sort(temp).drop(temp)
        if self.fill_null is not None:
            fill_value = float(self.fill_null)
            updates: list[pl.Expr] = []
            for name in generated_names:
                dtype = result.schema[name]
                if dtype.is_integer() and fill_value.is_integer():
                    updates.append(pl.col(name).fill_null(int(fill_value)))
                else:
                    updates.append(pl.col(name).cast(pl.Float64).fill_null(fill_value))
            result = result.with_columns(updates)
        if include_input:
            return result
        return result.select(generated_names)

    def _column_exprs(self, groups: list[str]) -> list[pl.Expr]:
        """Build lag, difference, rolling, expanding and EWMA expressions."""
        exprs: list[pl.Expr] = []
        prefix = self.prefix
        horizon = self.horizon
        for column in self.columns:
            raw = pl.col(column).cast(pl.Float64)
            base = raw.shift(horizon)
            for lag in self.lags:
                exprs.append(
                    _over(raw.shift(lag), groups).alias(f"{prefix}_lag_{column}_{lag}")
                )
            for gap in self.differences:
                exprs.append(
                    _over(base - base.shift(gap), groups).alias(
                        f"{prefix}_diff_{column}_{gap}"
                    )
                )
            for gap in self.pct_changes:
                denominator = base.shift(gap)
                eps = float(self.pct_change_eps)
                expr = (
                    pl.when(
                        (denominator.abs() <= eps)
                        | denominator.is_null()
                        | denominator.is_nan()
                    )
                    .then(None)
                    .otherwise(base / denominator - 1.0)
                )
                exprs.append(_over(expr, groups).alias(f"{prefix}_pct_{column}_{gap}"))
            for window in self.rolling_windows:
                min_samples = (
                    window
                    if self.rolling_min_samples is None
                    else self.rolling_min_samples
                )
                for stat in self.rolling_stats:
                    if stat in {"median"} and window is None:
                        continue
                    rolled = _rolling_expr(base, stat, window, min_samples)
                    exprs.append(
                        _over(rolled, groups).alias(
                            f"{prefix}_roll_{stat}_{window}_{column}"
                        )
                    )
            for stat in self.expanding_stats:
                exprs.append(
                    _over(_expanding_expr(base, stat), groups).alias(
                        f"{prefix}_exp_{stat}_{column}"
                    )
                )
            for span in self.ewma_spans:
                mean = base.ewm_mean(
                    span=float(span), adjust=False, min_samples=1, ignore_nulls=True
                )
                std = base.ewm_std(
                    span=float(span),
                    adjust=False,
                    bias=False,
                    min_samples=1,
                    ignore_nulls=True,
                )
                exprs.append(
                    _over(mean, groups).alias(f"{prefix}_ewm_mean_{span}_{column}")
                )
                exprs.append(
                    _over(std, groups).alias(f"{prefix}_ewm_std_{span}_{column}")
                )
        return exprs

    def _calendar_exprs(self) -> list[pl.Expr]:
        """Build calendar feature expressions from the time column."""
        if not self.calendar_features:
            return []
        t = pl.col(self.time_col)
        exprs: list[pl.Expr] = []
        for name in self.calendar_features:
            expr = _calendar_expr(t, name)
            value_type = pl.Int8 if name.startswith("is_") else pl.Int32
            exprs.append(expr.cast(value_type).alias(f"{self.prefix}_cal_{name}"))
        return exprs

    def _cyclic_exprs(self) -> list[pl.Expr]:
        """Build sine/cosine calendar encodings."""
        if not self.cyclic_features:
            return []
        t = pl.col(self.time_col)
        exprs: list[pl.Expr] = []
        for name in self.cyclic_features:
            angle = _cyclic_angle(t, name)
            exprs.append(
                angle.sin().cast(pl.Float64).alias(f"{self.prefix}_cyc_{name}_sin")
            )
            exprs.append(
                angle.cos().cast(pl.Float64).alias(f"{self.prefix}_cyc_{name}_cos")
            )
        return exprs

    def _fourier_exprs(self, frame: pl.DataFrame) -> list[pl.Expr]:
        """Build Fourier harmonics from a timestamp or numeric time axis."""
        if not self.fourier_periods:
            return []
        time_dtype = frame.schema[self.time_col]
        if time_dtype.is_temporal():
            coordinate = (
                pl.col(self.time_col)
                .cast(pl.Datetime("ms"))
                .dt.timestamp("ms")
                .cast(pl.Float64)
                / 3_600_000.0
            )
        elif time_dtype.is_numeric():
            coordinate = pl.col(self.time_col).cast(pl.Float64)
        else:
            raise TypeError(
                f"fourier_periods requires a temporal or numeric time_col, got {time_dtype}"
            )
        exprs: list[pl.Expr] = []
        for period in self.fourier_periods:
            label = _format_period(period)
            for order in range(1, self.fourier_terms + 1):
                angle = 2.0 * pi * order * coordinate / period
                exprs.append(
                    angle.sin().alias(f"{self.prefix}_fourier_{label}_k{order}_sin")
                )
                exprs.append(
                    angle.cos().alias(f"{self.prefix}_fourier_{label}_k{order}_cos")
                )
        return exprs


def _format_period(period: float) -> str:
    """Format a Fourier period into a stable column-name fragment."""
    return f"{period:g}".replace(".", "_")


def _over(expr: pl.Expr, groups: list[str]) -> pl.Expr:
    """Apply an expression independently inside each group when groups exist."""
    return expr.over(groups) if groups else expr


def _rolling_expr(
    base: pl.Expr, stat: str, window: int, min_samples: int | None
) -> pl.Expr:
    """Return one rolling statistic expression over the shifted base series."""
    kwargs: dict[str, Any] = {"window_size": window, "min_samples": min_samples}
    if stat == "mean":
        return base.rolling_mean(**kwargs)
    if stat == "std":
        return base.rolling_std(**kwargs)
    if stat == "min":
        return base.rolling_min(**kwargs)
    if stat == "max":
        return base.rolling_max(**kwargs)
    if stat == "median":
        return base.rolling_median(**kwargs)
    if stat == "sum":
        return base.rolling_sum(**kwargs)
    if stat == "q10":
        return base.rolling_quantile(0.1, interpolation="linear", **kwargs)
    if stat == "q90":
        return base.rolling_quantile(0.9, interpolation="linear", **kwargs)
    raise ValueError(f"unsupported rolling statistic {stat!r}")


def _expanding_expr(base: pl.Expr, stat: str) -> pl.Expr:
    """Return one cumulative statistic over the shifted base series."""
    count = base.is_not_null().cum_sum().cast(pl.Float64)
    total = base.fill_null(0.0).cum_sum()
    if stat == "sum":
        return total
    if stat == "mean":
        return pl.when(count > 0).then(total / count)
    if stat == "std":
        # Shift by the series minimum to avoid catastrophic cancellation on
        # large-offset series, and use the unbiased (ddof=1) variance to match
        # Polars rolling_std.
        baseline = base.min()
        shifted = (base - baseline).fill_null(0.0)
        shifted_total = shifted.cum_sum()
        shifted_sq_total = shifted.pow(2).cum_sum()
        variance = pl.when(count > 1).then(
            (shifted_sq_total - shifted_total.pow(2) / count) / (count - 1.0)
        )
        return variance.clip(lower_bound=0.0).sqrt()
    if stat == "min":
        return base.cum_min()
    if stat == "max":
        return base.cum_max()
    if stat == "median":
        raise ValueError(
            "expanding median is not supported; use rolling median instead"
        )
    if stat in {"q10", "q90"}:
        raise ValueError(
            f"expanding {stat} is not supported; use rolling quantiles instead"
        )
    raise ValueError(f"unsupported expanding statistic {stat!r}")


def _calendar_expr(t: pl.Expr, name: str) -> pl.Expr:
    """Return the Polars expression for one calendar feature."""
    if name == "second":
        return t.dt.second()
    if name == "minute":
        return t.dt.minute()
    if name == "hour":
        return t.dt.hour()
    if name == "weekday":
        return t.dt.weekday()
    if name == "dayofyear":
        return t.dt.ordinal_day()
    if name == "month":
        return t.dt.month()
    if name == "quarter":
        return t.dt.quarter()
    if name == "week":
        return t.dt.week()
    if name == "day":
        return t.dt.day()
    if name == "is_weekend":
        return (t.dt.weekday() >= 6).cast(pl.Int8)
    if name == "is_month_start":
        return (t.dt.day() == 1).cast(pl.Int8)
    if name == "is_month_end":
        return (t.dt.day() == t.dt.days_in_month()).cast(pl.Int8)
    raise ValueError(f"unsupported calendar feature {name!r}")


def _calendar_value(t: pl.Expr, name: str) -> pl.Expr:
    """Return a numeric calendar value adjusted to a zero-based cycle."""
    if name == "weekday":
        return (t.dt.weekday() - 1).cast(pl.Float64)
    if name == "week":
        return (t.dt.week() - 1).cast(pl.Float64)
    if name == "quarter":
        return (t.dt.quarter() - 1).cast(pl.Float64)
    if name == "month":
        return (t.dt.month() - 1).cast(pl.Float64)
    if name == "dayofyear":
        return (t.dt.ordinal_day() - 1).cast(pl.Float64)
    return _calendar_expr(t, name).cast(pl.Float64)


def _cyclic_angle(t: pl.Expr, name: str) -> pl.Expr:
    """Return the angle in radians for one cyclic calendar feature."""
    period = _CYCLIC_PERIODS.get(name)
    if period is None:
        raise ValueError(f"calendar feature {name!r} has no cyclic period")
    return 2.0 * pi * _calendar_value(t, name) / period


def _validate_frame(frame: pl.DataFrame, spec: TimeSeriesFeatureSpec) -> None:
    """Validate required columns, temporal dtypes and numeric series."""
    if not isinstance(frame, pl.DataFrame):
        raise TypeError("time-series features require a polars DataFrame")
    required = {spec.time_col, *spec.columns, *spec.group_cols}
    missing = sorted(column for column in required if column not in frame.columns)
    if missing:
        raise ValueError(f"missing column(s) in frame: {missing}")
    for column in spec.columns:
        if not frame.schema[column].is_numeric():
            raise TypeError(
                f"time-series column {column!r} must be numeric, got {frame.schema[column]}"
            )
    needs_calendar = spec.calendar_features or spec.cyclic_features
    if needs_calendar and not frame.schema[spec.time_col].is_temporal():
        raise TypeError(
            f"calendar features require a temporal time_col, got {frame.schema[spec.time_col]}"
        )
    if spec.fourier_periods:
        dtype = frame.schema[spec.time_col]
        if not (dtype.is_temporal() or dtype.is_numeric()):
            raise TypeError(
                f"fourier features require temporal or numeric time_col, got {dtype}"
            )


def audit_feature_leakage(
    frame: pl.DataFrame,
    *,
    time_col: str,
    target_col: str,
    feature_cols: Sequence[str],
    group_cols: Sequence[str] = (),
    forbidden_prefixes: Sequence[str] = ("elia_",),
    horizon: int | None = None,
) -> dict[str, Any]:
    """Audit a feature table for common time-series leakage mistakes.

    Purpose: fail early when the target is accidentally used as a feature, when
    post-closure columns leak in by name, when timestamps are duplicated inside
    an entity, or when declared lags are shorter than the required horizon.
    Logic: run deterministic structural checks and raise on the first
    violation; return a compact proof dictionary when all checks pass.

    Args:
        frame: Polars feature frame.
        time_col: Timestamp column.
        target_col: Target column that must never be a feature.
        feature_cols: Model feature column names.
        group_cols: Optional entity columns for duplicate-timestamp checks.
        forbidden_prefixes: Column-name prefixes rejected as leakage.
        horizon: Optional minimum lag enforced on generated lag columns.

    Returns:
        Dictionary with ``ok: True``, counts and the list of passed checks.

    Raises:
        TypeError: when the frame or feature dtype is invalid.
        ValueError: when a leakage check fails.
    """
    if not isinstance(frame, pl.DataFrame):
        raise TypeError("audit_feature_leakage requires a polars DataFrame")
    if time_col not in frame.columns:
        raise ValueError(f"time column {time_col!r} is absent")
    if target_col not in frame.columns:
        raise ValueError(f"target column {target_col!r} is absent")
    feature_list = list(feature_cols)
    if not feature_list:
        raise ValueError("feature_cols is empty")
    if len(feature_list) != len(set(feature_list)):
        raise ValueError("feature_cols contains duplicates")
    if target_col in feature_list:
        raise ValueError(f"target column {target_col!r} is present in feature_cols")
    missing = sorted(name for name in feature_list if name not in frame.columns)
    if missing:
        raise ValueError(f"feature column(s) missing from frame: {missing}")
    leaked_prefix = sorted(
        name
        for name in feature_list
        if any(name.startswith(prefix) for prefix in forbidden_prefixes)
    )
    if leaked_prefix:
        raise ValueError(f"forbidden leakage-prefixed feature(s): {leaked_prefix}")
    non_numeric = sorted(
        name for name in feature_list if not frame.schema[name].is_numeric()
    )
    if non_numeric:
        raise TypeError(f"feature column(s) must be numeric: {non_numeric}")
    if frame[time_col].null_count():
        raise ValueError(f"time column {time_col!r} contains null timestamps")
    group_list = list(group_cols)
    missing_groups = sorted(name for name in group_list if name not in frame.columns)
    if missing_groups:
        raise ValueError(f"group column(s) missing from frame: {missing_groups}")
    key_cols = [*group_list, time_col]
    duplicate_rows = frame.group_by(key_cols).len().filter(pl.col("len") > 1).height
    if duplicate_rows:
        raise ValueError(
            f"duplicate timestamp(s) detected on {key_cols!r}: {duplicate_rows}"
        )
    lag_pattern = re.compile(r"_lag_.*_(\d+)$")
    if horizon is not None:
        if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        too_short: list[tuple[str, int]] = []
        for name in feature_list:
            match = lag_pattern.search(name)
            if match and int(match.group(1)) < int(horizon):
                too_short.append((name, int(match.group(1))))
        if too_short:
            raise ValueError(
                f"lag feature(s) shorter than horizon={horizon}: {too_short[:5]}"
            )
    checks = [
        "target_not_in_features",
        "feature_columns_present",
        "features_numeric",
        "no_forbidden_prefix",
        "time_not_null",
        "timestamps_unique_per_group",
    ]
    if horizon is not None:
        checks.append("lag_horizon_respected")
    return {
        "ok": True,
        "n_rows": int(frame.height),
        "n_features": int(len(feature_list)),
        "horizon": int(horizon) if horizon is not None else None,
        "checks": checks,
    }


def add_time_series_features(
    frame: pl.DataFrame,
    *,
    time_col: str,
    columns: Sequence[str] = (),
    group_cols: Sequence[str] = (),
    horizon: int = 1,
    lags: Sequence[int] = (1,),
    differences: Sequence[int] = (),
    pct_changes: Sequence[int] = (),
    rolling_windows: Sequence[int] = (),
    rolling_stats: Sequence[str] = ("mean", "std", "min", "max"),
    expanding_stats: Sequence[str] = (),
    ewma_spans: Sequence[int] = (),
    calendar_features: Sequence[str] = (),
    cyclic_features: Sequence[str] = (),
    fourier_periods: Sequence[float] = (),
    fourier_terms: int = 1,
    prefix: str = "ts",
    fill_null: float | None = None,
    rolling_min_samples: int | None = None,
    pct_change_eps: float = 1e-6,
    check_duplicates: bool = True,
    expected_freq: str | None = None,
) -> pl.DataFrame:
    """Add leakage-safe time-series features to ``frame`` in one call.

    Args:
        frame: Input Polars DataFrame.
        time_col: Timestamp or numeric time axis used to order each series.
        columns: Numeric columns to lag, difference and aggregate.
        group_cols: Optional entity columns for panel data.
        horizon: Minimum number of steps between the row and usable history.
        lags: Positive lags to materialize.
        differences: Positive gaps for first differences on the shifted base.
        pct_changes: Positive gaps for percentage changes on the shifted base.
        rolling_windows: Window sizes over the shifted base series.
        rolling_stats: Rolling statistics to compute.
        expanding_stats: Expanding statistics to compute.
        ewma_spans: Spans for exponentially weighted mean and standard deviation.
        calendar_features: Calendar fields derived from ``time_col``.
        cyclic_features: Calendar fields encoded as sine/cosine pairs.
        fourier_periods: Periods for Fourier sine/cosine harmonics.
        fourier_terms: Number of Fourier harmonics per period.
        prefix: Prefix for every generated column.
        fill_null: Optional numeric constant replacing generated nulls.
        rolling_min_samples: Optional minimum non-null observations per window.
        pct_change_eps: Minimum absolute denominator for percentage changes.
        check_duplicates: Raise when duplicate group/timestamp rows exist.
        expected_freq: Optional temporal spacing (15m, 1h, 1d) checked after sort.

    Returns:
        A new DataFrame with original columns and generated features.
    """
    spec = TimeSeriesFeatureSpec(
        time_col=time_col,
        columns=tuple(columns),
        group_cols=tuple(group_cols),
        horizon=horizon,
        lags=tuple(lags),
        differences=tuple(differences),
        pct_changes=tuple(pct_changes),
        rolling_windows=tuple(rolling_windows),
        rolling_stats=tuple(rolling_stats),
        expanding_stats=tuple(expanding_stats),
        ewma_spans=tuple(ewma_spans),
        calendar_features=tuple(calendar_features),
        cyclic_features=tuple(cyclic_features),
        fourier_periods=tuple(fourier_periods),
        fourier_terms=fourier_terms,
        prefix=prefix,
        fill_null=fill_null,
        rolling_min_samples=rolling_min_samples,
        pct_change_eps=pct_change_eps,
        check_duplicates=check_duplicates,
        expected_freq=expected_freq,
    )
    return spec.transform(frame)
