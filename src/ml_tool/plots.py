"""Static charts for ml-cli, built on matplotlib only.

Every chart follows the editorial charter implemented in
:mod:`ml_tool.plot_style`: one accent colour on the story the title tells, warm
context grey elsewhere, at most three text sizes, a narrative left-aligned
title, a percent axis for every rate, direct labels instead of legends and one
to three annotated points.

The module consumes plain data (``DataFrame``, arrays, dicts) and returns a
``matplotlib.figure.Figure``.  It never imports ``metrics.py`` or
``calibration.py`` so the charts stay usable while those modules evolve.

Single-panel functions accept ``ax=None``; pass an existing axis to draw into
a caller-owned figure (the title block then moves onto the axis).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.patches import Patch
from ml_tool import plot_style as st
from ml_tool.plot_style import (
    ACCENT,
    ACCENT_SOFT,
    AQUA,
    BLUE,
    BLUE_RAMP,
    BORDER,
    CATEGORICAL,
    CONTEXT,
    DIVERGING_BLUE,
    DIVERGING_GRAY,
    DIVERGING_RED,
    FOOTNOTE,
    GREEN,
    GRID,
    MAGENTA,
    ORANGE,
    RED,
    SEQUENTIAL_BLUE,
    STATUS,
    SURFACE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    VIOLET,
    YELLOW,
    accent_colors,
    annotate,
    apply_annotations,
    apply_style,
    axes_style,
    categorical_colors,
    direct_labels,
    ensure_style,
    finish,
    fmt_int,
    fmt_value,
    format_periods,
    format_rate,
    frame,
    hide_frame,
    is_rate,
    panel_title,
    percent,
    percent_axis,
    pretty,
    rate_axis,
    readable_on,
    rotate_labels_if_needed,
    save_figure,
    setup,
    tabular_family,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from ml_tool.ontology import DiffSummary

__all__ = [
    "ACCENT",
    "ACCENT_SOFT",
    "AQUA",
    "BLUE",
    "BLUE_RAMP",
    "BORDER",
    "CATEGORICAL",
    "CONTEXT",
    "DIVERGING_BLUE",
    "DIVERGING_GRAY",
    "DIVERGING_RED",
    "FOOTNOTE",
    "GREEN",
    "GRID",
    "MAGENTA",
    "ORANGE",
    "RED",
    "SEQUENTIAL_BLUE",
    "STATUS",
    "SURFACE",
    "TEXT_PRIMARY",
    "TEXT_SECONDARY",
    "VIOLET",
    "YELLOW",
    "apply_style",
    "plot_checkpoint_benchmark",
    "plot_class_distribution",
    "plot_confusion_matrix",
    "plot_confusion_pair",
    "plot_coverage_curve",
    "plot_dataset_diff",
    "plot_headline",
    "plot_leaderboard",
    "plot_learning_curve",
    "plot_metric_by_period",
    "plot_per_class_bars",
    "plot_reliability_diagram",
    "plot_set_size_hist",
    "plot_stacked_share",
    "save_figure",
]


# -- small helpers ---------------------------------------------------------


_num = st.numeric_text


def _float_array(series: pl.Series) -> np.ndarray:
    """Cast a polars series to float64, turning nulls and invalid cells into NaN."""
    return series.cast(pl.Float64, strict=False).to_numpy()


def _fmt_headline(value: float | str) -> str:
    if isinstance(value, str):
        return value
    number = float(value)
    if number == 0:
        return "0"
    if abs(number) <= 1.0:
        return f"{number:.1%}"
    if abs(number) >= 1000:
        return f"{number:,.0f}"
    if number.is_integer():
        return f"{number:,.0f}"
    return f"{number:.2f}"


def _value_label(
    value: float,
    *,
    rate: bool,
    decimals: int = 2,
    signed: bool = False,
) -> str:
    if rate:
        if signed:
            return st.points(value, 1)
        return format_rate(value)
    if signed:
        return f"{value:+,.{decimals}f}"
    return fmt_value(value, decimals)


def _focus_name(
    columns: Sequence[str], values: np.ndarray, highlight: str | None
) -> str:
    names = [str(column) for column in columns]
    if highlight is not None and str(highlight) in names:
        return str(highlight)
    last = values[-1] if values.shape[0] else np.zeros(values.shape[1])
    finite = np.where(np.isfinite(last), last, -np.inf)
    return names[int(np.argmax(finite))]


def _rate(
    *,
    values: Sequence[float] | None = None,
    name: str | None = None,
    ylabel: str | None = None,
) -> bool:
    return is_rate(values, name=name, ylabel=ylabel)


def _title_verb(delta: float, tolerance: float) -> str:
    if delta > tolerance:
        return "rises"
    if delta < -tolerance:
        return "falls"
    return "holds"


def _label_text(label: Any) -> str:
    """Capitalise a class label for a title, keep digits and IDs untouched."""
    text = str(label)
    if not text or text[0].isdigit() or text.isupper():
        return text
    return text[:1].upper() + text[1:]


# -- headline tile ---------------------------------------------------------


def plot_headline(
    value: float | str,
    label: str,
    sublabel: str | None = None,
    ax: Axes | None = None,
    *,
    title: str | None = None,
    note: str | None = FOOTNOTE,
) -> Figure:
    """Big-number stat tile: the number is the only saturated mark.

    Values in ``[0, 1]`` render as percentages; pass a formatted string for any
    other unit (``"12.4 ms"``).  The CI, n and period belong in ``sublabel``.
    """
    ensure_style()
    fig, ax, own = setup(ax, (5.6, 3.1), top=0.93, bottom=0.10, left=0.06, right=0.95)
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    text = _fmt_headline(value)
    display = st.preset_size("display")
    size = max(display * 0.55, min(display, display * 4.2 / max(len(text), 4)))
    ax.plot(
        [0.0, 0.13],
        [0.92, 0.92],
        color=ACCENT,
        linewidth=3.0,
        solid_capstyle="butt",
        transform=ax.transAxes,
        clip_on=False,
    )
    if title:
        ax.text(
            0.0,
            0.80,
            title,
            ha="left",
            va="center",
            fontsize=st.preset_size("body"),
            color=TEXT_SECONDARY,
            transform=ax.transAxes,
        )
    ax.text(
        0.0,
        0.60,
        text,
        ha="left",
        va="center",
        fontsize=size,
        fontweight="semibold",
        color=ACCENT,
        family=tabular_family(),
        transform=ax.transAxes,
    )
    ax.text(
        0.0,
        0.28,
        label,
        ha="left",
        va="center",
        fontsize=st.preset_size("body"),
        color=TEXT_PRIMARY,
        transform=ax.transAxes,
    )
    if sublabel:
        ax.text(
            0.0,
            0.15,
            sublabel,
            ha="left",
            va="center",
            fontsize=st.preset_size("note"),
            color=TEXT_SECONDARY,
            transform=ax.transAxes,
        )
    if own and note:
        fig.text(
            0.06,
            0.012,
            note,
            ha="left",
            va="bottom",
            fontsize=st.preset_size("note"),
            color=TEXT_SECONDARY,
        )
    return fig


# -- confusion matrices ----------------------------------------------------


def _check_cm(cm: Sequence[Sequence[float]], labels: Sequence[str]) -> np.ndarray:
    matrix = np.asarray(cm, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("cm must be a square 2-D matrix")
    if matrix.shape[0] != len(labels):
        raise ValueError("cm size must match the number of labels")
    if np.isnan(matrix).any():
        raise ValueError("cm contains NaN")
    return matrix


def _normalise_cm(matrix: np.ndarray, mode: str | None) -> np.ndarray:
    if mode is None:
        return matrix
    if mode == "true":
        denominator = matrix.sum(axis=1, keepdims=True)
    elif mode == "pred":
        denominator = matrix.sum(axis=0, keepdims=True)
    elif mode == "all":
        denominator = np.array([[matrix.sum()]])
    else:
        raise ValueError(f"unsupported normalisation: {mode!r}")
    return np.divide(
        matrix, denominator, out=np.zeros_like(matrix), where=denominator > 0
    )


def _cm_stats(matrix: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, int]:
    total = float(matrix.sum())
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    recall = np.divide(
        np.diag(matrix), support, out=np.zeros_like(support), where=support > 0
    )
    return accuracy, recall, predicted, int(total)


def _worst_confusion(matrix: np.ndarray, labels: Sequence[str]) -> tuple[int, int, int]:
    off = matrix.copy()
    np.fill_diagonal(off, 0.0)
    row, col = np.unravel_index(int(np.argmax(off)), off.shape)
    return int(row), int(col), int(off[row, col])


def _draw_confusion(
    ax: Axes,
    matrix: np.ndarray,
    labels: Sequence[str],
    *,
    normalised: bool,
    show_y: bool,
    row_totals: np.ndarray | None = None,
    vmax: float | None = None,
) -> None:
    """One matrix panel: sequential blue, counts or percentages.

    ``vmax`` fixes the top of the colour ramp.  A percentage matrix passes
    ``vmax=1.0`` so recall and precision share one gradient and a 94 % cell has
    the same colour in both panels.
    """
    count = matrix.shape[0]
    ceiling = (
        float(vmax)
        if vmax is not None
        else (float(matrix.max()) if matrix.size and matrix.max() > 0 else 1.0)
    )
    ceiling = max(ceiling, 1e-12)
    grid = np.arange(count + 1)
    ax.pcolormesh(
        grid,
        grid,
        matrix,
        cmap=BLUE_RAMP,
        vmin=0.0,
        vmax=ceiling,
        edgecolors=SURFACE,
        linewidth=2.0,
        shading="flat",
    )
    ax.set_xlim(0, count)
    ax.set_ylim(count, 0)
    ax.set_aspect("equal")
    hide_frame(ax)
    ax.set_xticks(np.arange(count) + 0.5)
    ax.set_yticks(np.arange(count) + 0.5)
    ax.set_xticklabels([str(label) for label in labels])
    ax.set_yticklabels([str(label) for label in labels] if show_y else [])
    rotate_labels_if_needed(
        ax,
        [str(label) for label in labels],
        threshold=8,
        fontsize=st.preset_size("note"),
    )
    ax.tick_params(
        axis="both", colors=TEXT_SECONDARY, labelsize=st.preset_size("note"), length=0
    )

    for row in range(count):
        for col in range(count):
            value = float(matrix[row, col])
            if normalised:
                text = "0%" if value < 0.005 else percent(value, 0)
                colour = readable_on(BLUE_RAMP(min(max(value, 0.0) / ceiling, 1.0)))
                _num(
                    ax,
                    col + 0.5,
                    row + 0.5,
                    text,
                    color=colour,
                    ha="center",
                    tier="note",
                )
                continue
            if value <= 0:
                continue
            colour = readable_on(BLUE_RAMP(min(value / ceiling, 1.0)))
            _num(
                ax,
                col + 0.5,
                row + 0.5,
                fmt_int(value),
                color=colour,
                ha="center",
                tier="body",
            )
            if row_totals is not None and row_totals[row] > 0:
                share = value / row_totals[row]
                share_text = "<1%" if share < 0.005 else percent(share, 0)
                _num(
                    ax,
                    col + 0.5,
                    row + 0.66,
                    share_text,
                    color=colour,
                    ha="center",
                    tier="note",
                )


def plot_confusion_matrix(
    cm: Sequence[Sequence[float]],
    labels: Sequence[str],
    normalize: str | None = None,
    title: str | None = None,
    ax: Axes | None = None,
    *,
    subtitle: str | None = None,
    footnote: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    annotations: Any = None,
) -> Figure:
    """Confusion matrix in counts (count + row share) or row/column share."""
    matrix = _check_cm(cm, labels)
    accuracy, recall, _predicted, total = _cm_stats(matrix)
    display = _normalise_cm(matrix, normalize)
    size = 6.4 if len(labels) <= 6 else 6.4 + 0.35 * (len(labels) - 6)
    fig, ax, own = setup(ax, (size, size), top=0.80, bottom=0.15, left=0.17, right=0.96)
    _draw_confusion(
        ax,
        display,
        labels,
        normalised=normalize is not None,
        show_y=True,
        row_totals=matrix.sum(axis=1) if normalize is None else None,
    )
    ax.set_xlabel(xlabel or "Predicted label", labelpad=9)
    ax.set_ylabel(ylabel or "True label", labelpad=9)

    if title is None:
        if normalize == "true":
            weakest = int(np.argmin(np.where(np.isfinite(recall), recall, 1.0)))
            if recall[weakest] >= 0.995:
                title = "Every class recovers all of its rows"
            else:
                title = (
                    f"{_label_text(labels[weakest])} recovers only "
                    f"{percent(recall[weakest], 0)} of its rows"
                )
        elif normalize == "pred":
            precision = np.divide(
                np.diag(matrix),
                matrix.sum(axis=0),
                out=np.zeros(len(labels)),
                where=matrix.sum(axis=0) > 0,
            )
            weakest = int(np.argmin(np.where(np.isfinite(precision), precision, 1.0)))
            title = (
                f"'{labels[weakest]}' predictions are right only "
                f"{percent(precision[weakest], 0)} of the time"
            )
        elif normalize == "all":
            title = f"{percent(accuracy)} of all cells land on the diagonal"
        else:
            worst_row, worst_col, worst_count = _worst_confusion(matrix, labels)
            if worst_count > 0:
                support = int(matrix[worst_row].sum())
                title = (
                    f"{worst_count} of {support:,} '{labels[worst_row]}' rows "
                    f"are read as '{labels[worst_col]}'"
                )
            else:
                title = f"{percent(accuracy)} of rows land on the diagonal"
    scope = {
        None: "counts, row share below",
        "true": "row-normalised (recall)",
        "pred": "column-normalised (precision)",
        "all": "normalised by total",
    }[normalize]
    if subtitle is None:
        subtitle = f"n = {total:,} rows · {len(labels)} classes · {scope}"
    if footnote is None:
        footnote = "Diagonal = correct predictions · sequential blue = density"
    if own:
        frame(fig, title, subtitle, footnote)
    else:
        finish(fig, ax, own, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


def plot_confusion_pair(
    cm_counts: Sequence[Sequence[float]],
    labels: Sequence[str],
    title: str | None = None,
    *,
    subtitle: str | None = None,
    footnote: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    annotations: Any = None,
    panel_titles: Sequence[str] | None = None,
) -> Figure:
    """Recall and precision matrices, side by side on one percentage ramp.

    Each cell is a percentage: recall divides by the row total, precision by
    the column total.  Both panels share the 0-100 % colour ramp, so a 90 %
    recall cell and a 90 % precision cell have the same colour.  Counts are
    not shown: the matrices answer *where* the errors are, not *how many* rows
    the study holds.
    """
    matrix = _check_cm(cm_counts, labels)
    accuracy, recall, _predicted, _total = _cm_stats(matrix)
    recall_matrix = _normalise_cm(matrix, "true")
    precision_matrix = _normalise_cm(matrix, "pred")

    ensure_style()
    fig, axes = st.canvas(
        (10.6, 4.9),
        cols=2,
        top=0.79,
        bottom=0.16,
        left=0.085,
        right=0.985,
        wspace=0.12,
    )
    left_ax, right_ax = axes[0, 0], axes[0, 1]
    _draw_confusion(
        left_ax, recall_matrix, labels, normalised=True, show_y=True, vmax=1.0
    )
    _draw_confusion(
        right_ax, precision_matrix, labels, normalised=True, show_y=False, vmax=1.0
    )
    names = panel_titles or ("Recall", "Precision")
    for panel, name in zip((left_ax, right_ax), names, strict=False):
        panel_title(panel, name)
        panel.set_xlabel(xlabel or "Predicted label", labelpad=7)
    left_ax.set_ylabel(ylabel or "True label", labelpad=9)

    weakest_recall = int(np.argmin(np.where(np.isfinite(recall), recall, 1.0)))
    if title is None:
        title = (
            f"{percent(accuracy, 0)} of rows are right; {labels[weakest_recall]} "
            f"recovers {percent(recall[weakest_recall], 0)} of its rows"
        )
    frame(fig, title, subtitle, footnote)
    apply_annotations(left_ax, annotations)
    return fig


# -- metric over time ------------------------------------------------------


def _wide_columns(wide: pl.DataFrame, period_col: str) -> list[str]:
    """Return the value columns of a wide period frame, excluding the period key."""
    return [column for column in wide.columns if column != period_col]


def _wide_matrix(
    wide: pl.DataFrame,
    period_col: str,
    columns: Sequence[str] | None = None,
) -> np.ndarray:
    """Extract aligned float columns from a wide frame, filling missing cells with NaN."""
    names = list(columns) if columns is not None else _wide_columns(wide, period_col)
    if not names:
        return np.empty((wide.height, 0), dtype=float)
    out = np.empty((wide.height, len(names)), dtype=float)
    for index, name in enumerate(names):
        if name in wide.columns:
            out[:, index] = _float_array(wide[name])
        else:
            out[:, index] = np.nan
    return out


def _wide(
    df: pl.DataFrame,
    period_col: str,
    series_col: str | None,
    value_col: str,
    agg: str = "mean",
) -> pl.DataFrame:
    """Aggregate long rows into one period column plus one column per series."""
    expression = getattr(pl.col(value_col), agg)()
    if series_col is None:
        return df.group_by(period_col).agg(expression).sort(period_col, nulls_last=True)
    return df.pivot(
        on=series_col,
        index=period_col,
        values=value_col,
        aggregate_function=agg,
        sort_columns=True,
        maintain_order=False,
    ).sort(period_col, nulls_last=True)


def plot_metric_by_period(
    df: pl.DataFrame,
    period_col: str,
    value_col: str,
    lo_col: str | None = None,
    hi_col: str | None = None,
    n_col: str | None = None,
    series_col: str | None = None,
    title: str | None = None,
    ylabel: str | None = None,
    reference: float | None = None,
    ax: Axes | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    *,
    highlight: str | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
    palette: str = "accent",
    reference_label: str = "Overall",
    worst_label: str = "low",
    annotate_worst: bool = True,
) -> Figure:
    """Rate over time: accent line, CI band, n under the axis, labelled reference."""
    for column in (period_col, value_col):
        if column not in df.columns:
            raise ValueError(f"missing column: {column}")
    work = df
    wide = _wide(work, period_col, series_col, value_col)
    if wide.is_empty():
        raise ValueError("no rows to plot")
    periods = wide[period_col].to_list()
    x = np.arange(len(periods), dtype=float)
    series_names = _wide_columns(wide, period_col)
    columns = [str(column) if series_col else value_col for column in series_names]
    values = _wide_matrix(wide, period_col, series_names)
    display_names = [pretty(str(column)) for column in columns]
    focus = _focus_name(columns, values, highlight) if series_col else str(value_col)
    categorical = palette == "categorical"
    if categorical:
        colours = categorical_colors(values.shape[1])
    else:
        focus_index = columns.index(focus) if focus in columns else 0
        colours = accent_colors(values.shape[1], focus_index)
    label = ylabel or pretty(value_col)
    rate = _rate(values=values, name=value_col, ylabel=label)
    has_n = bool(n_col and n_col in work.columns)
    has_band = bool(lo_col and hi_col)
    n_values = np.full(len(periods), np.nan)

    fig, ax, own = setup(
        ax,
        (8.8, 5.4),
        top=0.78,
        bottom=0.25 if has_n else 0.16,
        left=0.10,
        right=0.88 if series_col else 0.955,
    )
    axes_style(ax, "y")

    low_values: np.ndarray | None = None
    high_values: np.ndarray | None = None
    if has_band:
        low = _wide(work, period_col, series_col, lo_col)
        high = _wide(work, period_col, series_col, hi_col)
        if series_col:
            low_values = _wide_matrix(low, period_col, series_names)
            high_values = _wide_matrix(high, period_col, series_names)
        else:
            low_values = _wide_matrix(low, period_col)
            high_values = _wide_matrix(high, period_col)
        for index in range(len(series_names)):
            lo = low_values[:, index]
            hi = high_values[:, index]
            valid = np.isfinite(lo) & np.isfinite(hi)
            if valid.sum() >= 2:
                ax.fill_between(
                    x[valid],
                    lo[valid],
                    hi[valid],
                    color=colours[index],
                    alpha=0.16 if columns[index] == focus else 0.08,
                    linewidth=0,
                    zorder=2,
                )

    last_points: list[tuple[float, float]] = []
    for index, name in enumerate(columns):
        series = values[:, index].astype(float)
        valid = np.isfinite(series)
        is_focus = name == focus
        ax.plot(
            x[valid],
            series[valid],
            color=colours[index],
            linewidth=2.2 if is_focus else 1.7,
            marker="o" if is_focus and valid.sum() <= 26 else None,
            markersize=5.5,
            markerfacecolor=SURFACE,
            markeredgecolor=colours[index],
            markeredgewidth=1.6,
            zorder=5 if is_focus else 4,
        )
        if valid.any():
            last = int(np.flatnonzero(valid)[-1])
            last_points.append((float(x[last]), float(series[last])))

    if series_col and last_points:
        direct_labels(
            ax,
            last_points,
            display_names,
            colors=[
                TEXT_PRIMARY if str(name) == focus else TEXT_SECONDARY
                for name in columns
            ],
        )

    if reference is not None:
        ax.hlines(
            float(reference),
            xmin=x[0],
            xmax=x[-1],
            color=TEXT_MUTED,
            linewidth=1.4,
            zorder=1,
        )
        reference_text = (
            f"{reference_label} {format_rate(reference)}"
            if rate
            else f"{reference_label} {fmt_value(reference)}"
        )
        ax.annotate(
            reference_text,
            xy=(float(x[0]), float(reference)),
            xytext=(2, 6),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=st.preset_size("note"),
            color=TEXT_SECONDARY,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.2},
            zorder=6,
        )

    labels = format_periods(periods)
    step = 1 if len(labels) <= 12 else max(1, len(labels) // 8)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(labels[::step])
    ax.set_xlim(
        -0.4, len(labels) - 1 + (max(0.9, 0.20 * len(labels)) if series_col else 0.4)
    )

    if has_n:
        counts = _wide(work, period_col, series_col, n_col, agg="max")
        count_matrix = (
            _wide_matrix(counts, period_col, series_names)
            if series_col
            else _wide_matrix(counts, period_col)
        )
        finite_counts = np.where(np.isfinite(count_matrix), count_matrix, -np.inf)
        n_values = finite_counts.max(axis=1)
        n_values = np.where(np.isfinite(n_values), n_values, np.nan)
        y_row = -0.16
        ax.text(
            -0.012,
            y_row,
            "n",
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=st.preset_size("note"),
            color=TEXT_SECONDARY,
        )
        for position, count_value in zip(x, n_values, strict=False):
            if np.isfinite(count_value):
                ax.text(
                    position,
                    y_row,
                    fmt_int(count_value),
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="center",
                    fontsize=st.preset_size("note"),
                    color=TEXT_SECONDARY,
                    family=tabular_family(),
                )

    if rate:
        rate_axis(ax, "y", values, name=value_col, ylabel=label)
        ax.set_ylabel(st.rate_label(label), labelpad=9)
    else:
        ax.set_ylabel(label, labelpad=9)
    ax.set_xlabel(xlabel or "", labelpad=40 if has_n and xlabel else 9)

    bounds = [values]
    if has_band and low_values is not None and high_values is not None:
        bounds.extend([low_values, high_values])
    finite = np.concatenate(bounds)
    finite = finite[np.isfinite(finite)]
    if finite.size:
        spread = max(float(np.ptp(finite)), 1e-9)
        low_pad = float(finite.min()) - 0.16 * spread
        high_pad = float(finite.max()) + 0.16 * spread
        if reference is not None:
            low_pad = min(low_pad, float(reference) - 0.04 * spread)
            high_pad = max(high_pad, float(reference) + 0.04 * spread)
        if rate:
            low_pad = max(low_pad, 0.0)
            high_pad = min(high_pad, 1.0)
        ax.set_ylim(low_pad, high_pad)

    focus_index = columns.index(focus) if focus in columns else 0
    focus_values = values[:, focus_index]
    finite_focus = focus_values[np.isfinite(focus_values)]
    if annotate_worst and finite_focus.size >= 3 and len(labels) >= 3:
        worst = int(np.nanargmin(focus_values))
        if 0 < worst < len(labels) - 1:
            worst_value = float(focus_values[worst])
            text = format_rate(worst_value) if rate else fmt_value(worst_value)
            above = worst_value > float(np.nanmedian(focus_values))
            annotate(
                ax,
                f"{worst_label} {text}",
                (x[worst], worst_value),
                (0, 16 if above else -20),
                color=TEXT_SECONDARY,
                ha="center",
                va="bottom" if above else "top",
            )

    if title is None:
        if values.shape[1] == 1:
            first_value = float(
                focus_values[np.flatnonzero(np.isfinite(focus_values))[0]]
            )
            last_value = float(
                focus_values[np.flatnonzero(np.isfinite(focus_values))[-1]]
            )
            delta = last_value - first_value
            verb = _title_verb(delta, 0.002 if rate else 1e-6)
            first_text = format_rate(first_value) if rate else fmt_value(first_value)
            last_text = format_rate(last_value) if rate else fmt_value(last_value)
            title = f"{label} {verb} from {first_text} to {last_text}"
        else:
            last = values[-1]
            finite_last = np.where(np.isfinite(last), last, -np.inf)
            leader_index = int(np.argmax(finite_last))
            leader = display_names[leader_index]
            leader_value = float(last[leader_index])
            leader_text = format_rate(leader_value) if rate else fmt_value(leader_value)
            verb = "leads" if columns[leader_index] == focus else "trails"
            title = f"{leader} {verb} at {leader_text} in {labels[-1]}"
    if subtitle is None:
        period_text = f"{labels[0]} → {labels[-1]}" if labels else ""
        subtitle = f"{len(periods)} periods · {period_text}"
        if has_n:
            subtitle = f"{int(np.nansum(n_values)):,} rows · {subtitle}"
    if footnote is None:
        bits = []
        if has_band:
            bits.append("Band: 95% confidence interval")
        if has_n:
            bits.append("n = rows per period")
        footnote = " · ".join(bits) if bits else FOOTNOTE
    finish(fig, ax, own, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


# -- per-class metrics -----------------------------------------------------


def _metric_columns(metric_cols: Sequence[str] | Mapping[str, str]) -> dict[str, str]:
    if isinstance(metric_cols, Mapping):
        return {str(key): str(value) for key, value in metric_cols.items()}
    return {str(column): pretty(str(column)) for column in metric_cols}


def _is_numeric_like(labels: Sequence[Any]) -> bool:
    for label in labels:
        try:
            float(str(label))
        except (TypeError, ValueError):
            return False
    return True


def plot_per_class_bars(
    df: pl.DataFrame,
    label_col: str,
    metric_cols: Sequence[str] | Mapping[str, str],
    title: str | None = None,
    ax: Axes | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    *,
    highlight: str | None = None,
    ci_cols: Mapping[str, tuple[str, str]] | None = None,
    annotations: Any = None,
    palette: str = "accent",
    xlabel: str | None = None,
) -> Figure:
    """Sorted horizontal bars, one panel per metric, accent on the weakest class."""
    columns = _metric_columns(metric_cols)
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"missing metric columns: {missing}")
    if label_col not in df.columns:
        raise ValueError(f"missing label column: {label_col}")

    work = df[[label_col, *columns]]
    labels = [str(label) for label in work[label_col]]
    first_metric = next(iter(columns))
    if not _is_numeric_like(labels):
        order = np.argsort(-_float_array(work[first_metric]))
        work = work.gather(order)
        labels = [str(label) for label in work[label_col]]
    count = len(work)
    metrics = list(columns)
    rate = _rate(values=work[metrics].to_numpy().astype(float), name=first_metric)

    first_values = _float_array(work[first_metric])
    if highlight is not None and str(highlight) in labels:
        focus_label = str(highlight)
    else:
        focus_label = labels[int(np.nanargmin(first_values))]
    panels = 1 if ax is not None else len(metrics)
    height = max(3.8, 0.44 * count + 2.0) * (1.0 if panels == 1 else 0.62 * panels)
    fig, axes = st.canvas(
        (8.8, height),
        rows=panels,
        cols=1,
        top=0.80 if panels == 1 else 0.82,
        bottom=0.16,
        left=0.20,
        right=0.90 if rate else 0.93,
        hspace=0.55,
    )
    flat = axes.ravel()
    if ax is not None:
        flat = np.array([ax])
    positions = np.arange(count, dtype=float)
    for index, metric in enumerate(metrics[: len(flat)]):
        panel = flat[index]
        axes_style(panel, "x")
        panel.grid(False)
        panel.grid(True, axis="x", color=GRID, linewidth=0.7, zorder=0)
        values = _float_array(work[metric])
        focus_index = (
            labels.index(focus_label)
            if focus_label in labels
            else int(np.nanargmin(values))
        )
        colours = (
            categorical_colors(count)
            if palette == "categorical"
            else accent_colors(count, focus_index)
        )
        st.baseline_zero(panel, "x")
        panel.barh(
            positions,
            values,
            height=0.62,
            color=colours,
            edgecolor=SURFACE,
            linewidth=2.0,
            zorder=3,
        )
        if ci_cols and metric in ci_cols:
            lo_col, hi_col = ci_cols[metric]
            lo = _float_array(work[lo_col])
            hi = _float_array(work[hi_col])
            panel.errorbar(
                values,
                positions,
                xerr=[np.maximum(values - lo, 0), np.maximum(hi - values, 0)],
                fmt="none",
                ecolor=TEXT_SECONDARY,
                elinewidth=1.1,
                capsize=0,
                zorder=4,
            )
        upper_values = values
        if ci_cols and metric in ci_cols:
            upper_values = _float_array(work[ci_cols[metric][1]])
        for position, value, upper in zip(
            positions, values, upper_values, strict=False
        ):
            if not np.isfinite(value):
                continue
            text = format_rate(value) if rate else fmt_value(value, 2)
            _num(
                panel,
                (max(value, upper) if np.isfinite(upper) else value)
                + (0.012 if rate else 0.012 * max(float(np.nanmax(values)), 1.0)),
                position,
                text,
                tier="note",
                color=TEXT_PRIMARY if position == focus_index else TEXT_SECONDARY,
                weight="semibold" if position == focus_index else "normal",
            )
        panel.set_yticks(positions)
        panel.set_yticklabels(labels, fontsize=st.preset_size("body"))
        for tick, label in zip(panel.get_yticklabels(), labels, strict=False):
            if label == focus_label:
                tick.set_color(TEXT_PRIMARY)
                tick.set_fontweight("semibold")
        panel.invert_yaxis()
        panel.set_ylim(count - 0.45, -0.55)
        if rate:
            panel.set_xlim(0, 1.10)
            rate_axis(panel, "x", values, name=metric)
        else:
            finite = values[np.isfinite(values)]
            upper = float(finite.max()) * 1.20 if finite.size else 1.0
            panel.set_xlim(0, upper)
        if panels > 1:
            panel_title(panel, columns[metric])
        if index == len(flat) - 1 or panels == 1:
            panel.set_xlabel(xlabel or ("Score (%)" if rate else "Score"), labelpad=8)

    if title is None:
        weakest_value = (
            float(first_values[labels.index(focus_label)])
            if focus_label in labels
            else float(np.nanmin(first_values))
        )
        text = format_rate(weakest_value) if rate else fmt_value(weakest_value, 2)
        title = f"{columns[first_metric]} is weakest for {_label_text(focus_label)} at {text}"
    if subtitle is None:
        subtitle = f"{count} classes · per-class breakdown"
    if footnote is None:
        footnote = (
            "Bars: one class each · whiskers: 95% confidence interval"
            if ci_cols
            else FOOTNOTE
        )
    frame(fig, title, subtitle, footnote)
    apply_annotations(flat[0], annotations)
    return fig


# -- class distribution ----------------------------------------------------


def plot_class_distribution(
    true_counts: Mapping[str, int],
    pred_counts: Mapping[str, int],
    title: str | None = None,
    ax: Axes | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    *,
    highlight: str | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
) -> Figure:
    """Model bias per class: predicted minus true rows, one accent on the gap.

    The diverging bars answer the question the title asks ("which class is
    over-predicted?"); the absolute class volumes stay in the subtitle, so one
    accent suffices and nothing competes with the story.
    """
    labels = list(true_counts.keys())
    if not labels:
        raise ValueError("true_counts is empty")
    truth = np.array([float(true_counts[label]) for label in labels], dtype=float)
    predicted = np.array(
        [float(pred_counts.get(label, 0)) for label in labels], dtype=float
    )
    deltas = predicted - truth
    order = np.argsort(-deltas)
    labels = [labels[int(index)] for index in order]
    truth = truth[order]
    predicted = predicted[order]
    deltas = deltas[order]
    count = len(labels)
    worst = int(np.argmax(np.abs(deltas)))
    focus = (
        str(highlight)
        if highlight is not None and str(highlight) in labels
        else labels[worst]
    )
    focus_index = labels.index(focus)

    fig, ax, own = setup(
        ax,
        (8.8, max(3.6, 0.52 * count + 2.2)),
        top=0.78,
        bottom=0.17,
        left=0.19,
        right=0.92,
    )
    axes_style(ax, "x")
    ax.grid(False)
    ax.grid(True, axis="x", color=GRID, linewidth=0.7, zorder=0)
    positions = np.arange(count, dtype=float)
    span = max(float(np.abs(deltas).max()), 1.0) * 1.30
    if np.any(deltas > 0) and np.any(deltas < 0):
        low, high = -span, span
    elif np.any(deltas > 0):
        low, high = 0.0, span
    else:
        low, high = -span, 0.0
    ax.barh(
        positions,
        deltas,
        height=0.62,
        color=accent_colors(count, focus_index),
        edgecolor=SURFACE,
        linewidth=2.0,
        zorder=3,
    )
    ax.axvline(0.0, color=TEXT_MUTED, linewidth=1.0, zorder=2)
    for position, delta in zip(positions, deltas, strict=False):
        text = f"{delta:+,.0f} row" + ("" if abs(delta) == 1 else "s")
        inside = abs(delta) > span * 0.18
        if delta >= 0:
            x_text = delta - span * 0.015 if inside else delta + span * 0.015
            align = "right" if inside else "left"
        else:
            x_text = delta + span * 0.015 if inside else delta - span * 0.015
            align = "left" if inside else "right"
        colour = (
            readable_on(ACCENT if position == focus_index else CONTEXT)
            if inside
            else (TEXT_PRIMARY if position == focus_index else TEXT_SECONDARY)
        )
        _num(
            ax,
            x_text,
            position,
            text,
            tier="note",
            ha=align,
            color=colour,
            weight="semibold" if position == focus_index else "normal",
        )
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    for tick, label in zip(ax.get_yticklabels(), labels, strict=False):
        if label == focus:
            tick.set_color(TEXT_PRIMARY)
            tick.set_fontweight("semibold")
    ax.invert_yaxis()
    ax.set_xlim(low, high)
    ax.set_xlabel(xlabel or "Predicted minus true rows", labelpad=9)

    delta = float(deltas[focus_index])
    direction = "over-predicted" if delta > 0 else "under-predicted"
    if title is None:
        if abs(delta) < 0.5:
            title = f"Predicted and true counts agree for {_label_text(focus)}"
        else:
            title = f"{_label_text(focus)} is {direction} by {fmt_int(abs(delta))} rows"
    if subtitle is None:
        subtitle = (
            f"n = {int(truth.sum()):,} rows · {count} classes · "
            f"largest gap {percent(abs(delta) / max(float(truth.sum()), 1))} of rows"
        )
    if footnote is None:
        footnote = (
            "Bars: predicted minus true · accent: the largest gap · values in rows"
        )
    finish(fig, ax, own, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


# -- calibration -----------------------------------------------------------


def plot_reliability_diagram(
    curve_df: pl.DataFrame,
    ece: float | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    *,
    annotations: Any = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    show_histogram: bool = False,
) -> Figure:
    """Observed frequency against predicted probability, with the perfect line.

    x is the mean predicted probability of the bin, y the observed frequency of
    the correct label in that bin.  A perfectly calibrated model sits on the
    dashed diagonal; a miscalibrated one bends above or below it.  The sample
    histogram below is opt-in: the finding lives in the curve, not the volume.
    """
    required = {"bin_lo", "bin_hi", "confidence", "accuracy"}
    missing = required - set(curve_df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if curve_df.is_empty():
        raise ValueError("curve_df is empty")
    curve = curve_df
    if "count" not in curve.columns:
        curve = curve.with_columns(pl.lit(1).alias("count"))
    confidence = _float_array(curve["confidence"])
    accuracy = _float_array(curve["accuracy"])
    counts = _float_array(curve["count"])
    bin_lo = _float_array(curve["bin_lo"])
    bin_hi = _float_array(curve["bin_hi"])
    widths = np.maximum(bin_hi - bin_lo, 0.04)
    centres = (bin_lo + bin_hi) / 2
    observed = np.isfinite(confidence) & np.isfinite(accuracy) & (counts > 0)
    if not observed.any():
        raise ValueError("curve_df has no non-empty bin")
    observed_counts = np.maximum(counts[observed], 1.0)

    ensure_style()
    if show_histogram:
        fig, axes = st.canvas(
            (7.8, 8.0),
            rows=2,
            cols=1,
            height_ratios=(3.1, 1.0),
            top=0.79,
            bottom=0.12,
            left=0.12,
            right=0.955,
            hspace=0.24,
        )
        main, hist = axes[0, 0], axes[1, 0]
        axes_style(hist, "y")
    else:
        fig, main, _own = setup(
            None, (6.9, 6.4), top=0.80, bottom=0.13, left=0.12, right=0.965
        )
        hist = None
    axes_style(main, "y")

    main.plot(
        [0, 1],
        [0, 1],
        color=TEXT_MUTED,
        linewidth=1.1,
        linestyle=(0, (4, 3)),
        zorder=1,
    )
    main.annotate(
        "Perfect calibration",
        xy=(0.02, 0.97),
        xytext=(6, -10),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=st.preset_size("note"),
        color=TEXT_SECONDARY,
    )
    gap_bottom = np.minimum(confidence[observed], accuracy[observed])
    gap_height = accuracy[observed] - confidence[observed]
    main.bar(
        centres[observed],
        gap_height,
        bottom=gap_bottom,
        width=widths[observed] * 0.58,
        color=ACCENT,
        alpha=0.20,
        edgecolor="none",
        zorder=2,
    )
    main.plot(
        confidence[observed],
        accuracy[observed],
        color=ACCENT,
        linewidth=2.1,
        marker="o",
        markersize=5.5,
        markerfacecolor=SURFACE,
        markeredgecolor=ACCENT,
        markeredgewidth=1.7,
        zorder=4,
    )
    main.set_xlim(0, 1)
    main.set_ylim(0, 1.0)
    percent_axis(main, "both", values=[0, 1])
    main.set_ylabel(ylabel or "Observed frequency (%)", labelpad=9)
    if not show_histogram:
        main.set_xlabel(xlabel or "Predicted probability (%)", labelpad=9)
    else:
        main.tick_params(axis="x", labelbottom=False)

    weighted_gap = float(
        np.average(accuracy[observed] - confidence[observed], weights=observed_counts)
    )
    largest = int(np.argmax(np.abs(gap_height)))
    worst_conf = float(centres[observed][largest])
    worst_acc = float(accuracy[observed][largest])
    if abs(gap_height[largest]) >= 0.02:
        annotate(
            main,
            f"{percent(worst_conf, 0)} → {percent(worst_acc, 0)}",
            (worst_conf, worst_acc),
            (10, -18) if gap_height[largest] else (10, 18),
            color=TEXT_SECONDARY,
            ha="left",
            va="top" if gap_height[largest] else "bottom",
        )

    if hist is not None:
        hist.bar(
            centres,
            counts,
            width=widths * 0.78,
            color=CONTEXT,
            edgecolor=SURFACE,
            linewidth=1.6,
            zorder=3,
        )
        hist.set_ylabel("Samples", labelpad=9)
        hist.set_xlabel(xlabel or "Predicted probability (%)", labelpad=9)
        percent_axis(hist, "x", values=[0, 1])
        hist.set_xlim(0, 1)
        hist.tick_params(axis="x", labelbottom=True)

    size = int(counts.sum())
    max_gap = float(np.max(np.abs(gap_height)))
    if title is None:
        if max_gap < 0.03:
            title = "Observed frequency sits on the perfect-calibration line"
        else:
            direction = "below" if gap_height[largest] < 0 else "above"
            title = (
                f"Observed frequency misses the line by up to {percent(max_gap, 0)}, "
                f"{direction} it"
            )
    if subtitle is None:
        ece_bits = f"ECE {percent(ece)} · " if ece is not None else ""
        subtitle = (
            f"{ece_bits}n = {size:,} rows · {int(observed.sum())} confidence bins · "
            f"mean gap {st.points(weighted_gap)}"
        )
    frame(fig, title, subtitle, footnote)
    apply_annotations(main, annotations)
    return fig


# -- conformal -------------------------------------------------------------


def plot_coverage_curve(
    df: pl.DataFrame,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    *,
    annotations: Any = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    show_set_size: bool = False,
) -> Figure:
    """Empirical coverage against nominal level, with the perfect line.

    Both axes run from 0 to 100 %.  A perfectly valid conformal predictor sits
    on the diagonal: what it promises is what it delivers.  A curve above the
    diagonal over-covers (sets too large); below, it under-covers.  The mean
    set size is reported in the subtitle; its own panel is opt-in.
    """
    required = {"level", "coverage", "mean_set_size"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    curve = df.sort("level", nulls_last=True)
    levels = _float_array(curve["level"])
    coverage = np.clip(_float_array(curve["coverage"]), 0.0, 1.0)
    sizes = _float_array(curve["mean_set_size"])
    if levels.size == 0:
        raise ValueError("df is empty")

    ensure_style()
    if show_set_size:
        fig, axes = st.canvas(
            (8.4, 7.6),
            rows=2,
            cols=1,
            height_ratios=(1.35, 1.0),
            top=0.79,
            bottom=0.12,
            left=0.11,
            right=0.955,
            hspace=0.30,
        )
        top, bottom = axes[0, 0], axes[1, 0]
        axes_style(bottom, "y")
    else:
        fig, top, _own = setup(
            None, (6.9, 6.4), top=0.80, bottom=0.13, left=0.12, right=0.965
        )
        bottom = None
    axes_style(top, "y")

    top.plot(
        [0, 1],
        [0, 1],
        color=TEXT_MUTED,
        linewidth=1.1,
        linestyle=(0, (4, 3)),
        zorder=1,
    )
    top.annotate(
        "Perfect coverage",
        xy=(0.02, 0.97),
        xytext=(6, -10),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=st.preset_size("note"),
        color=TEXT_SECONDARY,
    )
    top.fill_between(
        levels, levels, coverage, color=ACCENT, alpha=0.12, linewidth=0, zorder=2
    )
    top.plot(
        levels,
        coverage,
        color=ACCENT,
        linewidth=2.1,
        marker="o",
        markersize=5.5,
        markerfacecolor=SURFACE,
        markeredgecolor=ACCENT,
        markeredgewidth=1.7,
        zorder=4,
    )
    top.set_ylabel(ylabel or "Empirical coverage (%)", labelpad=9)
    top.set_ylim(0.0, 1.0)
    top.set_xlim(0.0, 1.0)
    percent_axis(top, "both", values=[0, 1])
    if bottom is None:
        top.set_xlabel(xlabel or "Nominal coverage level (%)", labelpad=9)
    else:
        top.tick_params(axis="x", labelbottom=False)
        top.set_xlabel("")

    if bottom is not None:
        bottom.plot(
            levels,
            sizes,
            color=ACCENT,
            linewidth=2.1,
            marker="o",
            markersize=5.5,
            markerfacecolor=SURFACE,
            markeredgecolor=ACCENT,
            markeredgewidth=1.7,
            zorder=4,
        )
        bottom.set_ylabel("Mean set size (labels)", labelpad=9)
        bottom.set_xlabel(xlabel or "Nominal coverage level (%)", labelpad=9)
        bottom.set_ylim(0, float(sizes.max()) * 1.22 if sizes.size else 1.0)
        percent_axis(bottom, "x", values=levels)
        bottom.set_xlim(0.0, 1.0)
        for position, value in (
            (float(levels[0]), float(sizes[0])),
            (float(levels[-1]), float(sizes[-1])),
        ):
            bottom.annotate(
                f"{value:.2f}",
                xy=(position, value),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=st.preset_size("note"),
                color=TEXT_SECONDARY,
                family=tabular_family(),
            )

    deviation = float(np.max(np.abs(coverage - levels)))
    worst = int(np.argmax(np.abs(coverage - levels)))
    if abs(coverage[worst] - levels[worst]) >= 0.03:
        annotate(
            top,
            f"{percent(levels[worst], 0)} target → {percent(coverage[worst], 0)}",
            (float(levels[worst]), float(coverage[worst])),
            (10, -18),
            color=TEXT_SECONDARY,
            ha="left",
            va="top",
        )
    if title is None:
        if deviation <= 0.05:
            title = f"Empirical coverage stays within {deviation * 100:.1f} points of nominal"
        else:
            direction = "above" if coverage[worst] > levels[worst] else "below"
            title = (
                f"Empirical coverage sits {deviation * 100:.1f} points {direction} "
                f"the perfect line"
            )
    if subtitle is None:
        subtitle = (
            f"{len(levels)} target levels · mean set size {sizes.mean():.2f} labels · "
            f"worst miss {st.points(coverage[worst] - levels[worst])}"
        )
    frame(fig, title, subtitle, footnote)
    apply_annotations(top, annotations)
    return fig


def plot_set_size_hist(
    sizes: Sequence[int] | np.ndarray | pl.Series,
    title: str | None = None,
    ax: Axes | None = None,
    *,
    subtitle: str | None = None,
    footnote: str | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> Figure:
    """Histogram of prediction-set sizes with the median bar in accent."""
    values = np.asarray(sizes, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("sizes is empty")
    maximum = int(values.max())
    support = maximum + 1
    counts = np.bincount(values.astype(int), minlength=support)
    median = float(np.median(values))
    mean = float(values.mean())

    fig, ax, own = setup(ax, (8.2, 5.0), top=0.78, bottom=0.17, left=0.10, right=0.96)
    axes_style(ax, "y")
    positions = np.arange(support, dtype=float)
    st.baseline_zero(ax, "y")
    median_index = int(np.clip(round(median), 0, support - 1))
    colours = accent_colors(support, median_index)
    ax.bar(
        positions,
        counts,
        width=0.78,
        color=colours,
        edgecolor=SURFACE,
        linewidth=2.0,
        zorder=3,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels([str(int(position)) for position in positions])
    ax.set_xlabel(xlabel or "Set size (number of labels)", labelpad=9)
    ax.set_ylabel(ylabel or "Predictions", labelpad=9)
    ax.set_xlim(-0.6, support - 0.4)
    ax.set_ylim(0, float(counts.max()) * 1.20)

    ax.axvline(
        median,
        color=TEXT_MUTED,
        linewidth=1.1,
        linestyle=(0, (4, 3)),
        zorder=4,
    )
    if support <= 12:
        for position, count in zip(positions, counts, strict=False):
            if count > 0:
                label = (
                    f"median {median:g} · {fmt_int(count)}"
                    if int(position) == median_index
                    else fmt_int(count)
                )
                _num(
                    ax,
                    position,
                    count + float(counts.max()) * 0.015,
                    label,
                    tier="note",
                    ha="center",
                    va="bottom",
                    color=TEXT_PRIMARY
                    if int(position) == median_index
                    else TEXT_SECONDARY,
                    weight="semibold" if int(position) == median_index else "normal",
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.0},
                    zorder=6,
                )

    if title is None:
        plural = "" if median == 1 else "s"
        title = f"Half of the prediction sets hold {median:g} label{plural} or fewer"
    if subtitle is None:
        empty_rate = float((values == 0).mean())
        subtitle = (
            f"n = {values.size:,} sets · mean {mean:.2f} · empty {percent(empty_rate)}"
        )
    if footnote is None:
        footnote = "Set size = number of labels kept at the target coverage"
    finish(fig, ax, own, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


# -- runs ------------------------------------------------------------------


def _series_role(name: str) -> str:
    lowered = str(name).lower()
    if any(word in lowered for word in ("train", "learn", "insample", "in_sample")):
        return "train"
    if any(word in lowered for word in ("valid", "val/", "eval", "test", "holdout")):
        return "valid"
    return "other"


def plot_learning_curve(
    history: Mapping[str, Sequence[tuple[int, float]]],
    best_step: int | None = None,
    title: str | None = None,
    ylabel: str | None = None,
    ax: Axes | None = None,
    *,
    subtitle: str | None = None,
    footnote: str | None = None,
    highlight: str | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
) -> Figure:
    """Training curves: train in grey, validation in accent, best step marked."""
    if not history:
        raise ValueError("history is empty")
    series_names = list(history.keys())
    all_values = np.array(
        [value for points in history.values() for _, value in points], dtype=float
    )
    if all_values.size == 0:
        raise ValueError("history has no points")
    rate = _rate(values=all_values, name=ylabel or "", ylabel=ylabel)

    valid_names = [name for name in series_names if _series_role(name) == "valid"]
    focus = (
        str(highlight)
        if highlight is not None and str(highlight) in series_names
        else valid_names[0]
        if valid_names
        else series_names[0]
    )

    fig, ax, own = setup(ax, (8.8, 5.4), top=0.78, bottom=0.16, left=0.10, right=0.86)
    axes_style(ax, "y")
    last_points: list[tuple[float, float]] = []
    last_labels: list[str] = []
    for name in series_names:
        points = sorted(history[name])
        steps = np.array([step for step, _ in points], dtype=float)
        values = np.array([value for _, value in points], dtype=float)
        is_focus = str(name) == focus
        colour = ACCENT if is_focus else CONTEXT
        ax.plot(
            steps,
            values,
            color=colour,
            linewidth=2.2 if is_focus else 1.9,
            marker="o" if len(points) <= 30 else None,
            markersize=4.8,
            markerfacecolor=SURFACE,
            markeredgecolor=colour,
            markeredgewidth=1.5,
            zorder=5 if is_focus else 4,
        )
        last_points.append((float(steps[-1]), float(values[-1])))
        last_labels.append(pretty(str(name)))

    direct_labels(
        ax,
        last_points,
        last_labels,
        colors=[
            TEXT_PRIMARY if label == pretty(focus) else TEXT_SECONDARY
            for label in last_labels
        ],
    )

    best_x: float | None = None
    if best_step is not None:
        points = sorted(history[focus])
        steps = np.array([step for step, _ in points], dtype=float)
        values = np.array([value for _, value in points], dtype=float)
        position = int(np.argmin(np.abs(steps - float(best_step))))
        best_x = float(steps[position])
        best_y = float(values[position])
        ax.axvline(
            best_x,
            color=TEXT_MUTED,
            linewidth=1.1,
            linestyle=(0, (4, 3)),
            zorder=2,
        )
        ax.plot(
            [best_x],
            [best_y],
            marker="o",
            markersize=8,
            markerfacecolor=ACCENT,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            zorder=7,
        )
        ax.annotate(
            f"best step {int(best_x)}",
            xy=(best_x, best_y),
            xytext=(10, -18),
            textcoords="offset points",
            fontsize=st.preset_size("note"),
            color=TEXT_SECONDARY,
            va="top",
        )

    top = float(np.nanmax(all_values))
    bottom = float(np.nanmin(all_values))
    pad = 0.16 * max(top - bottom, 1e-9)
    ax.set_ylim(bottom - pad, top + pad)
    if rate:
        rate_axis(ax, "y", all_values, name=ylabel or "", ylabel=ylabel)
        ax.set_ylabel(st.rate_label(ylabel or "Metric"), labelpad=9)
    else:
        ax.set_ylabel(ylabel or "Metric", labelpad=9)
    ax.set_xlabel(xlabel or "Step", labelpad=9)
    if best_x is None:
        x_max = max(point[0] for point in last_points)
        ax.set_xlim(right=x_max + max(x_max * 0.18, 1.0))

    monitor = focus
    monitor_name = pretty(monitor)
    monitor_points = sorted(history[monitor])
    if best_step is not None:
        focus_point = min(monitor_points, key=lambda point: abs(point[0] - best_step))
    else:
        focus_point = monitor_points[-1]
    if title is None:
        value_text = (
            format_rate(focus_point[1]) if rate else fmt_value(float(focus_point[1]))
        )
        if best_step is not None:
            title = (
                f"{monitor_name} peaks at {value_text} at step {int(focus_point[0])}"
            )
        else:
            title = (
                f"{monitor_name} ends at {value_text} after {int(focus_point[0])} steps"
            )
    if subtitle is None:
        subtitle = f"{len(series_names)} series · {len(all_values)} logged points"
    if footnote is None:
        footnote = "Grey: training · accent: validation · each point is one logged step"
    finish(fig, ax, own, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


def plot_leaderboard(
    df: pl.DataFrame,
    name_col: str,
    value_col: str,
    highlight: str | None = None,
    title: str | None = None,
    ax: Axes | None = None,
    *,
    subtitle: str | None = None,
    footnote: str | None = None,
    lower_is_better: bool = False,
    ci_cols: tuple[str, str] | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
) -> Figure:
    """Sorted horizontal bars of runs, one accent on the run the title names."""
    for column in (name_col, value_col):
        if column not in df.columns:
            raise ValueError(f"missing column: {column}")
    work = df[[name_col, value_col] + (list(ci_cols) if ci_cols else [])].drop_nulls()
    if work.is_empty():
        raise ValueError("df is empty")
    work = work.sort(value_col, nulls_last=True)
    names = [str(name) for name in work[name_col]]
    values = _float_array(work[value_col])
    rate = _rate(values=values, name=value_col)
    best_index = int(np.argmin(values) if lower_is_better else np.argmax(values))
    best_name = names[best_index]
    focus = (
        str(highlight)
        if highlight is not None and str(highlight) in names
        else best_name
    )
    focus_index = names.index(focus)
    count = len(work)

    fig, ax, own = setup(
        ax,
        (8.6, max(3.4, 0.38 * count + 2.0)),
        top=0.80,
        bottom=0.15,
        left=0.28,
        right=0.88,
    )
    axes_style(ax, "x")
    ax.grid(False)
    ax.grid(True, axis="x", color=GRID, linewidth=0.7, zorder=0)
    positions = np.arange(count, dtype=float)
    colours = accent_colors(count, focus_index)
    ax.barh(
        positions,
        values,
        height=0.66,
        color=colours,
        edgecolor=SURFACE,
        linewidth=2.0,
        zorder=3,
    )
    if ci_cols:
        lo = _float_array(work[ci_cols[0]])
        hi = _float_array(work[ci_cols[1]])
        ax.errorbar(
            values,
            positions,
            xerr=[np.maximum(values - lo, 0), np.maximum(hi - values, 0)],
            fmt="none",
            ecolor=TEXT_SECONDARY,
            elinewidth=1.1,
            capsize=0,
            zorder=4,
        )
    ax.set_yticks(positions)
    ax.set_yticklabels(names)
    for tick, name in zip(ax.get_yticklabels(), names, strict=False):
        if name == focus:
            tick.set_color(TEXT_PRIMARY)
            tick.set_fontweight("semibold")
        else:
            tick.set_color(TEXT_SECONDARY)
    upper_values = values
    if ci_cols:
        upper_values = _float_array(work[ci_cols[1]])
    for position, value, upper in zip(positions, values, upper_values, strict=False):
        text = format_rate(value) if rate else fmt_value(value)
        anchor = max(value, upper) if np.isfinite(upper) else value
        _num(
            ax,
            anchor + float(np.nanmax(values)) * 0.015,
            position,
            text,
            tier="note",
            color=TEXT_PRIMARY if position == focus_index else TEXT_SECONDARY,
            weight="semibold" if position == focus_index else "normal",
        )
    st.baseline_zero(ax, "x")
    ax.set_xlim(0, float(np.nanmax(values)) * 1.16)
    if rate:
        rate_axis(ax, "x", values, name=value_col)
    ax.set_xlabel(
        xlabel or (f"{pretty(value_col)} (%)" if rate else pretty(value_col)),
        labelpad=9,
    )

    direction = "lower is better" if lower_is_better else "higher is better"
    if title is None:
        focus_value = float(values[focus_index])
        focus_text = format_rate(focus_value) if rate else fmt_value(focus_value)
        best_value = float(values[best_index])
        best_text = format_rate(best_value) if rate else fmt_value(best_value)
        if focus == best_name:
            title = f"{focus} leads the board at {focus_text}"
        else:
            title = f"{focus} scores {focus_text}; {best_name} leads at {best_text}"
    if subtitle is None:
        subtitle = f"{count} runs · highlighted: {focus}"
    if footnote is None:
        footnote = f"Bars: one run each · {direction}"
    finish(fig, ax, own, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


def plot_stacked_share(
    df: pl.DataFrame,
    category_col: str,
    part_col: str,
    value_col: str,
    title: str | None = None,
    ax: Axes | None = None,
    *,
    subtitle: str | None = None,
    footnote: str | None = None,
    palette: str = "categorical",
    highlight: str | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
) -> Figure:
    """100 % stacked horizontal bars: part shares inside each category.

    The categories are the message here, so the full categorical order is the
    default; pass ``palette="accent"`` to force the accent-plus-grey mode.
    """
    for column in (category_col, part_col, value_col):
        if column not in df.columns:
            raise ValueError(f"missing column: {column}")
    work = df[[category_col, part_col, value_col]]
    categories = work[category_col].unique(maintain_order=True).to_list()
    parts = (
        work.group_by(part_col)
        .agg(pl.col(value_col).sum().alias("__total__"))
        .sort("__total__", descending=True)
        .get_column(part_col)
        .to_list()
    )
    grouped = work.group_by([category_col, part_col]).agg(
        pl.col(value_col).sum().alias("__total__")
    )
    category_positions = {value: index for index, value in enumerate(categories)}
    part_positions = {value: index for index, value in enumerate(parts)}
    matrix = np.zeros((len(categories), len(parts)), dtype=float)
    for category, part, total in grouped.select(
        category_col, part_col, "__total__"
    ).iter_rows():
        if category in category_positions and part in part_positions:
            matrix[category_positions[category], part_positions[part]] = float(total)
    totals = matrix.sum(axis=1)
    shares = np.divide(
        matrix,
        totals[:, None],
        out=np.zeros_like(matrix),
        where=totals[:, None] > 0,
    )
    colours = (
        categorical_colors(len(parts))
        if palette == "categorical"
        else accent_colors(len(parts), 0)
    )
    count = len(categories)

    fig, ax, own = setup(
        ax,
        (8.8, max(3.8, 0.48 * count + 2.3)),
        top=0.76,
        bottom=0.16,
        left=0.19,
        right=0.96,
    )
    axes_style(ax, "x")
    ax.grid(False)
    ax.grid(True, axis="x", color=GRID, linewidth=0.7, zorder=0)
    positions = np.arange(count, dtype=float)
    st.baseline_zero(ax, "x")
    left = np.zeros(count, dtype=float)
    for index, part in enumerate(parts):
        segment = shares[:, index]
        ax.barh(
            positions,
            segment,
            left=left,
            height=0.70,
            color=colours[index],
            edgecolor=SURFACE,
            linewidth=2.0,
            zorder=3,
        )
        for position, (start, width) in enumerate(zip(left, segment, strict=False)):
            if width >= 0.12 and str(part) != str(parts[0]):
                label = f"{part} {percent(width, 0)}"
            elif width >= 0.06:
                label = percent(width, 0)
            else:
                label = ""
            if label:
                _num(
                    ax,
                    start + width / 2,
                    position,
                    label,
                    tier="note",
                    color=readable_on(colours[index]),
                    ha="center",
                )
        left = left + segment
    ax.set_yticks(positions)
    ax.set_yticklabels([str(category) for category in categories])
    for tick, category in zip(ax.get_yticklabels(), categories, strict=False):
        if highlight is not None and str(category) == str(highlight):
            tick.set_color(TEXT_PRIMARY)
            tick.set_fontweight("semibold")
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    percent_axis(ax, "x", values=[0, 1])
    ax.set_xlabel(xlabel or "Share of rows (%)", labelpad=9)
    if len(parts) >= 2:
        handles = [
            Patch(facecolor=colours[index], edgecolor="none", label=str(part))
            for index, part in enumerate(parts)
        ]
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.01),
            ncol=min(len(parts), 5),
            frameon=False,
            fontsize=st.preset_size("note"),
        )

    overall = matrix.sum(axis=0) / max(float(matrix.sum()), 1e-9)
    top_part = str(parts[int(np.argmax(overall))])
    if title is None:
        title = f"{_label_text(top_part)} holds {percent(overall.max(), 0)} of all rows"
    if subtitle is None:
        subtitle = (
            f"n = {int(totals.sum()):,} rows · {count} categories · {len(parts)} parts"
        )
    if footnote is None:
        footnote = "Bars: 100 % of each category · segments stacked by overall share"
    finish(fig, ax, own, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


# -- dataset diff ----------------------------------------------------------


def _diff_target(
    summary: DiffSummary,
) -> tuple[list[str], np.ndarray, np.ndarray] | None:
    """Parse ``target_distribution`` defensively into (labels, base, head)."""
    distribution = summary.target_distribution or {}
    if not distribution:
        return None
    first = next(iter(distribution.values()), None)
    if not isinstance(first, Mapping):
        return None
    labels = [str(label) for label in distribution]
    if {"base", "head"} <= set(labels):
        base_map = distribution.get("base") or {}
        head_map = distribution.get("head") or {}
        if isinstance(base_map, Mapping) and isinstance(head_map, Mapping):
            classes = list(dict.fromkeys([*base_map.keys(), *head_map.keys()]))
            return (
                [str(item) for item in classes],
                np.array([float(base_map.get(item, 0)) for item in classes]),
                np.array([float(head_map.get(item, 0)) for item in classes]),
            )
        return None
    if {"base", "head"} <= set(first.keys()):
        base = np.array([float(row.get("base", 0)) for row in distribution.values()])
        head = np.array([float(row.get("head", 0)) for row in distribution.values()])
        return labels, base, head
    return None


def _empty_panel(ax: Axes, text: str) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(
        0.0,
        0.5,
        text,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=st.preset_size("body"),
        color=TEXT_SECONDARY,
    )


def plot_dataset_diff(
    summary: DiffSummary,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    annotations: Any = None,
) -> Figure:
    """Row deltas, per-column changes and the target shift of a dataset diff."""
    ensure_style()
    target = _diff_target(summary)
    rows = 2 if target else 1
    fig = plt.figure(figsize=st.figsize(11.6, 7.6 if target else 5.6))
    grid = fig.add_gridspec(
        rows,
        2,
        top=0.77,
        bottom=0.13,
        left=0.14,
        right=0.965,
        wspace=0.42,
        hspace=0.50,
    )
    delta_ax = fig.add_subplot(grid[0, 0])
    column_ax = fig.add_subplot(grid[0, 1])
    total_base = max(summary.rows_base, 1)

    axes_style(delta_ax, "x")
    delta_ax.grid(False)
    delta_ax.grid(True, axis="x", color=GRID, linewidth=0.7, zorder=0)
    changes = [
        ("Added", summary.added),
        ("Removed", summary.removed),
        ("Changed", summary.changed),
    ]
    positions = np.arange(len(changes), dtype=float)
    values = np.array([value for _, value in changes], dtype=float)
    top_value = float(values.max()) if values.size else 0.0
    if top_value > 0:
        st.baseline_zero(delta_ax, "x")
        focus = int(np.argmax(values))
        delta_ax.barh(
            positions,
            values,
            height=0.60,
            color=accent_colors(len(changes), focus),
            edgecolor=SURFACE,
            linewidth=2.0,
            zorder=3,
        )
        delta_ax.set_yticks(positions)
        delta_ax.set_yticklabels([name for name, _ in changes])
        delta_ax.invert_yaxis()
        delta_ax.set_xlim(0, top_value * 1.25)
        for position, value in zip(positions, values, strict=False):
            _num(
                delta_ax,
                value + top_value * 0.015,
                position,
                fmt_int(value),
                tier="note",
                color=TEXT_PRIMARY if position == focus else TEXT_SECONDARY,
            )
        delta_ax.set_xlabel("Rows", labelpad=7)
    else:
        _empty_panel(delta_ax, "No rows added, removed or changed")
    unchanged_share = summary.unchanged / total_base if total_base else 0.0
    if top_value > 0:
        delta_ax.text(
            0.99,
            0.04,
            f"unchanged {summary.unchanged:,} ({percent(unchanged_share)})",
            transform=delta_ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=st.preset_size("note"),
            color=TEXT_SECONDARY,
        )
    panel_title(delta_ax, "Row changes")

    axes_style(column_ax, "x")
    column_ax.grid(False)
    column_ax.grid(True, axis="x", color=GRID, linewidth=0.7, zorder=0)
    changed_columns = sorted(
        summary.changed_by_column.items(), key=lambda item: item[1], reverse=True
    )[:10]
    if changed_columns:
        names = [name for name, _ in changed_columns][::-1]
        counts = np.array([count for _, count in changed_columns][::-1], dtype=float)
        column_positions = np.arange(len(names), dtype=float)
        focus = int(np.argmax(counts))
        st.baseline_zero(column_ax, "x")
        column_ax.barh(
            column_positions,
            counts,
            height=0.62,
            color=accent_colors(len(names), focus),
            edgecolor=SURFACE,
            linewidth=2.0,
            zorder=3,
        )
        column_ax.set_yticks(column_positions)
        column_ax.set_yticklabels(names)
        column_ax.set_xlim(0, float(counts.max()) * 1.25)
        for position, value in zip(column_positions, counts, strict=False):
            _num(
                column_ax,
                value + float(counts.max()) * 0.015,
                position,
                fmt_int(value),
                tier="note",
                color=TEXT_PRIMARY if position == focus else TEXT_SECONDARY,
            )
        column_ax.set_xlabel("Changed values", labelpad=7)
    else:
        _empty_panel(column_ax, "No per-column change recorded")
    panel_title(column_ax, "Most changed columns")

    target_ax = None
    if target:
        target_ax = fig.add_subplot(grid[1, :])
        axes_style(target_ax, "y")
        st.baseline_zero(target_ax, "y")
        labels, base, head = target
        positions = np.arange(len(labels), dtype=float)
        width = 0.36
        target_ax.bar(
            positions - width / 2,
            base,
            width=width,
            color=CONTEXT,
            edgecolor=SURFACE,
            linewidth=2.0,
            zorder=3,
        )
        target_ax.bar(
            positions + width / 2,
            head,
            width=width,
            color=ACCENT,
            edgecolor=SURFACE,
            linewidth=2.0,
            zorder=3,
        )
        target_ax.set_xticks(positions)
        target_ax.set_xticklabels(labels)
        rotate_labels_if_needed(target_ax, labels)
        target_ax.set_ylabel("Rows", labelpad=9)
        target_ax.set_xlim(-0.6, len(labels) - 0.4)
        top = float(max(base.max(), head.max())) if base.size else 1.0
        target_ax.set_ylim(0, top * 1.20)
        if len(labels):
            _num(
                target_ax,
                positions[0] - width / 2,
                top * 1.08,
                "Base",
                tier="note",
                ha="center",
            )
            _num(
                target_ax,
                positions[0] + width / 2,
                top * 1.08,
                "Head",
                tier="note",
                ha="center",
                color=TEXT_PRIMARY,
            )
        panel_title(target_ax, "Target distribution: base vs head")

    schema_bits = []
    if summary.columns_added:
        schema_bits.append("+" + ", ".join(summary.columns_added))
    if summary.columns_removed:
        schema_bits.append("-" + ", ".join(summary.columns_removed))
    if summary.dtype_changes:
        schema_bits.append(
            "~"
            + ", ".join(
                f"{name}: {change}" for name, change in summary.dtype_changes.items()
            )
        )
    mode = "keyed diff" if summary.keyed else "row-multiset diff"
    default_subtitle = (
        f"{summary.base} → {summary.head} · {mode} · "
        f"{summary.rows_base:,} → {summary.rows_head:,} rows"
    )
    if schema_bits:
        default_subtitle = default_subtitle + " · schema " + " ".join(schema_bits)
    if title is None:
        if summary.added == 0 and summary.removed == 0 and summary.changed == 0:
            title = f"No row change between {summary.base} and {summary.head}"
        else:
            title = (
                f"Head adds {summary.added:,} rows, removes {summary.removed:,} "
                f"and changes {summary.changed:,}"
            )
    if footnote is None:
        footnote = (
            "Accent: the largest change in each panel · unchanged rows stay hidden"
        )
    frame(fig, title, subtitle or default_subtitle, footnote)
    if target_ax is not None:
        apply_annotations(target_ax, annotations)
    else:
        apply_annotations(delta_ax, annotations)
    return fig


# -- checkpoint benchmark --------------------------------------------------


def plot_checkpoint_benchmark(
    df: pl.DataFrame,
    label_col: str,
    metric_cols: Sequence[str],
    title: str | None = None,
    highlight: str | None = None,
    lower_is_better: bool | Mapping[str, bool] = True,
    subtitle: str | None = None,
    *,
    footnote: str | None = None,
    annotations: Any = None,
) -> Figure:
    """Small multiples: one bar panel per metric, best checkpoint highlighted.

    Checkpoints are sorted once on the first metric so every panel shares the
    same row order; each panel accents its own best value and states the
    direction in its panel title.
    """
    for column in (label_col, *metric_cols):
        if column not in df.columns:
            raise ValueError(f"missing column: {column}")
    if not metric_cols:
        raise ValueError("metric_cols is empty")
    work = df[[label_col, *metric_cols]]
    work = work.drop_nulls(subset=[label_col])
    if work.is_empty():
        raise ValueError("df is empty")

    def direction(metric: str) -> bool:
        if isinstance(lower_is_better, Mapping):
            return bool(lower_is_better.get(metric, True))
        return bool(lower_is_better)

    first = _float_array(work[metric_cols[0]])
    order = np.argsort(first if direction(metric_cols[0]) else -first)
    work = work.gather(order)
    first = first[order]
    labels = [str(value) for value in work[label_col]]
    count = len(labels)
    panels = len(metric_cols)
    ensure_style()
    fig, axes = st.canvas(
        (max(7.6, 3.5 * panels + 1.8), max(4.4, 0.38 * count + 2.6)),
        rows=1,
        cols=panels,
        top=0.74,
        bottom=0.24,
        left=0.20,
        right=0.975,
        wspace=0.40,
    )
    positions = np.arange(count, dtype=float)
    for index, metric in enumerate(metric_cols):
        panel = axes[0, index]
        axes_style(panel, "x")
        panel.grid(False)
        panel.grid(True, axis="x", color=GRID, linewidth=0.7, zorder=0)
        values = _float_array(work[metric])
        finite = np.isfinite(values)
        lower = direction(metric)
        best_index = int(np.nanargmin(values) if lower else np.nanargmax(values))
        rate = _rate(values=values, name=metric)
        st.baseline_zero(panel, "x")
        panel.barh(
            positions,
            np.nan_to_num(values, nan=0.0),
            height=0.62,
            color=accent_colors(count, best_index),
            edgecolor=SURFACE,
            linewidth=2.0,
            zorder=3,
        )
        finite_values = values[finite]
        span = float(np.nanmax(finite_values)) if finite_values.size else 1.0
        for position, value in enumerate(values):
            if not finite[position]:
                continue
            text = format_rate(value) if rate else fmt_value(value, 2)
            _num(
                panel,
                value + span * 0.018,
                position,
                text,
                tier="note",
                color=TEXT_PRIMARY if position == best_index else TEXT_SECONDARY,
                weight="semibold" if position == best_index else "normal",
            )
        panel.set_yticks(positions)
        panel.set_yticklabels(labels if index == 0 else [])
        for tick, label in zip(panel.get_yticklabels(), labels, strict=False):
            if highlight is not None and label == str(highlight):
                tick.set_fontweight("semibold")
                tick.set_color(TEXT_PRIMARY)
        panel.invert_yaxis()
        panel.set_ylim(count - 0.45, -0.55)
        if rate:
            panel.set_xlim(0, 1.12)
            rate_axis(panel, "x", values, name=metric)
            panel.set_xlabel("%", labelpad=8)
        else:
            panel.set_xlim(
                0, float(np.nanmax(finite_values)) * 1.24 if finite_values.size else 1.0
            )
            panel.set_xlabel("")
        panel_title(
            panel, f"{pretty(metric)} · {'lower' if lower else 'higher'} is better"
        )

    best_label = labels[
        int(np.nanargmin(first) if direction(metric_cols[0]) else np.nanargmax(first))
    ]
    if title is None:
        verb = "is lowest on" if direction(metric_cols[0]) else "leads on"
        title = (
            f"{best_label} {verb} {pretty(metric_cols[0])} across {count} checkpoints"
        )
    if subtitle is None:
        subtitle = f"{count} checkpoints · {panels} metrics · one panel per metric"
    if footnote is None:
        footnote = "Accent: best checkpoint of each panel · bars start at zero"
    frame(fig, title, subtitle, footnote)
    apply_annotations(axes[0, 0], annotations)
    return fig
