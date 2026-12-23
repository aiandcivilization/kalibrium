"""Diagnostic charts for imbalance, overfitting and probabilistic forecasts.

Every style decision lives in :mod:`ml_tool.plot_style`: the neutral palette,
the three text tiers, the Inter font, percent axes, direct labels, leader-line
annotations.  This module only shapes the data and writes the finding.

Accent mode is the default: the series, bar or cell the title talks about is
the one saturated mark, everything else is warm context grey.  The categorical
palette is reserved for the charts whose categories are the message (class
weights across methods, per-stage mixes).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from matplotlib.patches import Patch
from ml_tool import plot_style as st
from ml_tool.plot_style import (
    ACCENT,
    BLUE_RAMP,
    CONTEXT,
    GRID,
    RED,
    SURFACE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    accent_colors,
    annotate,
    apply_annotations,
    axes_style,
    categorical_colors,
    direct_labels,
    finish,
    fmt_int,
    fmt_value,
    format_rate,
    frame,
    is_rate,
    percent,
    percent_axis,
    pretty,
    rate_axis,
    readable_on,
    rotate_labels_if_needed,
    setup,
)
from ml_tool.plots import plot_checkpoint_benchmark, save_figure

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = [
    "plot_adversarial",
    "plot_checkpoint_benchmark",
    "plot_class_weights",
    "plot_confusion_triple",
    "plot_coverage_by_group",
    "plot_cv_folds",
    "plot_imbalance",
    "plot_interval_coverage",
    "plot_overfitting",
    "plot_pinball_by_quantile",
    "plot_pit_histogram",
    "plot_predicted_vs_actual",
    "plot_quantile_reliability",
    "plot_residuals",
    "save_figure",
]

_EXCLUDED_COLUMNS = {"fold", "n_train", "n_valid", "fit_seconds", "requested_size"}


# -- layout helpers --------------------------------------------------------


_num = st.numeric_text


def _label(value: Any) -> str:
    text = str(value)
    if not text or text[0].isdigit() or text.isupper():
        return text
    return text[:1].upper() + text[1:]


def _value_text(value: float, rate: bool, decimals: int = 2) -> str:
    return format_rate(value) if rate else fmt_value(value, decimals)


# ---------------------------------------------------------------------------
# confusion triple
# ---------------------------------------------------------------------------
def _check_matrix(cm: Any, labels: Sequence[str]) -> np.ndarray:
    matrix = np.asarray(cm, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("cm must be a square 2-D matrix")
    if matrix.shape[0] != len(labels):
        raise ValueError("cm size must match the number of labels")
    if np.isnan(matrix).any() or np.any(matrix < 0):
        raise ValueError("cm must be finite and non-negative")
    return matrix


def _normalise(matrix: np.ndarray, mode: str) -> np.ndarray:
    denominator = matrix.sum(axis=1 if mode == "true" else 0, keepdims=True)
    return np.divide(
        matrix, denominator, out=np.zeros_like(matrix), where=denominator > 0
    )


def _draw_confusion(
    ax: Axes,
    matrix: np.ndarray,
    labels: Sequence[str],
    *,
    mode: str,
    show_y: bool,
    row_totals: np.ndarray | None,
) -> None:
    count = matrix.shape[0]
    normalised = mode != "counts"
    vmax = (
        1.0
        if normalised
        else (float(matrix.max()) if matrix.size and matrix.max() > 0 else 1.0)
    )
    grid = np.arange(count + 1)
    ax.pcolormesh(
        grid,
        grid,
        matrix,
        cmap=BLUE_RAMP,
        vmin=0.0,
        vmax=vmax,
        edgecolors=SURFACE,
        linewidth=2.0,
        shading="flat",
    )
    ax.set_xlim(0, count)
    ax.set_ylim(count, 0)
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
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
            value = matrix[row, col]
            if normalised:
                text = "0%" if value < 0.005 else percent(value, 0)
                colour = readable_on(BLUE_RAMP(min(max(value, 0.0) / vmax, 1.0)))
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
            colour = readable_on(BLUE_RAMP(min(value / vmax, 1.0)))
            _num(
                ax,
                col + 0.5,
                row + 0.46,
                fmt_int(value),
                color=colour,
                ha="center",
                tier="body",
                va="center",
            )
            if row_totals is not None and row_totals[row] > 0:
                share = value / row_totals[row]
                _num(
                    ax,
                    col + 0.5,
                    row + 0.68,
                    "<1%" if share < 0.005 else percent(share, 0),
                    color=colour,
                    ha="center",
                    tier="note",
                    va="center",
                )


def plot_confusion_triple(
    cm_counts: Any,
    labels: Sequence[str],
    title: str | None = None,
    *,
    subtitle: str | None = None,
    footnote: str | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    include_counts: bool = False,
) -> Figure:
    """Recall and precision matrices on one percentage ramp.

    Counts are off by default: the pair answers where the errors are, and the
    percentage ramp is shared, so the same colour means the same rate in both
    panels.  Pass ``include_counts=True`` for the legacy three-panel figure.
    """
    matrix = _check_matrix(cm_counts, labels)
    total = float(matrix.sum())
    support = matrix.sum(axis=1)
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    count = len(labels)

    off = matrix.copy()
    np.fill_diagonal(off, 0.0)
    worst_row, worst_col = np.unravel_index(int(np.argmax(off)), off.shape)
    worst_count = int(off[worst_row, worst_col])

    panels = (
        (_normalise(matrix, "true"), "Recall"),
        (_normalise(matrix, "pred"), "Precision"),
    )
    if include_counts:
        panels = ((matrix, "Counts"),) + panels
    columns = len(panels)
    ensure_size = st.figsize(
        min(15.4, max(7.2, 3.4 * columns + 2.4)), 3.6 + 0.42 * count
    )
    fig, axes = st.canvas(
        ensure_size,
        cols=columns,
        top=0.80,
        bottom=0.17,
        left=0.07,
        right=0.985,
        wspace=0.10,
    )
    for index, (data, name) in enumerate(panels):
        panel = axes[0, index]
        mode = (
            "counts" if name == "Counts" else ("true" if name == "Recall" else "pred")
        )
        _draw_confusion(
            panel,
            data,
            labels,
            mode=mode,
            show_y=index == 0,
            row_totals=support if mode == "counts" else None,
        )
        st.panel_title(panel, name)
        panel.set_xlabel(xlabel or "Predicted label", labelpad=7)
    axes[0, 0].set_ylabel(ylabel or "True label", labelpad=9)

    if title is None:
        if worst_count > 0:
            title = (
                f"{worst_count} of {int(support[worst_row]):,} '{labels[worst_row]}' rows "
                f"are read as '{labels[worst_col]}'"
            )
        else:
            title = f"{percent(accuracy)} of rows are correct; no class is confused"
    frame(fig, title, subtitle, footnote)
    apply_annotations(axes[0, 0], annotations)
    return fig


# ---------------------------------------------------------------------------
# imbalance
# ---------------------------------------------------------------------------
def _report_fields(report: Any) -> dict[str, Any]:
    if hasattr(report, "model_dump"):
        return dict(report.model_dump())
    if isinstance(report, Mapping):
        return dict(report)
    return {
        key: getattr(report, key)
        for key in (
            "counts",
            "shares",
            "imbalance_ratio",
            "severity",
            "n_samples",
            "n_classes",
            "minority_classes",
            "minority_class",
            "normalized_entropy",
        )
    }


def plot_imbalance(
    report: Any,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    annotations: Any = None,
    highlight: str | None = None,
    xlabel: str | None = None,
) -> Figure:
    """Class shares sorted by size, minority classes in the accent colour."""
    fields = _report_fields(report)
    shares = {str(key): float(value) for key, value in fields["shares"].items()}
    counts = {str(key): int(value) for key, value in fields["counts"].items()}
    minority = {str(label) for label in fields.get("minority_classes", [])}
    labels = sorted(shares, key=shares.get, reverse=True)
    values = np.asarray([shares[label] for label in labels])
    ratio = float(fields["imbalance_ratio"])
    severity = str(fields["severity"])
    n_classes = int(fields.get("n_classes", len(labels)))
    balanced = 1.0 / max(n_classes, 1)

    if highlight is not None and str(highlight) in labels:
        focus_indices = {labels.index(str(highlight))}
    else:
        focus_indices = {
            index for index, label in enumerate(labels) if label in minority
        }
        if not focus_indices:
            focus_indices = {int(np.argmin(values))}

    fig, ax, own = setup(
        None,
        (9.6, max(4.6, 0.48 * len(labels) + 2.4)),
        top=0.77,
        bottom=0.19,
        left=0.20,
        right=0.93,
    )
    axes_style(ax, "x")
    st.baseline_zero(ax, "x")
    positions = np.arange(len(labels), dtype=float)
    colours = [
        ACCENT if index in focus_indices else CONTEXT for index in range(len(labels))
    ]
    ax.barh(
        positions,
        values,
        height=0.64,
        color=colours,
        edgecolor=SURFACE,
        linewidth=2.0,
        zorder=3,
    )
    ax.axvline(
        balanced,
        color=TEXT_SECONDARY,
        linewidth=1.1,
        linestyle=(0, (4, 3)),
        zorder=4,
    )
    ax.annotate(
        f"Balanced {percent(balanced, 0)}",
        xy=(balanced, -0.40),
        xytext=(0, -2),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=st.preset_size("note"),
        color=TEXT_SECONDARY,
        annotation_clip=False,
        bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.0},
        zorder=6,
    )
    for position, label, share in zip(positions, labels, values, strict=False):
        text = f"{percent(share, 1)} · {counts.get(label, 0):,}"
        _num(
            ax,
            share + 0.006,
            position,
            text,
            tier="note",
            color=TEXT_PRIMARY if position in focus_indices else TEXT_SECONDARY,
            weight="semibold" if position in focus_indices else "normal",
        )
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    for tick, position in zip(ax.get_yticklabels(), positions, strict=False):
        if position in focus_indices:
            tick.set_color(TEXT_PRIMARY)
            tick.set_fontweight("semibold")
    ax.invert_yaxis()
    ax.set_xlim(0, max(float(values.max()) * 1.34, balanced * 2.2))
    percent_axis(ax, "x", values=values)
    ax.set_xlabel(xlabel or "Share of rows (%)", labelpad=9)
    ax.text(
        0.985,
        0.05,
        f"IR {ratio:.1f}x",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=st.preset_size("body"),
        fontweight="semibold",
        color=TEXT_PRIMARY,
    )

    head_label = labels[int(np.argmax(values))]
    rarest_label = labels[int(np.argmin(values))]
    if title is None:
        title = (
            f"{severity.capitalize()} imbalance: {_label(rarest_label)} holds "
            f"{percent(values.min(), 1)} of rows, "
            f"{ratio:.1f}x smaller than {_label(head_label)}"
        )
    if subtitle is None:
        subtitle = (
            f"n = {int(fields.get('n_samples', 0)):,} rows · {n_classes} classes · "
            f"normalised entropy {float(fields.get('normalized_entropy', 0.0)):.2f}"
        )
    if footnote is None:
        footnote = _recommendation_hint(fields)
    finish(fig, ax, own, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


def _recommendation_hint(fields: Mapping[str, Any]) -> str:
    """One-line next move, computed from the severity and the row count."""
    severity = str(fields.get("severity", "none"))
    try:
        from ml_tool.imbalance import diagnose_imbalance, recommend_strategy

        counts = fields.get("counts", {})
        expanded = np.repeat(
            np.arange(len(counts)), np.asarray(list(counts.values()), dtype=int)
        )
        report = diagnose_imbalance(expanded)
        moves = recommend_strategy(report, max(int(expanded.size), 1))[:3]
        names = " → ".join(rec.name.lower() for rec in moves)
        return (
            f"First moves: {names} · resample inside each fold, never before splitting"
        )
    except Exception:
        fallback = {
            "none": "No remedy needed beyond a stratified split",
            "mild": "Use balanced accuracy and class weights",
            "moderate": "Reweight the loss, move thresholds, then calibrate",
            "severe": "Reweight, resample inside folds, then calibrate",
            "extreme": "Reweight, resample, and consider a balanced ensemble",
        }
        return fallback.get(severity, "Diagnose before modelling")


def plot_class_weights(
    weights_by_method: Mapping[str, Mapping[Any, float]],
    *,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    palette: str = "categorical",
    highlight: str | None = None,
    annotations: Any = None,
    ylabel: str | None = None,
) -> Figure:
    """Grouped bars of per-class weights, one colour per weighting method."""
    if not weights_by_method:
        raise ValueError("weights_by_method is empty")
    methods = list(weights_by_method)
    labels: list[str] = []
    for mapping in weights_by_method.values():
        for label in mapping:
            if str(label) not in labels:
                labels.append(str(label))
    if not labels:
        raise ValueError("no class labels found")
    normalised = [
        {str(key): float(value) for key, value in mapping.items()}
        for mapping in weights_by_method.values()
    ]
    matrix = np.asarray(
        [
            [float(mapping.get(label, np.nan)) for label in labels]
            for mapping in normalised
        ]
    )
    if not np.isfinite(matrix).all():
        raise ValueError("every method must provide a weight for every label")

    focus_index = 0
    if highlight is not None and str(highlight) in [str(method) for method in methods]:
        focus_index = [str(method) for method in methods].index(str(highlight))
    else:
        focus_index = int(np.unravel_index(int(np.nanargmax(matrix)), matrix.shape)[0])
    colours = (
        categorical_colors(len(methods))
        if palette == "categorical"
        else accent_colors(len(methods), focus_index)
    )

    fig, ax, _own = setup(
        None,
        (max(9.0, 1.6 * len(labels) + 3.2), 5.4),
        top=0.74,
        bottom=0.24 if len(labels) > 5 else 0.19,
        left=0.09,
        right=0.96,
    )
    axes_style(ax, "y")
    st.baseline_zero(ax, "y")
    positions = np.arange(len(labels), dtype=float)
    width = 0.78 / len(methods)
    for index in range(len(methods)):
        offset = positions - 0.39 + width * (index + 0.5)
        bars = ax.bar(
            offset,
            matrix[index],
            width=width,
            color=colours[index],
            edgecolor=SURFACE,
            linewidth=1.2,
            zorder=3,
        )
        if len(labels) * len(methods) <= 20:
            for bar, value in zip(bars, matrix[index], strict=False):
                _num(
                    ax,
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02 * float(np.nanmax(matrix)),
                    fmt_value(value, 2),
                    tier="note",
                    ha="center",
                    va="bottom",
                )
    ax.axhline(
        1.0, color=TEXT_SECONDARY, linewidth=1.1, linestyle=(0, (4, 3)), zorder=4
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    rotate_labels_if_needed(ax, labels)
    ax.set_ylabel(ylabel or "Weight multiplier (1 = unchanged)", labelpad=9)
    ax.set_ylim(0, float(np.nanmax(matrix)) * 1.18)
    handles = [
        Patch(facecolor=colours[index], edgecolor="none", label=str(method))
        for index, method in enumerate(methods)
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=min(len(methods), 4),
        frameon=False,
        fontsize=st.preset_size("note"),
    )

    peak_index = np.unravel_index(int(np.nanargmax(matrix)), matrix.shape)
    peak_method = methods[peak_index[0]]
    peak_label = labels[peak_index[1]]
    ratio = float(np.nanmax(matrix) / max(np.nanmin(matrix), 1e-12))
    if title is None:
        title = (
            f"{pretty(str(peak_method))} puts "
            f"{fmt_value(float(np.nanmax(matrix)), 1)}x the loss on {peak_label}"
        )
    if subtitle is None:
        subtitle = (
            f"{len(labels)} classes x {len(methods)} methods · max/min weight spread "
            f"{ratio:.1f}x"
        )
    if footnote is None:
        footnote = "Weights multiply each row's loss · 1.0 = no change"
    frame(fig, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


# ---------------------------------------------------------------------------
# overfitting and cross-validation
# ---------------------------------------------------------------------------
def _curve(curve: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    items = list(curve)
    if not items:
        raise ValueError("curve is empty")
    first = items[0]
    if isinstance(first, (tuple, list, np.ndarray)) and np.asarray(first).size == 2:
        steps = np.asarray([pair[0] for pair in items], dtype=float)
        values = np.asarray([pair[1] for pair in items], dtype=float)
        return steps, values
    return np.arange(len(items), dtype=float), np.asarray(items, dtype=float)


def plot_overfitting(
    train_curve: Sequence[Any],
    valid_curve: Sequence[Any],
    best_iteration: int | None = None,
    metric_mode: str = "min",
    *,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    annotations: Any = None,
    ylabel: str | None = None,
    xlabel: str | None = None,
) -> Figure:
    """Train in grey, validation in accent, generalisation gap when it widens."""
    train_steps, train_values = _curve(train_curve)
    valid_steps, valid_values = _curve(valid_curve)
    if train_values.size != valid_values.size:
        raise ValueError("train_curve and valid_curve must have the same length")
    if metric_mode not in ("min", "max"):
        raise ValueError(f"metric_mode must be 'min' or 'max', got {metric_mode!r}")

    from ml_tool.regularization import overfitting_report

    report = overfitting_report(train_values, valid_values, metric_mode)
    rate = is_rate(
        np.concatenate([train_values, valid_values]), name=ylabel or "", ylabel=ylabel
    )

    fig, ax, _own = setup(
        None, (9.6, 5.4), top=0.76, bottom=0.16, left=0.10, right=0.88
    )
    axes_style(ax, "y")
    if report["verdict"] != "ok":
        ax.fill_between(
            train_steps,
            train_values,
            valid_values,
            color=ACCENT,
            alpha=0.10,
            linewidth=0,
            zorder=1,
        )
    ax.plot(train_steps, train_values, color=CONTEXT, linewidth=2.0, zorder=4)
    ax.plot(valid_steps, valid_values, color=ACCENT, linewidth=2.2, zorder=5)
    direct_labels(
        ax,
        [
            (float(train_steps[-1]), float(train_values[-1])),
            (float(valid_steps[-1]), float(valid_values[-1])),
        ],
        ["Train", "Validation"],
        colors=[TEXT_SECONDARY, TEXT_PRIMARY],
    )

    if best_iteration is not None:
        position = int(np.clip(best_iteration, 0, train_values.size - 1))
        ax.axvline(
            train_steps[position],
            color=TEXT_SECONDARY,
            linewidth=1.0,
            linestyle=(0, (4, 3)),
            zorder=2,
        )
        ax.plot(
            [train_steps[position]],
            [valid_values[position]],
            marker="o",
            markersize=8,
            markerfacecolor=ACCENT,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            zorder=7,
        )
        annotate(
            ax,
            f"best iteration {int(train_steps[position])}",
            (float(train_steps[position]), float(valid_values[position])),
            (12, -20),
            color=TEXT_SECONDARY,
            va="top",
        )

    pad = 0.10 * max(float(np.ptp(np.concatenate([train_values, valid_values]))), 1e-9)
    ax.set_ylim(
        float(min(train_values.min(), valid_values.min())) - pad,
        float(max(train_values.max(), valid_values.max())) + pad,
    )
    if rate:
        rate_axis(
            ax,
            "y",
            np.concatenate([train_values, valid_values]),
            name=ylabel or "",
            ylabel=ylabel,
        )
        ax.set_ylabel(st.rate_label(ylabel or "Metric"), labelpad=9)
    else:
        ax.set_ylabel(ylabel or "Metric", labelpad=9)
    ax.set_xlabel(xlabel or "Iteration", labelpad=9)

    verdict = str(report["verdict"])
    gap_text = f"{report['final_gap']:+.3f}"
    if title is None:
        if verdict == "overfit":
            title = f"Overfitting: the validation gap widens to {gap_text}"
        elif verdict == "watch":
            title = f"Generalisation gap {gap_text} ({report['trend']}): watch the next iterations"
        else:
            title = f"Train and validation move together: final gap {gap_text}"
    if subtitle is None:
        subtitle = (
            f"{report['n_steps']} iterations · best iteration {report['best_iteration']} · "
            f"train {_value_text(report['final_train'], rate, 2)} vs validation "
            f"{_value_text(report['final_valid'], rate, 2)}"
        )
    if footnote is None:
        footnote = (
            "Grey: training · accent: validation · shaded band only when the gap widens"
        )
    frame(fig, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


def _metric_columns(frame: pl.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if column not in _EXCLUDED_COLUMNS and frame[column].dtype.is_numeric()
    ]


def plot_cv_folds(
    df: pl.DataFrame,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    annotations: Any = None,
    ylabel: str | None = None,
) -> Figure:
    """Per-fold scores as dots on a focused rate axis, with the mean and ±1 std.

    A bar chart would anchor every fold at zero and flatten the 2-point spread
    that is the whole message; dots on a focused axis keep the variation
    visible, and the note says the axis is focused.
    """
    if df.is_empty():
        raise ValueError("df is empty")
    work = df.clone()
    if {"fold", "metric", "value"}.issubset(work.columns):
        pivot = work.pivot(
            index="fold",
            on="metric",
            values="value",
            aggregate_function="mean",
        )
        metric_columns = sorted(column for column in pivot.columns if column != "fold")
        work = pivot.select(["fold", *metric_columns])
    if "fold" not in work.columns:
        raise ValueError("df needs a 'fold' column")
    numeric_folds = work["fold"].cast(pl.Float64, strict=False)
    valid_folds = numeric_folds.is_not_null() & numeric_folds.is_not_nan().fill_null(
        False
    )
    folds = work.filter(valid_folds).with_columns(
        numeric_folds.filter(valid_folds).cast(pl.Int64).alias("fold")
    )
    folds = folds.sort("fold")
    metrics = _metric_columns(folds)
    if not metrics:
        raise ValueError("no numeric metric column found")

    count = len(metrics)
    cols = min(3, count)
    rows = int(np.ceil(count / cols))
    fig, axes = st.canvas(
        (4.4 * cols + 1.6, 4.2 * rows + 1.0),
        rows=rows,
        cols=cols,
        top=0.80 - 0.02 * (rows - 1),
        bottom=0.18 + 0.03 * (rows - 1),
        left=0.075,
        right=0.975,
        wspace=0.26,
        hspace=0.50,
    )
    flat = axes.ravel()
    summary: list[tuple[str, float, float]] = []
    for index, metric in enumerate(metrics):
        panel = flat[index]
        axes_style(panel, "y")
        values = folds[metric].to_numpy().astype(float)
        positions = np.arange(values.size, dtype=float)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        rate = is_rate(values, name=metric)
        summary.append((metric, mean, std))
        if std > 0:
            panel.fill_between(
                [-0.55, values.size - 0.45],
                [mean - std, mean - std],
                [mean + std, mean + std],
                color=ACCENT,
                alpha=0.10,
                linewidth=0,
                zorder=1,
            )
        panel.axhline(
            mean, color=TEXT_SECONDARY, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2
        )
        lowest = int(np.argmin(values))
        panel.scatter(
            positions,
            values,
            s=64,
            color=[
                ACCENT if position == lowest else CONTEXT
                for position in range(values.size)
            ],
            edgecolors=SURFACE,
            linewidths=2.0,
            zorder=4,
        )
        span = max(float(np.ptp(values)), abs(mean) * 0.02, 1e-6)
        for position, value in zip(positions, values, strict=False):
            text = format_rate(value) if rate else fmt_value(value, 3)
            _num(
                panel,
                position,
                value + 0.22 * span,
                text,
                tier="note",
                ha="center",
                va="bottom",
                color=TEXT_PRIMARY if position == lowest else TEXT_SECONDARY,
            )
        panel.set_ylim(
            float(values.min()) - 0.55 * span, float(values.max()) + 0.95 * span
        )
        if rate:
            rate_axis(panel, "y", values, name=metric)
        panel.set_xticks(positions)
        panel.set_xticklabels([f"{fold + 1}" for fold in folds["fold"].to_list()])
        panel.set_xlim(-0.6, values.size - 0.4)
        panel.set_xlabel("Fold", labelpad=6)
        panel_title = pretty(metric)
        panel.set_title(
            panel_title,
            loc="left",
            fontsize=st.preset_size("body"),
            color=TEXT_SECONDARY,
            pad=7,
        )

    for unused in flat[count:]:
        unused.set_visible(False)

    primary, mean, std = summary[0]
    first_values = folds[primary].to_numpy().astype(float)
    rate = is_rate(first_values, name=primary)
    mean_text = format_rate(mean) if rate else fmt_value(mean, 3)
    spread_text = f"{std * 100:.1f} pts" if rate else fmt_value(std, 3)
    if title is None:
        title = f"{pretty(primary)} holds at {mean_text} ± {spread_text} across folds"
    if subtitle is None:
        subtitle = (
            f"{len(folds)} folds · {len(metrics)} metrics · each dot is one refit"
        )
    if footnote is None:
        footnote = (
            "Dashed line = fold mean · shaded band = ±1 standard deviation · "
            "axis focuses on the fold range, not zero"
        )
    frame(fig, title, subtitle, footnote)
    apply_annotations(flat[0], annotations)
    return fig


# ---------------------------------------------------------------------------
# adversarial validation / leakage
# ---------------------------------------------------------------------------
def plot_adversarial(
    df: Any,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    highlight: str | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
) -> Figure:
    """Ranked features that separate train from test, top drifting feature in accent."""
    auc: float | None = None
    verdict: str | None = None
    n_train = n_test = None
    if isinstance(df, Mapping):
        auc = float(df["auc"]) if df.get("auc") is not None else None
        verdict = str(df.get("verdict", "")) or None
        n_train = df.get("n_train")
        n_test = df.get("n_test")
        raw_features = df.get("top_features", [])
        frame_df = (
            raw_features.clone()
            if isinstance(raw_features, pl.DataFrame)
            else pl.DataFrame(raw_features)
        )
    elif isinstance(df, pl.DataFrame):
        frame_df = df.clone()
    else:
        frame_df = pl.DataFrame(df)
    if (
        frame_df.is_empty()
        or "feature" not in frame_df.columns
        or "importance" not in frame_df.columns
    ):
        raise ValueError("df needs 'feature' and 'importance'")
    frame_df = (
        frame_df.drop_nulls(subset=["importance"])
        .drop_nans(subset=["importance"])
        .sort("importance")
    )
    names = [str(name) for name in frame_df["feature"].to_list()]
    values = frame_df["importance"].cast(pl.Float64).to_numpy().astype(float)
    drift = (
        frame_df["drift"].cast(pl.Float64).to_numpy().astype(float)
        if "drift" in frame_df.columns
        else None
    )

    focus_index = len(names) - 1
    if highlight is not None and str(highlight) in names:
        focus_index = names.index(str(highlight))

    fig, ax, _own = setup(
        None,
        (9.8, max(3.8, 0.46 * len(names) + 2.4)),
        top=0.76,
        bottom=0.18,
        left=0.33,
        right=0.88,
    )
    axes_style(ax, "x")
    st.baseline_zero(ax, "x")
    positions = np.arange(len(names), dtype=float)
    ax.barh(
        positions,
        values,
        height=0.62,
        color=accent_colors(len(names), focus_index),
        edgecolor=SURFACE,
        linewidth=2.0,
        zorder=3,
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(names)
    for tick, name in zip(ax.get_yticklabels(), names, strict=False):
        if name == names[focus_index]:
            tick.set_color(TEXT_PRIMARY)
            tick.set_fontweight("semibold")
    span = float(values.max()) if values.size else 1.0
    for position, value, index in zip(
        positions, values, range(len(values)), strict=False
    ):
        text = fmt_value(value, 3)
        if drift is not None and np.isfinite(drift[index]):
            text += f" · KS {drift[index]:.2f}"
        _num(
            ax,
            value + span * 0.015,
            position,
            text,
            tier="note",
            color=TEXT_PRIMARY if index == focus_index else TEXT_SECONDARY,
        )
    ax.set_xlim(0, max(span * 1.32, 0.01))
    ax.set_xlabel(xlabel or "Permutation importance (AUC points)", labelpad=9)

    if auc is not None:
        state = (
            "no drift"
            if auc < 0.55
            else "moderate drift"
            if auc < 0.8
            else "strong drift"
        )
        if title is None:
            title = f"Train vs test AUC {auc:.2f}: {state}"
        if subtitle is None:
            subtitle = f"{len(names)} drifting features · " + (
                f"{int(n_train):,} train vs {int(n_test):,} test rows"
                if n_train and n_test
                else "ranked by importance"
            )
            if verdict:
                subtitle += f" · {verdict.split(': ', 1)[-1]}"
    else:
        if title is None:
            title = f"{_label(names[-1]) if names else 'No feature'} drifts most between train and test"
        if subtitle is None:
            subtitle = f"{len(names)} features ranked by permutation importance"
    if footnote is None:
        footnote = (
            "AUC 0.5 = indistinguishable tables · KS = Kolmogorov-Smirnov distance"
        )
    frame(fig, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


# ---------------------------------------------------------------------------
# regression diagnostics
# ---------------------------------------------------------------------------
def plot_predicted_vs_actual(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    title: str | None = None,
    ax: Axes | None = None,
    *,
    subtitle: str | None = None,
    footnote: str | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> Figure:
    """Scatter of predictions against observations with the identity line."""
    target = np.asarray(y_true, dtype=float).ravel()
    prediction = np.asarray(y_pred, dtype=float).ravel()
    if target.size != prediction.size:
        raise ValueError("y_true and y_pred must have the same length")
    mask = np.isfinite(target) & np.isfinite(prediction)
    target, prediction = target[mask], prediction[mask]
    if target.size < 2:
        raise ValueError("need at least two finite points")
    if target.size > 4000:
        sample = np.random.default_rng(42).choice(target.size, 4000, replace=False)
        target, prediction = target[sample], prediction[sample]

    residual = target - prediction
    sse = float(np.sum(residual**2))
    sst = float(np.sum((target - target.mean()) ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else 0.0
    rmse = float(np.sqrt(np.mean(residual**2)))
    bias = float(np.mean(prediction - target))
    rate = is_rate(np.concatenate([target, prediction]), name=ylabel or "")

    fig, axis, _own = setup(
        ax, (6.9, 6.2), top=0.80, bottom=0.14, left=0.13, right=0.96
    )
    axes_style(axis, "y")
    axis.scatter(
        prediction, target, s=13, color=ACCENT, alpha=0.28, linewidths=0, zorder=3
    )
    low = float(min(target.min(), prediction.min()))
    high = float(max(target.max(), prediction.max()))
    pad = 0.05 * max(high - low, 1e-9)
    axis.plot(
        [low - pad, high + pad],
        [low - pad, high + pad],
        color=TEXT_SECONDARY,
        linewidth=1.1,
        linestyle=(0, (4, 3)),
        zorder=4,
    )
    axis.annotate(
        "Perfect prediction",
        xy=(high + pad, high + pad),
        xytext=(-6, -6),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=st.preset_size("note"),
        color=TEXT_SECONDARY,
        annotation_clip=False,
    )
    axis.set_xlim(low - pad, high + pad)
    axis.set_ylim(low - pad, high + pad)
    if rate:
        percent_axis(axis, "both", values=list(target) + list(prediction))
        axis.set_xlabel(xlabel or "Predicted (%)", labelpad=9)
        axis.set_ylabel(ylabel or "Observed (%)", labelpad=9)
    else:
        axis.set_xlabel(xlabel or "Predicted", labelpad=9)
        axis.set_ylabel(ylabel or "Observed", labelpad=9)
    stats = f"R² {r2:.3f}\nRMSE {fmt_value(rmse, 2)}\nbias {bias:+.2f}"
    axis.text(
        0.035,
        0.965,
        stats,
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=st.preset_size("note"),
        color=TEXT_SECONDARY,
        linespacing=1.55,
    )

    if title is None:
        if r2 >= 0.7:
            title = f"Predictions track observations: R² {r2:.2f}"
        elif r2 >= 0.3:
            title = f"Loose fit: predictions explain {percent(max(r2, 0.0), 0)} of the variance"
        else:
            title = f"Predictions barely beat the mean: R² {r2:.2f}"
    if subtitle is None:
        subtitle = (
            f"n = {target.size:,} points · RMSE {fmt_value(rmse, 2)} · bias {bias:+.2f}"
        )
    if footnote is None:
        footnote = "Dashed line: perfect prediction · each point is one observation"
    finish(fig, axis, _own, title, subtitle, footnote)
    apply_annotations(axis, annotations)
    return fig


def plot_residuals(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    title: str | None = None,
    *,
    subtitle: str | None = None,
    footnote: str | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> Figure:
    """Residuals against predictions and their histogram, two panels."""
    target = np.asarray(y_true, dtype=float).ravel()
    prediction = np.asarray(y_pred, dtype=float).ravel()
    if target.size != prediction.size:
        raise ValueError("y_true and y_pred must have the same length")
    mask = np.isfinite(target) & np.isfinite(prediction)
    target, prediction = target[mask], prediction[mask]
    if target.size < 2:
        raise ValueError("need at least two finite points")
    residual = target - prediction
    bias = float(np.mean(residual))
    rmse = float(np.sqrt(np.mean(residual**2)))
    rate = is_rate(residual, name="residual") and is_rate(prediction, name=ylabel or "")

    if prediction.size > 4000:
        sample = np.random.default_rng(42).choice(prediction.size, 4000, replace=False)
    else:
        sample = np.arange(prediction.size)

    hetero = False
    if prediction.size >= 20:
        order = np.argsort(prediction)
        split = prediction.size // 4
        low_std = float(np.std(residual[order[:split]]))
        high_std = float(np.std(residual[order[-split:]]))
        hetero = high_std > 1.5 * max(low_std, 1e-12)

    fig, axes = st.canvas(
        (12.2, 5.2), cols=2, top=0.76, bottom=0.18, left=0.075, right=0.975, wspace=0.24
    )
    left, right = axes[0, 0], axes[0, 1]
    axes_style(left, "y")
    left.scatter(
        prediction[sample],
        residual[sample],
        s=12,
        color=ACCENT,
        alpha=0.26,
        linewidths=0,
        zorder=3,
    )
    left.axhline(0.0, color=TEXT_SECONDARY, linewidth=1.0, zorder=4)
    left.axhline(bias, color=ACCENT, linewidth=1.2, linestyle=(0, (4, 3)), zorder=5)
    left.set_xlabel(xlabel or "Predicted", labelpad=8)
    left.set_ylabel(ylabel or "Residual (observed - predicted)", labelpad=8)
    st.panel_title(left, "Residuals vs prediction")
    if rate:
        percent_axis(left, "both", values=np.concatenate([prediction, residual]))
    left.text(
        0.02,
        0.96,
        f"bias {bias:+.2f}",
        transform=left.transAxes,
        va="top",
        fontsize=st.preset_size("note"),
        color=TEXT_SECONDARY,
    )

    axes_style(right, "y")
    bins = int(np.clip(np.sqrt(residual.size) * 1.6, 16, 60))
    right.hist(
        residual,
        bins=bins,
        color=CONTEXT,
        edgecolor=SURFACE,
        linewidth=1.0,
        zorder=3,
    )
    right.axvline(0.0, color=TEXT_SECONDARY, linewidth=1.0, zorder=4)
    right.axvline(bias, color=ACCENT, linewidth=1.2, linestyle=(0, (4, 3)), zorder=5)
    right.set_xlabel(xlabel or "Residual", labelpad=8)
    right.set_ylabel("Count", labelpad=8)
    st.panel_title(right, "Residual distribution")
    if rate:
        percent_axis(right, "x", values=residual)
    right.text(
        0.02,
        0.96,
        f"mean {bias:+.2f}\nRMSE {fmt_value(rmse, 2)}",
        transform=right.transAxes,
        va="top",
        fontsize=st.preset_size("note"),
        color=TEXT_SECONDARY,
        linespacing=1.5,
    )

    if title is None:
        shape = "errors widen with the prediction" if hetero else "the spread is stable"
        if abs(bias) > 0.1 * max(rmse, 1e-9):
            title = f"Residuals are off-centre (bias {bias:+.2f}) and {shape}"
        else:
            title = f"Residuals are centred (bias {bias:+.2f}); {shape}"
    if subtitle is None:
        subtitle = f"n = {residual.size:,} points · RMSE {fmt_value(rmse, 2)} · mean residual {bias:+.2f}"
    if footnote is None:
        footnote = "Accent dashed line = mean residual · zero line = no bias"
    frame(fig, title, subtitle, footnote)
    apply_annotations(left, annotations)
    return fig


# ---------------------------------------------------------------------------
# interval and quantile diagnostics
# ---------------------------------------------------------------------------
def plot_interval_coverage(
    y: Sequence[float],
    lo: Sequence[float],
    hi: Sequence[float],
    x: Sequence[Any] | None = None,
    n_samples: int | None = 200,
    nominal: float | None = None,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    highlight: str | None = None,
) -> Figure:
    """Prediction band over a window with missed points marked in status red."""
    target = np.asarray(y, dtype=float).ravel()
    lower = np.asarray(lo, dtype=float).ravel()
    upper = np.asarray(hi, dtype=float).ravel()
    if not (target.size == lower.size == upper.size):
        raise ValueError("y, lo and hi must have the same length")
    if target.size == 0:
        raise ValueError("arrays are empty")
    if np.any(upper < lower):
        raise ValueError("hi must be >= lo")
    if x is None:
        axis_x: Any = np.arange(target.size)
    else:
        axis_x = np.asarray(x)
        if axis_x.size != target.size:
            raise ValueError("x must align with y")
    if n_samples is not None and target.size > n_samples:
        window = int(max(n_samples, 2))
        target, lower, upper = target[:window], lower[:window], upper[:window]
        axis_x = axis_x[:window]

    covered = (target >= lower) & (target <= upper)
    missed = ~covered
    coverage = float(covered.mean())
    rate = is_rate(np.concatenate([target, lower, upper]), name=ylabel or "")

    fig, ax, own = setup(
        None, (12.4, 5.0), top=0.76, bottom=0.19, left=0.08, right=0.97
    )
    axes_style(ax, "y")
    ax.fill_between(
        axis_x,
        lower,
        upper,
        color=ACCENT,
        alpha=0.16,
        linewidth=0,
        zorder=2,
    )
    ax.scatter(
        np.asarray(axis_x)[covered],
        target[covered],
        s=14,
        color=ACCENT,
        linewidths=0,
        zorder=5,
    )
    ax.scatter(
        np.asarray(axis_x)[missed],
        target[missed],
        s=42,
        color=RED,
        edgecolors=SURFACE,
        linewidths=1.2,
        zorder=6,
    )
    ax.set_xlabel(xlabel or "Observation", labelpad=9)
    ax.set_ylabel(ylabel or "Value", labelpad=9)
    if rate:
        percent_axis(ax, "y", values=np.concatenate([target, lower, upper]))
    if title is None:
        if nominal is not None and coverage < nominal - 0.02:
            title = f"The {percent(nominal, 0)} band covers only {percent(coverage, 1)} of the window"
        elif nominal is not None and coverage > nominal + 0.05:
            title = f"The {percent(nominal, 0)} band over-covers at {percent(coverage, 1)}: intervals are too wide"
        else:
            title = f"{percent(coverage, 1)} of points fall inside the band ({int(missed.sum())} miss it)"
    if subtitle is None:
        subtitle = (
            f"{target.size:,} points shown · coverage {percent(coverage, 1)}"
            + (f" at nominal {percent(nominal, 0)}" if nominal is not None else "")
            + f" · mean width {fmt_value(float(np.mean(upper - lower)), 2)}"
        )
    if footnote is None:
        footnote = "Shaded band = [lower, upper] · accent points are covered · red points fall outside"
    finish(fig, ax, own, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


def plot_quantile_reliability(
    df: pl.DataFrame,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> Figure:
    """Nominal quantile level against empirical coverage, diagonal + tolerance."""
    if not {"nominal", "observed"}.issubset(df.columns):
        raise ValueError("df needs 'nominal' and 'observed' columns")
    work = df.select(["nominal", "observed"]).drop_nulls().drop_nans().sort("nominal")
    if work.is_empty():
        raise ValueError("df is empty")
    levels = work["nominal"].to_numpy().astype(float)
    observed = np.clip(work["observed"].to_numpy().astype(float), 0.0, 1.0)
    deviation = observed - levels
    worst = int(np.argmax(np.abs(deviation)))

    fig, ax, own = setup(None, (7.2, 6.0), top=0.78, bottom=0.16, left=0.13, right=0.95)
    axes_style(ax, "y")
    ax.fill_between(
        [0.0, 1.0],
        [-0.03, 0.97],
        [0.03, 1.03],
        color=GRID,
        alpha=0.55,
        linewidth=0,
        zorder=1,
    )
    ax.plot(
        [0, 1],
        [0, 1],
        color=TEXT_SECONDARY,
        linewidth=1.1,
        linestyle=(0, (4, 3)),
        zorder=2,
    )
    ax.plot(
        levels,
        observed,
        color=ACCENT,
        linewidth=2.1,
        marker="o",
        markersize=5.5,
        markerfacecolor=SURFACE,
        markeredgecolor=ACCENT,
        markeredgewidth=1.7,
        zorder=4,
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    percent_axis(ax, "both", values=np.concatenate([levels, observed]))
    ax.set_xlabel(xlabel or "Nominal quantile level (%)", labelpad=9)
    ax.set_ylabel(ylabel or "Empirical coverage (%)", labelpad=9)
    annotate(
        ax,
        f"q{levels[worst] * 100:.0f}: {st.points(deviation[worst])}",
        (float(levels[worst]), float(observed[worst])),
        (14, -22),
        color=TEXT_PRIMARY,
        va="top",
    )

    mean_abs = float(np.mean(np.abs(deviation)))
    if title is None:
        if abs(deviation[worst]) <= 0.03:
            title = (
                f"Quantiles are reliable: worst deviation {st.points(deviation[worst])}"
            )
        elif deviation[worst] < 0:
            title = f"q{levels[worst] * 100:.0f} is under-covered by {abs(deviation[worst]) * 100:.1f} points"
        else:
            title = f"q{levels[worst] * 100:.0f} is over-covered by {deviation[worst] * 100:.1f} points"
    if subtitle is None:
        subtitle = f"{levels.size} quantile levels · mean absolute deviation {mean_abs * 100:.1f} points"
    if footnote is None:
        footnote = "Diagonal = perfect calibration · grey band = ±3 points tolerance"
    finish(fig, ax, own, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


def plot_pit_histogram(
    pit: Sequence[float],
    *,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> Figure:
    """PIT histogram; the tail bins carry the accent when they carry the defect."""
    values = np.asarray(pit, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if values.size < 5:
        raise ValueError("need at least five finite PIT values")
    if np.any(values < -1e-9) or np.any(values > 1 + 1e-9):
        raise ValueError("PIT values must lie in [0, 1]")
    values = np.clip(values, 0.0, 1.0)
    from scipy.stats import kstest

    ks = kstest(values, "uniform")
    tail_mass = float(np.mean((values < 0.1) | (values > 0.9)))

    fig, ax, _own = setup(
        None, (9.0, 5.0), top=0.76, bottom=0.18, left=0.085, right=0.96
    )
    axes_style(ax, "y")
    bins = int(np.clip(np.sqrt(values.size), 10, 30))
    counts, edges = np.histogram(values, bins=bins, range=(0.0, 1.0), density=False)
    widths = np.diff(edges)
    density = counts / (counts.sum() * widths)
    centres = (edges[:-1] + edges[1:]) / 2.0
    colours = [
        ACCENT if (centre < 0.1 or centre > 0.9) else CONTEXT for centre in centres
    ]
    ax.bar(
        centres,
        density,
        width=widths * 0.90,
        color=colours,
        edgecolor=SURFACE,
        linewidth=1.4,
        zorder=3,
    )
    ax.axhline(
        1.0, color=TEXT_SECONDARY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=4
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, max(float(density.max()) * 1.28, 1.4))
    percent_axis(ax, "x", values=[0, 1])
    ax.set_xlabel(xlabel or "PIT value (%)", labelpad=9)
    ax.set_ylabel(ylabel or "Density", labelpad=9)
    ax.text(
        0.985,
        0.935,
        f"KS {ks.statistic:.3f} · p {'<0.001' if ks.pvalue < 0.001 else f'{ks.pvalue:.2f}'}\ntails {percent(tail_mass, 0)}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=st.preset_size("note"),
        color=TEXT_SECONDARY,
        linespacing=1.5,
    )

    if title is None:
        if tail_mass > 0.28:
            title = f"PIT is U-shaped: {percent(tail_mass, 0)} of the mass sits in the tails"
        elif tail_mass < 0.12:
            title = f"PIT is dome-shaped: only {percent(tail_mass, 0)} of the mass in the tails"
        else:
            title = f"PIT is close to uniform (KS {ks.statistic:.3f})"
    if footnote is None:
        if tail_mass > 0.28:
            footnote = (
                "U-shape = intervals too narrow: observations fall outside too often"
            )
        elif tail_mass < 0.12:
            footnote = "Dome = intervals too wide: the forecast claims more uncertainty than it needs"
        else:
            footnote = (
                "Flat = calibrated distribution · dashed line = uniform density of 1"
            )
    if subtitle is None:
        p_text = "<0.001" if ks.pvalue < 0.001 else f"{ks.pvalue:.3f}"
        subtitle = (
            f"n = {values.size:,} observations · {bins} bins · KS p-value {p_text}"
        )
    frame(fig, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


def plot_coverage_by_group(
    df: pl.DataFrame,
    group_col: str,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    highlight: str | None = None,
) -> Figure:
    """Empirical interval coverage per group, sorted, worst group in accent."""
    if group_col not in df.columns or "coverage" not in df.columns:
        raise ValueError(f"df needs {group_col!r} and 'coverage'")
    columns = [group_col, "coverage"] + (["n"] if "n" in df.columns else [])
    work = df.select(columns).drop_nulls().drop_nans().sort("coverage")
    if work.is_empty():
        raise ValueError("df is empty")
    labels = [str(value) for value in work[group_col].to_list()]
    coverage = work["coverage"].to_numpy().astype(float)
    counts = (
        work["n"].cast(pl.Int64).to_numpy().astype(int) if "n" in work.columns else None
    )
    nominal = float(df["nominal"].to_numpy()[0]) if "nominal" in df.columns else 0.8

    focus_index = 0
    if highlight is not None and str(highlight) in labels:
        focus_index = labels.index(str(highlight))

    fig, ax, own = setup(
        None,
        (max(9.0, 1.4 * len(labels) + 2.8), 5.2),
        top=0.76,
        bottom=0.24 if len(labels) > 6 else 0.19,
        left=0.10,
        right=0.94,
    )
    axes_style(ax, "y")
    st.baseline_zero(ax, "y")
    positions = np.arange(len(labels), dtype=float)
    ax.bar(
        positions,
        coverage,
        width=0.62,
        color=accent_colors(len(labels), focus_index),
        edgecolor=SURFACE,
        linewidth=2.0,
        zorder=3,
    )
    ax.axhline(
        nominal, color=TEXT_SECONDARY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=4
    )
    ax.annotate(
        f"Nominal {percent(nominal, 0)}",
        xy=(-0.48, nominal),
        xytext=(0, 5),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=st.preset_size("note"),
        color=TEXT_SECONDARY,
        annotation_clip=False,
    )
    for position, value in zip(positions, coverage, strict=False):
        n_text = f" · n={int(counts[int(position)]):,}" if counts is not None else ""
        _num(
            ax,
            position,
            0.035,
            f"{percent(value, 0)}{n_text}",
            tier="note",
            ha="center",
            va="bottom",
            color=readable_on(ACCENT)
            if position == focus_index
            else readable_on(CONTEXT),
            weight="semibold" if position == focus_index else "normal",
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    rotate_labels_if_needed(ax, labels)
    ax.set_ylim(0, 1.14)
    percent_axis(ax, "y", values=coverage)
    ax.set_ylabel(ylabel or "Empirical coverage (%)", labelpad=9)
    ax.set_xlabel(xlabel or pretty(group_col), labelpad=9)

    worst = int(np.argmin(coverage))
    gaps = coverage - nominal
    worst_name = labels[worst]
    if worst_name.replace(".", "", 1).isdigit():
        worst_name = f"Group {worst_name}"
    if title is None:
        if gaps.min() < -0.03:
            title = (
                f"{worst_name} is covered only at {percent(coverage[worst], 0)} "
                f"({st.points(gaps[worst])} vs nominal)"
            )
        else:
            title = f"Coverage holds across all {len(labels)} groups"
    if subtitle is None:
        subtitle = (
            f"{len(labels)} groups · "
            f"{int(work['n'].sum()) if counts is not None else 'n/a'} rows · "
            f"target {percent(nominal, 0)}"
        )
    if footnote is None:
        footnote = "Bars: P(lo ≤ y ≤ hi) per group · accent = worst-covered group"
    finish(fig, ax, own, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


def plot_pinball_by_quantile(
    df: pl.DataFrame,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    annotations: Any = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    highlight: str | None = None,
) -> Figure:
    """Pinball loss per quantile level, the worst level in accent."""
    if not {"quantile", "pinball"}.issubset(df.columns):
        raise ValueError("df needs 'quantile' and 'pinball'")
    work = df.select(["quantile", "pinball"]).drop_nulls().drop_nans().sort("quantile")
    if work.is_empty():
        raise ValueError("df is empty")
    levels = work["quantile"].to_numpy().astype(float)
    values = work["pinball"].to_numpy().astype(float)
    positions = np.arange(levels.size, dtype=float)
    worst = int(np.argmax(values))
    focus_index = worst
    if highlight is not None:
        matches = np.flatnonzero(np.isclose(levels, float(highlight)))
        if matches.size:
            focus_index = int(matches[0])

    fig, ax, _own = setup(
        None, (8.8, 4.9), top=0.76, bottom=0.18, left=0.10, right=0.96
    )
    axes_style(ax, "y")
    st.baseline_zero(ax, "y")
    ax.bar(
        positions,
        values,
        width=0.60,
        color=accent_colors(levels.size, focus_index),
        edgecolor=SURFACE,
        linewidth=2.0,
        zorder=3,
    )
    for position, value in zip(positions, values, strict=False):
        _num(
            ax,
            position,
            value + 0.02 * max(float(values.max()), 1e-9),
            fmt_value(value, 2),
            tier="note",
            ha="center",
            va="bottom",
            color=TEXT_PRIMARY if position == focus_index else TEXT_SECONDARY,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels([f"q{level * 100:.0f}" for level in levels])
    ax.set_xlabel(xlabel or "Quantile level", labelpad=9)
    ax.set_ylabel(ylabel or "Pinball loss (lower is better)", labelpad=9)
    ax.set_ylim(0, float(values.max()) * 1.20)

    if title is None:
        title = f"Pinball loss peaks at q{levels[worst] * 100:.0f} ({fmt_value(values[worst], 2)})"
    if subtitle is None:
        subtitle = (
            f"{levels.size} quantiles · mean pinball {fmt_value(float(values.mean()), 2)} · "
            "q50 pinball equals half the MAE"
        )
    if footnote is None:
        footnote = (
            "Pinball = asymmetric absolute loss · compare levels, not absolute values"
        )
    frame(fig, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig
