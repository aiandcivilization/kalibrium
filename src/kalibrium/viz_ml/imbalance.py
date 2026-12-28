"""Imbalance diagnostics, confusion triples, and class-weight charts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from matplotlib.patches import Patch
from kalibrium import plot_style as st
from kalibrium.plot_style import (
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
from kalibrium.plots import plot_checkpoint_benchmark, save_figure

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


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
        from kalibrium.imbalance import diagnose_imbalance, recommend_strategy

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
