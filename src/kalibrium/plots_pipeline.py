"""Charts for a multi-stage cascade benchmark.

Every function takes a :class:`kalibrium.pipeline_benchmark.PipelineReport` and
returns a ``matplotlib.figure.Figure``.  The style engine, the palette and the
editorial helpers come from :mod:`kalibrium.plot_style`; this module never
redefines a colour or a font size.

Two charts are legitimately categorical because the stage mix *is* the message
(the stage share bar and the stacked stage mix); every other chart runs in
accent mode: the stage the title talks about is the accent, the rest is warm
context grey.  ``unclaimed`` rows stay neutral.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from kalibrium import plot_style as st
from kalibrium.pipeline_benchmark import UNCLAIMED_STAGE
from kalibrium.plot_style import (
    ACCENT,
    BLUE_RAMP,
    CATEGORICAL,
    CONTEXT,
    GRID,
    SURFACE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    accent_colors,
    annotate,
    apply_annotations,
    axes_style,
    finish,
    fmt_int,
    format_periods,
    hide_frame,
    percent,
    percent_axis,
    pretty,
    readable_on,
    rotate_labels_if_needed,
)
from kalibrium.plot_style import (
    frame as draw_frame,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.figure import Figure
    from kalibrium.pipeline_benchmark import PipelineReport

__all__ = [
    "plot_accuracy_by_group_and_stage",
    "plot_counterfactual",
    "plot_error_attribution",
    "plot_stage_breakdown",
    "plot_stage_confusions",
]

UNCLAIMED_FILL = CONTEXT
CURRENT_FILL = CONTEXT
_GAP = 2.0


# ---------------------------------------------------------------------------
# data helpers
# ---------------------------------------------------------------------------
def _stage_frame(report: PipelineReport) -> pl.DataFrame:
    rows = [
        {
            "stage": entry.stage,
            "order": entry.order,
            "kind": entry.kind,
            "n": entry.n,
            "share": entry.share,
            "accuracy": entry.accuracy,
            "accuracy_lo": entry.accuracy_lo,
            "accuracy_hi": entry.accuracy_hi,
            "errors": entry.errors,
            "error_share": entry.error_share,
            "abstain_rate": entry.abstain_rate,
        }
        for entry in report.stages
    ]
    if not rows:
        raise ValueError("the report has no stage to plot")
    return pl.DataFrame(rows)


def _stage_colors(report: PipelineReport) -> dict[str, str]:
    """One fixed colour per stage, in pipeline order (categorical charts only)."""
    colours: dict[str, str] = {}
    series = 0
    for entry in report.stages:
        if entry.stage == UNCLAIMED_STAGE:
            colours[entry.stage] = UNCLAIMED_FILL
            continue
        colours[entry.stage] = CATEGORICAL[series % len(CATEGORICAL)]
        series += 1
    return colours


_num = st.numeric_text


def _stage_axis_labels(frame: pl.DataFrame) -> list[str]:
    return [f"{row['stage']}\nn={row['n']:,}" for row in frame.iter_rows(named=True)]


def _finding_deciders(frame: pl.DataFrame) -> str:
    real = frame.filter(pl.col("stage") != UNCLAIMED_STAGE)
    if real.is_empty() or float(real["accuracy"].min()) >= 0.999:
        share = float(frame["share"].max())
        best = frame.filter(pl.col("share") == frame["share"].max())["stage"][0]
        return f"{best} decides {percent(share, 0)} of rows; every stage is exact"
    worst = real.filter(pl.col("accuracy") == real["accuracy"].min()).row(0, named=True)
    return (
        f"{worst['stage']} decides {percent(worst['share'], 0)} of rows "
        f"at {percent(worst['accuracy'], 0)} accuracy"
    )


def _subtitle(report: PipelineReport, frame: pl.DataFrame, extra: str = "") -> str:
    parts = [
        f"n = {report.n_rows:,} rows",
        f"{len(frame)} stages",
        f"overall accuracy {percent(report.global_.accuracy)}",
        f"coverage {percent(report.global_.coverage, 0)}",
    ]
    if extra:
        parts.append(extra)
    return " · ".join(parts)


def _finding_confusions(report: PipelineReport) -> str:
    classes = report.classes
    best: tuple[int, str, int, int] = (0, "", 0, 0)
    for entry in report.stages:
        matrix = np.asarray(entry.confusion, dtype=int)
        off_diagonal = matrix.copy()
        np.fill_diagonal(off_diagonal, 0)
        position = np.unravel_index(int(off_diagonal.argmax()), off_diagonal.shape)
        count = int(off_diagonal[position])
        if count > best[0]:
            best = (count, entry.stage, int(position[0]), int(position[1]))
    if best[0] == 0:
        return "Every stage panel is diagonal: no class is read as another"
    return (
        f"{best[1]} reads true {classes[best[2]]} as {classes[best[3]]} "
        f"in {best[0]} rows, the largest single confusion"
    )


# ---------------------------------------------------------------------------
# stage breakdown
# ---------------------------------------------------------------------------
def plot_stage_breakdown(
    report: PipelineReport,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    *,
    annotations: Any = None,
    highlight: str | None = None,
    xlabel: str | None = None,
    panel_titles: Sequence[str] | None = None,
) -> Figure:
    """Share of rows per deciding stage and the accuracy of each stage.

    Both panels are horizontal bar charts keyed by the stage name, so no legend
    is needed; the stage the title talks about (the least accurate one) is the
    single accent in both panels.
    """
    frame = _stage_frame(report)
    count = len(frame)
    real = frame.filter(pl.col("stage") != UNCLAIMED_STAGE)
    if highlight is not None and str(highlight) in set(frame["stage"].to_list()):
        focus_stage = str(highlight)
    elif not real.is_empty():
        focus_stage = str(
            real.filter(pl.col("accuracy") == real["accuracy"].min())["stage"][0]
        )
    else:
        focus_stage = str(
            frame.filter(pl.col("share") == frame["share"].max())["stage"][0]
        )
    focus_index = int(np.flatnonzero(frame["stage"].to_numpy() == focus_stage)[0])
    labels = [str(value) for value in frame["stage"].to_list()]
    shares = frame["share"].to_numpy().astype(float)

    fig, axes = st.canvas(
        (9.8, max(4.8, 0.54 * count + 3.0)),
        rows=2,
        cols=1,
        height_ratios=(0.85, 1.6),
        top=0.79,
        bottom=0.15,
        hspace=0.56,
    )
    share_ax, accuracy_ax = axes[0, 0], axes[1, 0]

    axes_style(share_ax, "x")
    st.baseline_zero(share_ax, "x")
    positions = np.arange(count, dtype=float)
    share_ax.barh(
        positions,
        shares,
        height=0.60,
        color=accent_colors(count, focus_index),
        edgecolor=SURFACE,
        linewidth=_GAP,
        zorder=3,
    )
    for position, share in zip(positions, shares, strict=False):
        _num(
            share_ax,
            share + 0.012,
            position,
            percent(share, 0),
            tier="note",
            color=TEXT_PRIMARY if position == focus_index else TEXT_SECONDARY,
            weight="semibold" if position == focus_index else "normal",
        )
    share_ax.set_yticks(positions)
    share_ax.set_yticklabels(labels)
    for tick, position in zip(share_ax.get_yticklabels(), positions, strict=False):
        if position == focus_index:
            tick.set_color(TEXT_PRIMARY)
            tick.set_fontweight("semibold")
    share_ax.invert_yaxis()
    share_ax.set_xlim(0, 1.12)
    share_ax.set_ylim(count - 0.45, -0.55)
    percent_axis(share_ax, "x", values=shares)
    share_ax.set_xlabel("")
    st.panel_title(
        share_ax,
        (panel_titles[0] if panel_titles else "Share of rows decided (%)"),
    )

    axes_style(accuracy_ax, "x")
    st.baseline_zero(accuracy_ax, "x")
    for position, row in enumerate(frame.iter_rows(named=True)):
        accuracy_ax.barh(
            position,
            row["accuracy"],
            height=0.60,
            color=ACCENT if position == focus_index else CONTEXT,
            edgecolor=SURFACE,
            linewidth=_GAP,
            zorder=3,
        )
        accuracy_ax.errorbar(
            row["accuracy"],
            position,
            xerr=[
                [max(0.0, row["accuracy"] - row["accuracy_lo"])],
                [max(0.0, row["accuracy_hi"] - row["accuracy"])],
            ],
            fmt="none",
            ecolor=TEXT_SECONDARY,
            elinewidth=1.1,
            capsize=0,
            zorder=4,
        )
        label_x = max(row["accuracy"], row["accuracy_hi"]) + 0.012
        _num(
            accuracy_ax,
            label_x,
            position,
            percent(row["accuracy"], 1),
            tier="note",
            color=TEXT_PRIMARY if position == focus_index else TEXT_SECONDARY,
            weight="semibold" if position == focus_index else "normal",
        )
    accuracy_ax.set_yticks(positions)
    accuracy_ax.set_yticklabels(_stage_axis_labels(frame))
    for tick, position in zip(accuracy_ax.get_yticklabels(), positions, strict=False):
        if position == focus_index:
            tick.set_color(TEXT_PRIMARY)
            tick.set_fontweight("semibold")
    accuracy_ax.invert_yaxis()
    accuracy_ax.set_xlim(0, 1.14)
    percent_axis(accuracy_ax, "x", values=frame["accuracy"].to_numpy().astype(float))
    accuracy_ax.set_xlabel(xlabel or "Accuracy (%)", labelpad=8)
    accuracy_ax.set_ylim(count - 0.45, -0.55)
    st.panel_title(
        accuracy_ax,
        (
            panel_titles[1]
            if panel_titles
            else "Accuracy of the rows each stage decided · Wilson 95% CI"
        ),
    )

    if title is None:
        title = _finding_deciders(frame)
    default_subtitle = _subtitle(report, frame)
    default_footnote = (
        "Stage share = rows whose first claiming stage is this stage · "
        "accuracy counts the abstain label as a class"
    )
    draw_frame(fig, title, subtitle or default_subtitle, footnote or default_footnote)
    apply_annotations(accuracy_ax, annotations)
    return fig


# ---------------------------------------------------------------------------
# error attribution
# ---------------------------------------------------------------------------
def plot_error_attribution(
    report: PipelineReport,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    *,
    annotations: Any = None,
    highlight: str | None = None,
    xlabel: str | None = None,
) -> Figure:
    """Errors per stage, sorted, with each stage's share of the pipeline errors."""
    frame = _stage_frame(report).sort(["errors", "order"], descending=[True, False])
    total = int(frame["errors"].sum())
    count = len(frame)
    focus_index = 0
    if highlight is not None and str(highlight) in set(frame["stage"].to_list()):
        focus_index = int(
            np.flatnonzero(frame["stage"].to_numpy() == str(highlight))[0]
        )

    fig, ax, _own = st.setup(
        None,
        (9.8, max(3.8, 0.56 * count + 2.4)),
        top=0.76,
        bottom=0.18,
        left=0.22,
        right=0.92,
    )
    axes_style(ax, "x")
    st.baseline_zero(ax, "x")
    positions = np.arange(count, dtype=float)
    maximum = max(int(frame["errors"].max()), 1)
    ax.barh(
        positions,
        frame["errors"].to_numpy().astype(float),
        height=0.58,
        color=accent_colors(count, focus_index),
        edgecolor=SURFACE,
        linewidth=_GAP,
        zorder=3,
    )
    for position, row in enumerate(frame.iter_rows(named=True)):
        _num(
            ax,
            float(row["errors"]) + maximum * 0.015,
            position,
            f"{int(row['errors'])} · {percent(row['error_share'], 0)}",
            tier="note",
            color=TEXT_PRIMARY if position == focus_index else TEXT_SECONDARY,
            weight="semibold" if position == focus_index else "normal",
        )
    ax.set_yticks(positions)
    ax.set_yticklabels(_stage_axis_labels(frame))
    for tick, position in zip(ax.get_yticklabels(), positions, strict=False):
        if position == focus_index:
            tick.set_color(TEXT_PRIMARY)
            tick.set_fontweight("semibold")
    ax.invert_yaxis()
    ax.set_xlim(0, maximum * 1.26)
    ax.set_xlabel(xlabel or "Misclassified rows attributed to the stage", labelpad=8)
    ax.set_ylim(count - 0.45, -0.55)

    if title is None:
        if total == 0:
            title = "No pipeline error to attribute"
        else:
            worst = frame.filter(pl.col("errors") == frame["errors"].max()).row(
                0, named=True
            )
            title = (
                f"{worst['stage']} carries {int(worst['errors'])} of the "
                f"{total} errors ({percent(worst['error_share'], 0)} of all misses)"
            )
    if subtitle is None:
        subtitle = (
            f"n = {report.n_rows:,} rows · {total} errors · "
            f"error rate {percent(1.0 - report.global_.accuracy)}"
        )
    if footnote is None:
        footnote = (
            "A row is one error, attributed to the stage that decided it · "
            "share = stage errors / all pipeline errors"
        )
    finish(fig, ax, _own, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


# ---------------------------------------------------------------------------
# accuracy by period and stage
# ---------------------------------------------------------------------------
def plot_accuracy_by_group_and_stage(
    report: PipelineReport,
    group_col: str,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    *,
    annotations: Any = None,
    highlight: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    panel_titles: Sequence[str] | None = None,
) -> Figure:
    """Accuracy over groups with a CI band, and the stage mix underneath."""
    if group_col not in report.group_stage["group_col"].to_list():
        raise KeyError(
            f"group column {group_col!r} is absent from the report; "
            f"known: {sorted(report.group_stage['group_col'].unique().to_list())}"
        )
    table = report.group_stage.filter(pl.col("group_col") == group_col)
    overall = table.filter(pl.col("stage") == "all")
    if overall.is_empty():
        raise ValueError(f"no overall accuracy row for group column {group_col!r}")
    groups = overall["group"].to_list()
    x = np.arange(len(groups), dtype=float)
    accuracy = overall["accuracy"].to_numpy().astype(float)
    low = overall["accuracy_lo"].to_numpy().astype(float)
    high = overall["accuracy_hi"].to_numpy().astype(float)

    frame_stages = _stage_frame(report)
    colours = _stage_colors(report)
    stages = frame_stages["stage"].to_list()
    aggregated = (
        table.filter(pl.col("stage") != "all")
        .group_by(["stage", "group"])
        .agg(pl.col("share").sum())
    )
    share_lookup = {
        (row["stage"], row["group"]): float(row["share"])
        for row in aggregated.iter_rows(named=True)
    }
    shares = {
        stage: np.asarray(
            [share_lookup.get((stage, group), 0.0) for group in groups],
            dtype=float,
        )
        for stage in stages
    }

    fig, axes = st.canvas(
        (11.2, 7.2),
        rows=2,
        cols=1,
        height_ratios=(1.35, 1.0),
        top=0.77,
        bottom=0.16,
        left=0.085,
        right=0.975,
        hspace=0.42,
    )
    line_ax, share_ax = axes[0, 0], axes[1, 0]

    axes_style(line_ax, "y")
    line_ax.fill_between(x, low, high, color=ACCENT, alpha=0.16, linewidth=0, zorder=2)
    line_ax.plot(
        x,
        accuracy,
        color=ACCENT,
        linewidth=2.1,
        marker="o",
        markersize=5.5,
        markerfacecolor=SURFACE,
        markeredgecolor=ACCENT,
        markeredgewidth=1.7,
        zorder=4,
    )
    best = int(np.argmax(accuracy))
    worst = int(np.argmin(accuracy))
    annotate(
        line_ax,
        f"low {percent(accuracy[worst], 1)}",
        (x[worst], accuracy[worst]),
        (0, -24),
        color=TEXT_SECONDARY,
        ha="center",
        va="top",
    )
    line_ax.axhline(
        report.global_.accuracy,
        color=TEXT_SECONDARY,
        linewidth=1.2,
        linestyle=(0, (4, 3)),
        zorder=3,
    )
    line_ax.annotate(
        f"Overall {percent(report.global_.accuracy)}",
        xy=(0.995, report.global_.accuracy),
        xycoords=("axes fraction", "data"),
        xytext=(0, 5),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=st.preset_size("note"),
        color=TEXT_SECONDARY,
    )
    floor = max(0.0, float(np.nanmin(low)) - 0.05)
    line_ax.set_ylim(floor, 1.0)
    line_ax.set_xlim(-0.5, len(groups) - 0.5)
    percent_axis(line_ax, "y", values=accuracy)
    line_ax.set_ylabel(ylabel or "Accuracy (%) · Wilson 95% CI", labelpad=8)
    line_ax.set_xticks(x)
    line_ax.set_xticklabels([])

    axes_style(share_ax, "y")
    share_ax.grid(False)
    share_ax.grid(True, axis="y", color=GRID, linewidth=0.7, zorder=0)
    bottom = np.zeros(len(groups), dtype=float)
    for stage in stages:
        values = shares[stage]
        share_ax.bar(
            x,
            values,
            bottom=bottom,
            width=0.70,
            color=colours[stage],
            edgecolor=SURFACE,
            linewidth=_GAP,
            zorder=3,
        )
        for position, width in enumerate(values):
            if width >= 0.08:
                _num(
                    share_ax,
                    x[position],
                    bottom[position] + width / 2,
                    percent(width, 0),
                    tier="note",
                    color=readable_on(colours[stage]),
                    ha="center",
                )
        bottom += values
    share_ax.set_ylim(0, 1)
    share_ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    percent_axis(share_ax, "y", values=[0, 1])
    share_ax.set_ylabel("Share of rows (%)", labelpad=8)
    share_ax.set_xlim(-0.5, len(groups) - 0.5)

    labels = format_periods(groups)
    rotate_labels_if_needed(share_ax, labels)
    share_ax.set_xticks(x)
    share_ax.set_xticklabels(labels)
    share_ax.set_xlabel(xlabel or pretty(group_col), labelpad=8)

    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=colours[stage], edgecolor="none", label=str(stage))
        for stage in stages
    ]
    line_ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.015),
        ncol=min(len(stages), 5),
        frameon=False,
        fontsize=st.preset_size("note"),
    )

    if title is None:
        title = (
            f"Accuracy runs from {percent(accuracy[worst], 0)} ({labels[worst] if labels else groups[worst]}) "
            f"to {percent(accuracy[best], 0)} ({labels[best] if labels else groups[best]})"
        )
    default_subtitle = _subtitle(
        report, frame_stages, extra=f"{len(groups)} {pretty(group_col)} values"
    )
    default_footnote = (
        "Top: accuracy of all rows with a Wilson 95% CI · "
        "bottom: share of rows decided by each stage in the same period"
    )
    draw_frame(fig, title, subtitle or default_subtitle, footnote or default_footnote)
    apply_annotations(line_ax, annotations)
    return fig


# ---------------------------------------------------------------------------
# per-stage confusions
# ---------------------------------------------------------------------------
def plot_stage_confusions(
    report: PipelineReport,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    *,
    annotations: Any = None,
    highlight: str | None = None,
) -> Figure:
    """Small multiples: one confusion matrix per deciding stage."""
    classes = report.classes
    stage_count = len(report.stages)
    if stage_count == 0:
        raise ValueError("the report has no stage to plot")
    columns = 2 if stage_count <= 4 else 3
    rows = int(np.ceil(stage_count / columns))
    root = _stage_frame(report)
    fig, axes = st.canvas(
        (4.9 * columns, 4.3 * rows + 0.9),
        rows=rows,
        cols=columns,
        top=0.84,
        bottom=0.10,
        left=0.08,
        right=0.985,
        wspace=0.22,
        hspace=0.32,
    )

    for index, entry in enumerate(report.stages):
        row, column = divmod(index, columns)
        ax = axes[row, column]
        matrix = np.asarray(entry.confusion, dtype=float)
        totals = matrix.sum(axis=1, keepdims=True)
        recall = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)
        grid = np.arange(len(classes) + 1)
        ax.pcolormesh(
            grid,
            grid,
            recall,
            cmap=BLUE_RAMP,
            vmin=0.0,
            vmax=1.0,
            edgecolors=SURFACE,
            linewidth=1.8,
            shading="flat",
        )
        ax.set_xlim(0, len(classes))
        ax.set_ylim(len(classes), 0)
        ax.set_aspect("equal")
        hide_frame(ax)
        ax.set_xticks(np.arange(len(classes)) + 0.5)
        ax.set_yticks(np.arange(len(classes)) + 0.5)
        ax.set_xticklabels(classes if row == rows - 1 else [])
        ax.set_yticklabels(classes if column == 0 else [])
        ax.tick_params(
            colors=TEXT_SECONDARY, labelsize=st.preset_size("note"), length=0
        )
        for true_index in range(len(classes)):
            for pred_index in range(len(classes)):
                value = matrix[true_index, pred_index]
                if value <= 0:
                    continue
                _num(
                    ax,
                    pred_index + 0.5,
                    true_index + 0.5,
                    fmt_int(value),
                    tier="note",
                    color=readable_on(
                        BLUE_RAMP(min(recall[true_index, pred_index], 1.0))
                    ),
                    ha="center",
                )
        st.panel_title(
            ax, f"{entry.stage} · n={entry.n:,} · {percent(entry.accuracy, 0)}"
        )
        if row == rows - 1:
            ax.set_xlabel("Predicted", labelpad=5)
        if column == 0:
            ax.set_ylabel("True", labelpad=5)

    for index in range(stage_count, rows * columns):
        row, column = divmod(index, columns)
        axes[row, column].set_visible(False)

    if title is None:
        title = _finding_confusions(report)
    total_errors = int(root["errors"].sum())
    if subtitle is None:
        subtitle = _subtitle(
            report, root, extra=f"{len(classes)} classes · {total_errors} errors"
        )
    if footnote is None:
        footnote = (
            "Cell shading = recall (row-normalised) · labels are raw counts · "
            "one panel per deciding stage"
        )
    draw_frame(fig, title, subtitle, footnote)
    apply_annotations(axes[0, 0], annotations)
    return fig


# ---------------------------------------------------------------------------
# counterfactuals
# ---------------------------------------------------------------------------
def plot_counterfactual(
    report: PipelineReport,
    title: str | None = None,
    subtitle: str | None = None,
    footnote: str | None = None,
    *,
    annotations: Any = None,
    highlight: str | None = None,
    xlabel: str | None = None,
) -> Figure:
    """Current accuracy against the oracle-per-stage accuracy (removal as whisker)."""
    table = report.counterfactual.clone()
    if table.is_empty():
        raise ValueError("the report has no counterfactual block")
    table = table.sort(["delta_oracle", "n"], descending=[True, True])
    removal = table["removal_accuracy"].cast(pl.Float64).to_numpy().astype(float)
    has_removal = bool(np.isfinite(removal).any())
    count = len(table)
    baseline = float(table["global_accuracy"][0])
    focus_index = 0
    if highlight is not None and str(highlight) in set(table["stage"].to_list()):
        focus_index = int(
            np.flatnonzero(table["stage"].to_numpy() == str(highlight))[0]
        )

    fig, ax, _own = st.setup(
        None,
        (10.0, max(4.2, 0.60 * count + 2.6)),
        top=0.76,
        bottom=0.19,
        left=0.21,
        right=0.94,
    )
    axes_style(ax, "x")
    st.baseline_zero(ax, "x")
    positions = np.arange(count, dtype=float)
    values = table["oracle_accuracy"].to_numpy().astype(float)
    ax.barh(
        positions,
        values,
        height=0.58,
        color=accent_colors(count, focus_index),
        edgecolor=SURFACE,
        linewidth=_GAP,
        zorder=3,
    )
    if has_removal:
        for position, oracle, removed in zip(positions, values, removal, strict=False):
            if not np.isfinite(removed):
                continue
            ax.plot(
                [min(oracle, removed), max(oracle, removed)],
                [position, position],
                color=TEXT_SECONDARY,
                linewidth=1.1,
                zorder=4,
            )
            ax.plot(
                [removed],
                [position],
                marker="|",
                markersize=9,
                color=TEXT_SECONDARY,
                zorder=5,
            )
    for position, row in enumerate(table.iter_rows(named=True)):
        _num(
            ax,
            row["oracle_accuracy"] + 0.012,
            position,
            f"{percent(row['oracle_accuracy'], 1)} ({st.points(row['delta_oracle'])})",
            tier="note",
            color=TEXT_PRIMARY if position == focus_index else TEXT_SECONDARY,
            weight="semibold" if position == focus_index else "normal",
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.0},
        )
    ax.axvline(
        baseline,
        color=TEXT_SECONDARY,
        linewidth=1.1,
        linestyle=(0, (4, 3)),
        zorder=2,
    )
    ax.annotate(
        f"Current {percent(baseline)}",
        xy=(baseline, 1.005),
        xycoords=("data", "axes fraction"),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=st.preset_size("note"),
        color=TEXT_SECONDARY,
        bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.0},
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(
        [
            f"{row['stage']}\n{percent(row['share'], 0)} of rows"
            for row in table.iter_rows(named=True)
        ]
    )
    for tick, position in zip(ax.get_yticklabels(), positions, strict=False):
        if position == focus_index:
            tick.set_color(TEXT_PRIMARY)
            tick.set_fontweight("semibold")
    ax.invert_yaxis()
    ax.set_xlim(0, 1.06)
    percent_axis(ax, "x", values=np.concatenate([values, [baseline]]))
    ax.set_xlabel(xlabel or "Accuracy on all rows (%)", labelpad=8)
    ax.set_ylim(count - 0.45, -0.55)

    top = table.row(0, named=True)
    if title is None:
        if float(top["delta_oracle"]) <= 0:
            title = f"No stage can improve accuracy above {percent(baseline)}"
        else:
            title = (
                f"Making {top['stage']} perfect lifts accuracy from "
                f"{percent(baseline)} to {percent(top['oracle_accuracy'])} "
                f"({st.points(top['delta_oracle'])})"
            )
    stage_frame = _stage_frame(report)
    if subtitle is None:
        subtitle = _subtitle(report, stage_frame)
    if footnote is None:
        footnote = "Bar = accuracy if this stage were perfect · " + (
            "whisker = accuracy if those rows took the fallback prediction"
            if has_removal
            else "removal not computed (no fallback prediction column)"
        )
    draw_frame(fig, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig
