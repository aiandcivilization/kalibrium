"""Learning curves, leaderboards, stacked shares, dataset diffs, and benchmarks."""

from __future__ import annotations

from kalibrium.viz_plots.common import *  # noqa: F403
from kalibrium.viz_plots.common import (
    _float_array,
    _fmt_headline,
    _focus_name,
    _label_text,
    _num,
    _rate,
    _title_verb,
    _value_label,
)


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
