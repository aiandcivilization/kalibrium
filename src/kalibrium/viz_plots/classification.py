"""Period metric trends, per-class bars, and class distributions."""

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
