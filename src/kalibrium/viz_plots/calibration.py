"""Reliability diagrams, conformal coverage curves, and set-size histograms."""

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
