"""Predicted-vs-actual, residual, interval coverage, PIT, and pinball plots."""

from __future__ import annotations

from kalibrium.viz_ml.imbalance import *  # noqa: F403
from kalibrium.viz_ml.imbalance import _EXCLUDED_COLUMNS, _label, _num, _value_text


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
