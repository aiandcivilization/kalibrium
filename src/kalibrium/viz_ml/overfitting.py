"""Overfitting curves, CV fold stability, and adversarial validation plots."""

from __future__ import annotations

from kalibrium.viz_ml.imbalance import *  # noqa: F403
from kalibrium.viz_ml.imbalance import _EXCLUDED_COLUMNS, _label, _num, _value_text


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

    from kalibrium.regularization import overfitting_report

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
