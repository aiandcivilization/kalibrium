"""Shared imports, style re-exports, and headline chart for ``kalibrium.plots``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.patches import Patch
from kalibrium import plot_style as st
from kalibrium.plot_style import (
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
    from kalibrium.ontology import DiffSummary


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
