"""One editorial style engine for every kalibrium chart.

The module is the single home of the chart charter: the neutral palette, the
three text tiers (title / body / note), the ``report`` and ``slide`` size
presets, the bundled Inter font and its tabular-figure twin, the narrative
title frame, percent axes, direct line-end labels, leader-line annotations and
the colour-vision-deficiency check.

Every plotting module (``plots``, ``plots_ml``, ``plots_pipeline``) imports its
style from here and never redefines a colour or a font size.

Design rules enforced here (FT / Economist / Datawrapper practice):

* one accent (``#2a78d6``) and warm context grey (``#b9b7b0``) by default;
* a categorical palette only when the categories are themselves the message;
* at most three text sizes in one figure, the smallest >= 60 % of the largest;
* rates on a percent axis, never ``0.8`` where the title says ``80 %``;
* a left-aligned narrative title, a context subtitle and a source note;
* no top/right spines, one recessive grid axis, no chart border.

The bundled fonts are the Inter static instances (SIL Open Font License, see
``fonts/OFL.txt``): Regular, SemiBold, Bold plus two tabular-digit variants used
for numeric labels.  They are registered with ``fontManager.addfont`` at import
time; nothing touches the network.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import matplotlib as mpl
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.ticker import PercentFormatter

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# -- palette ---------------------------------------------------------------

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#8a8984"  # decorative only: below 4.5:1 on the surface, never text
GRID = "#e4e3df"
BORDER = "#d7d5cf"
CONTEXT = "#b9b7b0"

ACCENT = "#2a78d6"
ACCENT_SOFT = "#86b6ef"
BLUE = ACCENT
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
MAGENTA = "#e87ba4"
GREEN = "#008300"
VIOLET = "#6250d6"
RED = "#e34948"

CATEGORICAL: tuple[str, ...] = (
    BLUE,
    ORANGE,
    AQUA,
    YELLOW,
    MAGENTA,
    GREEN,
    VIOLET,
    RED,
)

SEQUENTIAL_BLUE: tuple[str, ...] = (
    "#eef4fc",
    "#cde2fb",
    "#b7d3f6",
    "#9ec5f4",
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#184f95",
    "#104281",
    "#0d366b",
)

DIVERGING_BLUE = BLUE
DIVERGING_GRAY = "#f0efec"
DIVERGING_RED = RED

STATUS: dict[str, str] = {
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}

BLUE_RAMP = LinearSegmentedColormap.from_list("ml_blue", SEQUENTIAL_BLUE)
SEQUENTIAL_RAMP = BLUE_RAMP

FOOTNOTE = "Source: kalibrium evaluation data"

# -- size presets ----------------------------------------------------------

PRESETS: dict[str, dict[str, float]] = {
    "report": {
        "title": 16.0,
        "body": 10.5,
        "note": 9.5,
        "display": 44.0,
        "scale": 1.0,
        "dpi": 200,
    },
    "slide": {
        "title": 26.0,
        "body": 19.0,
        "note": 16.0,
        "display": 72.0,
        "scale": 1.32,
        "dpi": 180,
    },
}
DEFAULT_PRESET = "report"

_PRESET = DEFAULT_PRESET
_STYLE_APPLIED = False

# -- fonts -----------------------------------------------------------------

_FONT_DIR = Path(__file__).with_name("fonts")
_FONT_FILES = (
    "Inter-Regular.ttf",
    "Inter-SemiBold.ttf",
    "Inter-Bold.ttf",
    "InterTabular-Regular.ttf",
    "InterTabular-SemiBold.ttf",
)
FONT_FAMILY = "Inter"
TABULAR_FAMILY = "Inter Tabular"
FONT_FALLBACKS: tuple[str, ...] = (
    "Inter",
    "Source Sans 3",
    "Source Sans Pro",
    "IBM Plex Sans",
    "Arial",
    "Helvetica",
    "DejaVu Sans",
)

_FONT_STATE: dict[str, Any] = {
    "family": "DejaVu Sans",
    "stack": ["DejaVu Sans"],
    "path": "",
    "bundled": False,
    "tabular": False,
    "available": [],
}
_FONTS_REGISTERED = False


def register_fonts() -> dict[str, Any]:
    """Register the bundled Inter TTFs once and resolve the best family."""
    global _FONTS_REGISTERED
    if not _FONTS_REGISTERED:
        for name in _FONT_FILES:
            path = _FONT_DIR / name
            if path.exists():
                try:
                    font_manager.fontManager.addfont(str(path))
                except (OSError, RuntimeError):
                    continue
        _FONTS_REGISTERED = True

    available = sorted({entry.name for entry in font_manager.fontManager.ttflist})
    stack: list[str] = []
    chosen = ""
    chosen_path = ""
    for family in FONT_FALLBACKS:
        matches = [
            entry for entry in font_manager.fontManager.ttflist if entry.name == family
        ]
        if not matches:
            continue
        stack.append(family)
        if not chosen:
            chosen = family
            chosen_path = matches[0].fname
    if not chosen:
        chosen, chosen_path = "DejaVu Sans", ""
        stack = ["DejaVu Sans"]

    tabular = any(
        entry.name == TABULAR_FAMILY for entry in font_manager.fontManager.ttflist
    )
    _FONT_STATE.update(
        {
            "family": chosen,
            "stack": stack,
            "path": chosen_path,
            "bundled": Path(chosen_path).parent == _FONT_DIR if chosen_path else False,
            "tabular": tabular,
            "available": [
                name for name in (FONT_FAMILY, TABULAR_FAMILY) if name in available
            ],
        }
    )
    return dict(_FONT_STATE)


def font_report() -> dict[str, Any]:
    """Resolved font state: family, file, bundled?, tabular available?"""
    if not _FONT_STATE["path"] and not _STYLE_APPLIED:
        register_fonts()
    return dict(_FONT_STATE)


def active_font() -> str:
    """Family actually used by rcParams (``Inter`` when the bundle loaded)."""
    register_fonts()
    return str(_FONT_STATE["family"])


def tabular_family() -> str:
    """Family for numeric labels, tabular when the bundled variant exists."""
    register_fonts()
    return TABULAR_FAMILY if _FONT_STATE["tabular"] else str(_FONT_STATE["family"])


def numeric_properties(
    size: float | None = None, weight: str = "normal"
) -> dict[str, Any]:
    """``fontproperties`` kwargs for a numeric label (tabular when available)."""
    props: dict[str, Any] = {"family": tabular_family(), "weight": weight}
    if size is not None:
        props["size"] = size
    return props


# -- presets and rcParams --------------------------------------------------


def set_preset(name: str) -> None:
    """Select ``report`` (default) or ``slide`` and reinstall the rcParams."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; expected {sorted(PRESETS)}")
    global _PRESET
    _PRESET = name
    apply_style()


def get_preset() -> str:
    return _PRESET


def preset_size(tier: str) -> float:
    """Size of one text tier: ``title``, ``body``, ``note`` or ``display``."""
    try:
        return float(PRESETS[_PRESET][tier])
    except KeyError as exc:
        raise ValueError(f"unknown text tier {tier!r}") from exc


def size(tier: str) -> float:
    return preset_size(tier)


def figsize(width: float, height: float) -> tuple[float, float]:
    """Scale a base canvas for the active preset."""
    factor = float(PRESETS[_PRESET]["scale"])
    return (round(width * factor, 2), round(height * factor, 2))


def apply_style(preset: str | None = None) -> None:
    """Install the charter into matplotlib's global rcParams."""
    global _STYLE_APPLIED, _PRESET
    if preset is not None:
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; expected {sorted(PRESETS)}")
        _PRESET = preset
    state = register_fonts()
    body = preset_size("body")
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.facecolor": SURFACE,
            "savefig.dpi": int(PRESETS[_PRESET]["dpi"]),
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.25,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": BORDER,
            "axes.linewidth": 0.8,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.labelsize": body,
            "axes.titlesize": body,
            "axes.titleweight": "regular",
            "axes.titlelocation": "left",
            "axes.titlecolor": TEXT_SECONDARY,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
            "axes.prop_cycle": mpl.cycler(color=[ACCENT, *CATEGORICAL[1:]]),
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 1.0,
            "font.family": [state["family"]],
            "font.sans-serif": state["stack"],
            "font.size": body,
            "text.color": TEXT_PRIMARY,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": body,
            "ytick.labelsize": body,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "lines.linewidth": 2.0,
            "lines.markersize": 7.0,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": body,
            "legend.handlelength": 1.4,
            "legend.handletextpad": 0.6,
            "legend.columnspacing": 1.4,
            "legend.borderaxespad": 0.0,
            "figure.autolayout": False,
            "figure.constrained_layout.use": False,
            "patch.linewidth": 0.0,
        }
    )
    _STYLE_APPLIED = True


def ensure_style() -> None:
    if not _STYLE_APPLIED:
        apply_style()


def save_figure(fig: Figure, path: str | Path, dpi: int | None = None) -> Path:
    """Write ``fig`` to ``path`` (PNG unless another suffix is given)."""
    ensure_style()
    target = Path(path)
    if not target.suffix:
        target = target.with_suffix(".png")
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        target,
        dpi=dpi or int(PRESETS[_PRESET]["dpi"]),
        bbox_inches="tight",
        pad_inches=0.28,
        facecolor=fig.get_facecolor(),
    )
    return target


# -- canvas and axes -------------------------------------------------------


def canvas(
    figsize_in: tuple[float, float],
    *,
    rows: int = 1,
    cols: int = 1,
    top: float = 0.78,
    bottom: float = 0.16,
    left: float = 0.09,
    right: float = 0.975,
    wspace: float = 0.24,
    hspace: float = 0.40,
    height_ratios: Sequence[float] | None = None,
) -> tuple[Figure, np.ndarray]:
    """Create a preset-scaled figure with a fixed grid of axes."""
    ensure_style()
    fig = plt.figure(figsize=figsize(*figsize_in))
    grid = fig.add_gridspec(
        rows,
        cols,
        height_ratios=height_ratios,
        top=top,
        bottom=bottom,
        left=left,
        right=right,
        wspace=wspace,
        hspace=hspace,
    )
    axes = np.empty((rows, cols), dtype=object)
    for row in range(rows):
        for col in range(cols):
            axes[row, col] = fig.add_subplot(grid[row, col])
    return fig, axes


def setup(
    ax: Axes | None,
    figsize_in: tuple[float, float],
    **margins: Any,
) -> tuple[Figure, Axes, bool]:
    """Return ``(figure, axis, own_figure)`` for a single-panel chart."""
    if ax is not None:
        return cast("Figure", ax.figure), ax, False
    fig, axes = canvas(figsize_in, **margins)
    return fig, axes[0, 0], True


def axes_style(ax: Axes, grid_axis: str | None = "y") -> None:
    """Recessive frame: no spines, one grid axis, no tick marks."""
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=preset_size("body"), length=0)


def baseline_zero(ax: Axes, axis: str = "x") -> None:
    """Light zero baseline for bars anchored at zero."""
    if axis == "x":
        ax.axvline(0.0, color=BORDER, linewidth=0.8, zorder=2)
    else:
        ax.axhline(0.0, color=BORDER, linewidth=0.8, zorder=2)


def hide_frame(ax: Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    ax.tick_params(length=0)


# -- text ------------------------------------------------------------------

_NOTE_CHAR = 0.50


def _wrap(text: str, fig_width_in: float, fontsize: float, limit: int = 120) -> str:
    """Wrap a title to the canvas width without shrinking the font."""
    if "\n" in text:
        return text
    usable = max(fig_width_in * 0.95, 2.0) * 72.0
    chars = int(usable / (fontsize * 0.47))
    width = max(24, min(limit, chars))
    if len(text) <= width:
        return text
    lines = textwrap.wrap(
        text, width=width, break_long_words=False, break_on_hyphens=False
    )
    if len(lines) == 2 and len(lines[1]) < 0.55 * len(lines[0]):
        words = text.split()
        target = len(text) / 2.0
        best_index = 1
        best_distance = float("inf")
        for index in range(1, len(words)):
            left = len(" ".join(words[:index]))
            distance = abs(left - target)
            if distance < best_distance:
                best_distance = distance
                best_index = index
        candidate = [
            " ".join(words[:best_index]),
            " ".join(words[best_index:]),
        ]
        if max(len(line) for line in candidate) <= width * 1.12:
            lines = candidate
    return "\n".join(lines)


_NUMERIC_LABEL = set("0123456789.,%+-€$ ")


def tabularize_ticks(fig: Figure) -> None:
    """Switch numeric tick labels to the tabular Inter variant."""
    family = TABULAR_FAMILY if _FONT_STATE.get("tabular") else None
    if not family:
        return
    for axis in fig.axes:
        for tick in [*axis.get_xticklabels(), *axis.get_yticklabels()]:
            text = tick.get_text()
            if text and set(text) <= _NUMERIC_LABEL:
                tick.set_family(family)


def frame(
    fig: Figure,
    title: str | None,
    subtitle: str | None = None,
    note: str | None = None,
    *,
    title_color: str = TEXT_PRIMARY,
    subtitle_color: str = TEXT_SECONDARY,
    note_color: str = TEXT_SECONDARY,
    x: float | None = None,
) -> Figure:
    """Draw the editorial header and footer around the axes of ``fig``.

    The header sits above the highest axis, the note at the bottom-left of the
    canvas; both are positioned from the real axes boxes, so constrained layout
    is not required.  Title and subtitle are wrapped, never shrunk.
    """
    ensure_style()
    tabularize_ticks(fig)
    axes = [
        axis
        for axis in fig.axes
        if axis.get_visible() and axis.get_position().height > 0.02
    ]
    if axes:
        top = max(axis.get_position().y1 for axis in axes)
        left = min(axis.get_position().x0 for axis in axes)
    else:
        top, left = 0.86, 0.06
    # A header legend or a wide annotation is not covered by the axes box:
    # include their real extent so the title never lands on top of them.
    try:
        renderer = fig.canvas.get_renderer()
        fig.canvas.draw()
        for axis in axes:
            legend = axis.get_legend()
            if legend is not None:
                box = legend.get_window_extent(renderer).transformed(
                    fig.transFigure.inverted()
                )
                top = max(top, float(box.y1))
            if axis.get_title(loc="left"):
                left_title = getattr(axis, "_left_title", None)
                if left_title is not None:
                    box = left_title.get_window_extent(renderer).transformed(
                        fig.transFigure.inverted()
                    )
                    top = max(top, float(box.y1))
    except (AttributeError, RuntimeError, ValueError):
        pass
    if x is not None:
        left = x
    height_in = max(fig.get_figheight(), 1.0)
    title_size = preset_size("title")
    body_size = preset_size("body")
    note_size = preset_size("note")

    cursor = top + 0.16 / height_in
    if subtitle:
        wrapped = _wrap(subtitle, fig.get_figwidth(), body_size, limit=150)
        lines = wrapped.count("\n") + 1
        fig.text(
            left,
            cursor,
            wrapped,
            ha="left",
            va="bottom",
            fontsize=body_size,
            color=subtitle_color,
        )
        cursor += (lines * body_size * 1.30 / 72.0 + 0.055) / height_in
    if title:
        wrapped = _wrap(title, fig.get_figwidth(), title_size)
        lines = wrapped.count("\n") + 1
        title_height = lines * title_size * 1.22 / 72.0
        y = min(cursor, 0.995 - title_height / height_in)
        fig.text(
            left,
            y,
            wrapped,
            ha="left",
            va="bottom",
            fontsize=title_size,
            fontweight="semibold",
            color=title_color,
        )
    if note:
        wrapped = _wrap(note, fig.get_figwidth(), note_size, limit=190)
        fig.text(
            left,
            0.012,
            wrapped,
            ha="left",
            va="bottom",
            fontsize=note_size,
            color=note_color,
        )
    return fig


def finish(
    fig: Figure,
    ax: Axes,
    own: bool,
    title: str | None,
    subtitle: str | None = None,
    footnote: str | None = None,
) -> Figure:
    """Title block on the figure when we own it, on the axis when borrowed."""
    if own:
        return frame(fig, title, subtitle, footnote)
    tabularize_ticks(fig)
    if title:
        ax.set_title(
            title,
            loc="left",
            fontsize=preset_size("body") + 1.0,
            fontweight="semibold",
            color=TEXT_PRIMARY,
            pad=28,
        )
    if subtitle:
        ax.text(
            0.0,
            1.015,
            subtitle,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=preset_size("note"),
            color=TEXT_SECONDARY,
        )
    if footnote:
        ax.text(
            0.0,
            -0.235,
            footnote,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=preset_size("note"),
            color=TEXT_SECONDARY,
        )
    return fig


def numeric_text(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    *,
    tier: str = "body",
    color: str = TEXT_SECONDARY,
    ha: str = "left",
    va: str = "center",
    weight: str = "normal",
    **kwargs: Any,
) -> None:
    """One numeric label in the tabular variant, sized from a text tier."""
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va=va,
        color=color,
        family=tabular_family(),
        fontsize=preset_size(tier),
        fontweight=weight,
        **kwargs,
    )


def panel_title(ax: Axes, text: str) -> None:
    """Small grey panel heading, left aligned, in the body tier."""
    ax.set_title(
        text,
        loc="left",
        fontsize=preset_size("body"),
        fontweight="regular",
        color=TEXT_SECONDARY,
        pad=9,
    )


_MONTH_FMT = "%b"


def format_periods(periods: Sequence[Any]) -> list[str]:
    """Short period labels: ``Jan`` / ``Jan 25`` / ``2025-01`` / ``12``."""
    import datetime as _datetime

    if len(periods) == 0:
        return []
    first = periods[0]

    def _parse(value: Any) -> _datetime.datetime | None:
        if isinstance(value, _datetime.datetime):
            return value
        if isinstance(value, _datetime.date):
            midnight = _datetime.time()
            return _datetime.datetime.combine(
                _datetime.date(value.year, value.month, value.day), midnight
            )
        if isinstance(value, np.datetime64):
            item = value.astype("datetime64[us]").item()
            return item if isinstance(item, _datetime.datetime) else None
        if isinstance(value, str):
            text = value.strip().replace("/", "-")
            if re.fullmatch(r"\d{4}-\d{1,2}", text):
                text = f"{text}-01"
            try:
                return _datetime.datetime.fromisoformat(text)
            except ValueError:
                return None
        return None

    stamps: list[_datetime.datetime] | None = None
    if isinstance(first, str):
        sample = str(first).strip()
        looks_like_date = bool(
            re.fullmatch(r"\d{4}[-/]\d{1,2}([-/]\d{1,2})?", sample)
            or re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}.*", sample)
        )
        if looks_like_date:
            parsed = [_parse(period) for period in periods]
            if all(stamp is not None for stamp in parsed):
                stamps = [stamp for stamp in parsed if stamp is not None]
    elif isinstance(first, (_datetime.date, np.datetime64)):
        parsed = [_parse(period) for period in periods]
        if all(stamp is not None for stamp in parsed):
            stamps = [stamp for stamp in parsed if stamp is not None]
    if stamps is not None:
        same_year = len({stamp.year for stamp in stamps}) == 1
        fmt = _MONTH_FMT if same_year else f"{_MONTH_FMT} %y"
        return [stamp.strftime(fmt) for stamp in stamps]
    if isinstance(first, (int, float, np.integer, np.floating)):
        return [f"{number:g}" for number in periods]
    return [str(period) for period in periods]


def rotate_labels_if_needed(
    ax: Axes,
    labels: Sequence[str],
    *,
    fontsize: float | None = None,
    threshold: int = 9,
) -> int:
    """Rotate x tick labels 30 degrees only when they would collide."""
    text_labels = [str(label) for label in labels]
    if not text_labels:
        return 0
    longest = max(len(label) for label in text_labels)
    rotate = longest > threshold or len(text_labels) > 12
    if not rotate:
        try:
            renderer = ax.figure.canvas.get_renderer()
            prop = font_manager.FontProperties(
                family=[get_active_family()], size=fontsize or preset_size("body")
            )
            widths = [
                renderer.get_text_width_height_descent(label, prop, False)[0]
                for label in text_labels
            ]
            available = ax.get_window_extent(renderer=renderer).width
            rotate = sum(widths) + 6.0 * len(widths) > available * 0.96
        except (AttributeError, TypeError, RuntimeError):
            rotate = False
    if rotate:
        ax.tick_params(axis="x", labelrotation=30)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
            if fontsize:
                tick.set_fontsize(fontsize)
    return 30 if rotate else 0


def get_active_family() -> str:
    register_fonts()
    return str(_FONT_STATE["family"])


# -- numbers and rates -----------------------------------------------------

_RATE_WORDS = (
    "accuracy",
    "recall",
    "precision",
    "f1",
    "coverage",
    "auc",
    "rate",
    "share",
    "percent",
    "pct",
    "probability",
    "proba",
    "confidence",
    "calibration",
    "ece",
    "mce",
    "brier",
    "entropy",
    "within_1",
    "balanced",
)
_NON_RATE_WORDS = (
    "count",
    "rows",
    "samples",
    "rmse",
    "mae",
    "mape",
    "loss",
    "logloss",
    "pinball",
    "winkler",
    "size",
    "seconds",
    "importance",
    "width",
    "ratio",
    "ir",
    "n_",
    "step",
    "iteration",
    "weight",
    "score",
)


def is_rate(
    values: Sequence[float] | np.ndarray | None = None,
    name: str | None = None,
    ylabel: str | None = None,
) -> bool:
    """True when an axis carries a proportion that must read in percent."""
    names = " ".join(part for part in (name, ylabel) if part).lower()
    if any(word in names for word in _NON_RATE_WORDS):
        return False
    if any(word in names for word in _RATE_WORDS):
        return True
    if values is None:
        return False
    array = np.asarray(values, dtype=float).ravel()
    array = array[np.isfinite(array)]
    if array.size == 0:
        return False
    if float(array.min()) < -0.02 or float(array.max()) > 1.02:
        return False
    return float(np.ptp(array)) <= 1.0


def percent(value: float, decimals: int = 1) -> str:
    """``0.754`` -> ``75.4%``; non-finite -> ``n/a``."""
    number = float(value)
    if not np.isfinite(number):
        return "n/a"
    return f"{number * 100:.{decimals}f}%"


def points(value: float, decimals: int = 1) -> str:
    """Signed percentage-point difference: ``+2.3 pts``."""
    number = float(value) * 100.0
    return f"{number:+.{decimals}f} pts"


def fmt_number(value: float, decimals: int = 2) -> str:
    number = float(value)
    if not np.isfinite(number):
        return "n/a"
    if abs(number) >= 1000:
        return f"{number:,.0f}"
    if abs(number) >= 100:
        return f"{number:,.1f}"
    return f"{number:.{decimals}f}"


def fmt_int(value: float) -> str:
    return f"{round(float(value)):,}"


def fmt_value(value: float, decimals: int = 3) -> str:
    return fmt_number(value, decimals)


def rate_label(text: str) -> str:
    """Add ``(%)`` to a rate axis label unless the unit is already stated."""
    clean = str(text).strip()
    return clean if "%" in clean else f"{clean} (%)"


def percent_axis(
    ax: Axes,
    axis: str = "y",
    *,
    values: Sequence[float] | np.ndarray | None = None,
    decimals: int | None = None,
) -> None:
    """Format one axis as percent; pick 0 or 1 decimal from the spread."""
    if decimals is None:
        spread = 1.0
        if values is not None:
            array = np.asarray(values, dtype=float).ravel()
            array = array[np.isfinite(array)]
            if array.size:
                spread = float(np.ptp(array))
        decimals = 0 if spread >= 0.045 else 1
    formatter = PercentFormatter(xmax=1.0, decimals=decimals)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(formatter)
        ax.xaxis.set_major_locator(
            mpl.ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10])
        )
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_locator(
            mpl.ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10])
        )


def rate_axis(
    ax: Axes,
    axis: str,
    values: Sequence[float] | np.ndarray,
    *,
    name: str | None = None,
    ylabel: str | None = None,
) -> bool:
    """Apply the percent formatter when the values are a rate."""
    if not is_rate(values, name=name, ylabel=ylabel):
        return False
    percent_axis(ax, axis, values=values)
    return True


def format_rate(value: float, decimals: int | None = None) -> str:
    """Rate label with one decimal: ``75.4%``."""
    if decimals is None:
        decimals = 1
    return percent(value, decimals)


# -- colour helpers --------------------------------------------------------

_ACRONYMS = {
    "f1": "F1",
    "f2": "F2",
    "ok": "OK",
    "auc": "AUC",
    "roc": "ROC",
    "pr": "PR",
    "mae": "MAE",
    "rmse": "RMSE",
    "mape": "MAPE",
    "qwk": "QWK",
    "ece": "ECE",
    "mce": "MCE",
    "crps": "CRPS",
    "pit": "PIT",
    "ks": "KS",
    "cv": "CV",
    "ir": "IR",
    "lac": "LAC",
    "aps": "APS",
    "raps": "RAPS",
    "nd": "ND",
    "ci": "CI",
    "nwp": "NWP",
    "ifs": "IFS",
    "catboost": "CatBoost",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "sklearn": "scikit-learn",
    "qra": "QRA",
    "cqr": "CQR",
    "id": "ID",
}


def pretty(name: str) -> str:
    """Readable label: ``macro_f1`` -> ``Macro F1``, ``catboost`` -> ``CatBoost``."""
    words = str(name).replace("-", " ").replace("_", " ").split()
    output: list[str] = []
    for index, word in enumerate(words):
        lowered = word.lower()
        if lowered in _ACRONYMS:
            output.append(_ACRONYMS[lowered])
        elif word.isupper() and len(word) > 1:
            output.append(word)
        elif index == 0 or not output:
            output.append(word[:1].upper() + word[1:])
        else:
            output.append(word)
    return " ".join(output)


def luminance(color: str) -> float:
    """WCAG relative luminance of a hex colour."""
    rgb = np.asarray(to_rgb(color), dtype=float)
    linear = np.where(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2])


def contrast_ratio(a: str, b: str) -> float:
    first, second = sorted((luminance(a), luminance(b)), reverse=True)
    return (first + 0.05) / (second + 0.05)


def readable_on(color: str) -> str:
    """Best text colour on a filled cell: white or near-black, WCAG-aware."""
    return (
        "#ffffff"
        if contrast_ratio("#ffffff", color) >= contrast_ratio(TEXT_PRIMARY, color)
        else TEXT_PRIMARY
    )


def accent_colors(
    count: int,
    focus: int | Sequence[int] | None = None,
    *,
    context: str = CONTEXT,
    accent: str = ACCENT,
) -> list[str]:
    """One accent on the focus item(s), context grey everywhere else."""
    if focus is None:
        focus = 0
    focus_set = {focus} if isinstance(focus, (int, np.integer)) else set(focus)
    return [accent if index in focus_set else context for index in range(count)]


def series_colors(
    count: int,
    *,
    focus: int | None = 0,
    categorical: bool = False,
    context: str = CONTEXT,
) -> list[str]:
    """Accent mode by default; the categorical order on explicit request."""
    if categorical:
        return list(_categorical(count))
    return accent_colors(count, focus if focus is not None else 0, context=context)


def _categorical(count: int) -> list[str]:
    if count <= len(CATEGORICAL):
        return list(CATEGORICAL[:count])
    picks = np.linspace(1, len(SEQUENTIAL_BLUE) - 2, count)
    return [SEQUENTIAL_BLUE[round(position)] for position in picks]


def categorical_colors(count: int) -> list[str]:
    """Fixed categorical order, no cycling past eight hues."""
    return _categorical(count)


# -- annotations -----------------------------------------------------------


def direct_labels(
    ax: Axes,
    points: Sequence[tuple[float, float]],
    labels: Sequence[str],
    *,
    colors: Sequence[str] | None = None,
    x_offset: float = 9.0,
    min_gap: float | None = None,
) -> None:
    """Label the end of each line at the right, pushed apart to avoid overlap."""
    if not points:
        return
    ensure_style()
    body = preset_size("body")
    if min_gap is None:
        min_gap = body * 1.35
    fig = ax.figure
    try:
        renderer = fig.canvas.get_renderer()
        fig.canvas.draw()
    except (AttributeError, RuntimeError):
        renderer = None

    if renderer is None:
        for (x_value, y_value), label in zip(points, labels, strict=False):
            ax.annotate(
                label,
                xy=(x_value, y_value),
                xytext=(x_offset, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=body,
                color=TEXT_SECONDARY,
                annotation_clip=False,
            )
        return

    display = ax.transData.transform(np.asarray(points, dtype=float))
    order = np.argsort(display[:, 1])
    # Enforce a minimum gap upwards from the lowest label.
    adjusted = display[:, 1].copy()
    for index in range(1, len(order)):
        previous = order[index - 1]
        current = order[index]
        if adjusted[current] - adjusted[previous] < min_gap:
            adjusted[current] = adjusted[previous] + min_gap
    for index, (x_value, y_value) in enumerate(points):
        offset = (adjusted[index] - display[index, 1]) * 72.0 / fig.dpi
        ax.annotate(
            labels[index],
            xy=(x_value, y_value),
            xytext=(x_offset, float(offset)),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=body,
            color=(colors[index] if colors else TEXT_SECONDARY),
            annotation_clip=False,
        )


def annotate(
    ax: Axes,
    text: str,
    xy: tuple[float, float],
    xytext: tuple[float, float] = (12.0, 14.0),
    *,
    color: str = TEXT_SECONDARY,
    arrow: bool = True,
    ha: str = "left",
    va: str = "bottom",
    fontsize: float | None = None,
) -> None:
    """One short annotation with a thin leader line, text in text colours."""
    ensure_style()
    props: dict[str, Any] = {}
    if arrow:
        props["arrowprops"] = {
            "arrowstyle": "-",
            "color": TEXT_MUTED,
            "linewidth": 0.8,
            "shrinkA": 2,
            "shrinkB": 5,
        }
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        textcoords="offset points",
        ha=ha,
        va=va,
        fontsize=fontsize or preset_size("note"),
        color=color,
        annotation_clip=False,
        **props,
    )


def apply_annotations(
    ax: Axes,
    annotations: Mapping[str, Any] | Sequence[Any] | None,
) -> None:
    """Apply caller annotations: dicts with ``text``, ``x``, ``y``, ``xytext``.

    Accepted forms: a mapping, a sequence of mappings, or a sequence of
    ``(text, x, y)`` / ``(text, x, y, (dx, dy))`` tuples.  ``color`` accepts
    ``"accent"``, ``"text"`` or a hex value.
    """
    if annotations is None:
        return
    items: list[Any] = (
        [annotations] if isinstance(annotations, Mapping) else list(annotations)
    )
    for item in items:
        if isinstance(item, Mapping):
            text = str(item.get("text", ""))
            x_value = float(item.get("x", item.get("xy", (0.0, 0.0))[0]))
            y_value = float(item.get("y", item.get("xy", (0.0, 0.0))[1]))
            xytext = tuple(item.get("xytext", (12.0, 14.0)))
            color = str(item.get("color", "text"))
            arrow = bool(item.get("arrow", True))
            ha = str(item.get("ha", "left"))
            va = str(item.get("va", "bottom"))
        else:
            values = list(item)
            text = str(values[0])
            x_value, y_value = float(values[1]), float(values[2])
            xytext = tuple(values[3]) if len(values) > 3 else (12.0, 14.0)
            color, arrow, ha, va = "text", True, "left", "bottom"
        palette = {
            "accent": ACCENT,
            "text": TEXT_SECONDARY,
            "muted": TEXT_SECONDARY,
            "primary": TEXT_PRIMARY,
        }
        annotate(
            ax,
            text,
            (x_value, y_value),
            xytext,
            color=palette.get(color, color),
            arrow=arrow,
            ha=ha,
            va=va,
        )


def line_label(
    ax: Axes,
    xy: tuple[float, float],
    text: str,
    *,
    color: str = TEXT_SECONDARY,
    dx: float = 8.0,
    dy: float = 0.0,
) -> None:
    """Direct label for a reference line or a series already at its end."""
    ax.annotate(
        text,
        xy=xy,
        xytext=(dx, dy),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=preset_size("note"),
        color=color,
        annotation_clip=False,
    )


# -- colour-vision-deficiency check ---------------------------------------

# Machado, Oliveira & Fernandes (2009), severity 1.0, applied in linear RGB.
_CVD_MATRICES: dict[str, np.ndarray] = {
    "deuteranopia": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
        dtype=float,
    ),
    "protanopia": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        dtype=float,
    ),
}


def _to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _to_srgb(rgb: np.ndarray) -> np.ndarray:
    return np.where(
        rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(rgb, 1 / 2.4) - 0.055
    )


def simulate_cvd(image: np.ndarray, kind: str) -> np.ndarray:
    """Apply one Machado 2009 matrix to an sRGB image array in ``[0, 1]``."""
    if kind not in _CVD_MATRICES:
        raise ValueError(f"unknown CVD type {kind!r}; expected {sorted(_CVD_MATRICES)}")
    rgb = np.clip(np.asarray(image, dtype=float)[..., :3], 0.0, 1.0)
    linear = _to_linear(rgb)
    simulated = linear @ _CVD_MATRICES[kind].T
    return np.clip(_to_srgb(np.clip(simulated, 0.0, 1.0)), 0.0, 1.0)


def cvd_check(
    png_path: str | Path,
    out_path: str | Path | None = None,
    *,
    dpi: int = 150,
) -> Path:
    """Write a side-by-side original / deuteranopia / protanopia PNG.

    Returns the written path (``<stem>_cvd.png`` by default).  No dependency
    beyond numpy and matplotlib: the Machado 2009 matrices are inlined above.
    """
    ensure_style()
    source = Path(png_path)
    image = mpimg.imread(source)
    if image.dtype != np.float32 and image.shape[-1] == 4:
        image = image.astype(float) / 255.0
    variants = [
        ("Original", np.clip(image[..., :3], 0.0, 1.0)),
        ("Deuteranopia", simulate_cvd(image, "deuteranopia")),
        ("Protanopia", simulate_cvd(image, "protanopia")),
    ]
    width = float(np.asarray(image).shape[1])
    height = float(np.asarray(image).shape[0])
    columns = len(variants)
    figure = plt.figure(figsize=(columns * width / 100.0, height / 100.0 + 0.45))
    for index, (label, panel) in enumerate(variants):
        axis = figure.add_axes(
            (
                float(index / columns),
                0.0,
                float(1.0 / columns),
                float(height / (height + 45.0)),
            )
        )
        axis.imshow(panel)
        axis.set_axis_off()
        axis.set_title(label, loc="left", fontsize=11, color=TEXT_SECONDARY, pad=3)
    target = Path(out_path) if out_path else source.with_name(f"{source.stem}_cvd.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        target,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.10,
        facecolor=SURFACE,
    )
    plt.close(figure)
    return target


def cvd_report(
    paths: Iterable[str | Path], out_dir: str | Path | None = None
) -> list[Path]:
    """Run :func:`cvd_check` over every PNG in ``paths``."""
    written: list[Path] = []
    for path in paths:
        source = Path(path)
        target = Path(out_dir) / f"{source.stem}_cvd.png" if out_dir else None
        written.append(cvd_check(source, target))
    return written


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
    "FONT_FAMILY",
    "FOOTNOTE",
    "GREEN",
    "GRID",
    "MAGENTA",
    "ORANGE",
    "PRESETS",
    "RED",
    "SEQUENTIAL_BLUE",
    "SEQUENTIAL_RAMP",
    "STATUS",
    "SURFACE",
    "TABULAR_FAMILY",
    "TEXT_MUTED",
    "TEXT_PRIMARY",
    "TEXT_SECONDARY",
    "VIOLET",
    "YELLOW",
    "accent_colors",
    "active_font",
    "annotate",
    "apply_annotations",
    "apply_style",
    "axes_style",
    "canvas",
    "categorical_colors",
    "contrast_ratio",
    "cvd_check",
    "cvd_report",
    "direct_labels",
    "ensure_style",
    "figsize",
    "finish",
    "fmt_int",
    "fmt_number",
    "fmt_value",
    "font_report",
    "format_rate",
    "frame",
    "get_preset",
    "hide_frame",
    "is_rate",
    "line_label",
    "luminance",
    "numeric_properties",
    "numeric_text",
    "panel_title",
    "percent",
    "percent_axis",
    "points",
    "pretty",
    "rate_axis",
    "readable_on",
    "register_fonts",
    "save_figure",
    "series_colors",
    "set_preset",
    "setup",
    "simulate_cvd",
    "size",
    "tabular_family",
]
