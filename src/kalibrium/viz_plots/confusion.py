"""Confusion matrix panels and side-by-side comparison charts."""

from __future__ import annotations

from kalibrium.viz_plots.common import *  # noqa: F403
from kalibrium.viz_plots.common import (
    _float_array,
    _focus_name,
    _label_text,
    _num,
    _rate,
    _title_verb,
    _value_label,
)

# -- confusion matrices ----------------------------------------------------


def _check_cm(cm: Sequence[Sequence[float]], labels: Sequence[str]) -> np.ndarray:
    matrix = np.asarray(cm, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("cm must be a square 2-D matrix")
    if matrix.shape[0] != len(labels):
        raise ValueError("cm size must match the number of labels")
    if np.isnan(matrix).any():
        raise ValueError("cm contains NaN")
    return matrix


def _normalise_cm(matrix: np.ndarray, mode: str | None) -> np.ndarray:
    if mode is None:
        return matrix
    if mode == "true":
        denominator = matrix.sum(axis=1, keepdims=True)
    elif mode == "pred":
        denominator = matrix.sum(axis=0, keepdims=True)
    elif mode == "all":
        denominator = np.array([[matrix.sum()]])
    else:
        raise ValueError(f"unsupported normalisation: {mode!r}")
    return np.divide(
        matrix, denominator, out=np.zeros_like(matrix), where=denominator > 0
    )


def _cm_stats(matrix: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, int]:
    total = float(matrix.sum())
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    recall = np.divide(
        np.diag(matrix), support, out=np.zeros_like(support), where=support > 0
    )
    return accuracy, recall, predicted, int(total)


def _worst_confusion(matrix: np.ndarray, labels: Sequence[str]) -> tuple[int, int, int]:
    off = matrix.copy()
    np.fill_diagonal(off, 0.0)
    row, col = np.unravel_index(int(np.argmax(off)), off.shape)
    return int(row), int(col), int(off[row, col])


def _draw_confusion(
    ax: Axes,
    matrix: np.ndarray,
    labels: Sequence[str],
    *,
    normalised: bool,
    show_y: bool,
    row_totals: np.ndarray | None = None,
    vmax: float | None = None,
) -> None:
    """One matrix panel: sequential blue, counts or percentages.

    ``vmax`` fixes the top of the colour ramp.  A percentage matrix passes
    ``vmax=1.0`` so recall and precision share one gradient and a 94 % cell has
    the same colour in both panels.
    """
    count = matrix.shape[0]
    ceiling = (
        float(vmax)
        if vmax is not None
        else (float(matrix.max()) if matrix.size and matrix.max() > 0 else 1.0)
    )
    ceiling = max(ceiling, 1e-12)
    grid = np.arange(count + 1)
    ax.pcolormesh(
        grid,
        grid,
        matrix,
        cmap=BLUE_RAMP,
        vmin=0.0,
        vmax=ceiling,
        edgecolors=SURFACE,
        linewidth=2.0,
        shading="flat",
    )
    ax.set_xlim(0, count)
    ax.set_ylim(count, 0)
    ax.set_aspect("equal")
    hide_frame(ax)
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
            value = float(matrix[row, col])
            if normalised:
                text = "0%" if value < 0.005 else percent(value, 0)
                colour = readable_on(BLUE_RAMP(min(max(value, 0.0) / ceiling, 1.0)))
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
            colour = readable_on(BLUE_RAMP(min(value / ceiling, 1.0)))
            _num(
                ax,
                col + 0.5,
                row + 0.5,
                fmt_int(value),
                color=colour,
                ha="center",
                tier="body",
            )
            if row_totals is not None and row_totals[row] > 0:
                share = value / row_totals[row]
                share_text = "<1%" if share < 0.005 else percent(share, 0)
                _num(
                    ax,
                    col + 0.5,
                    row + 0.66,
                    share_text,
                    color=colour,
                    ha="center",
                    tier="note",
                )


def plot_confusion_matrix(
    cm: Sequence[Sequence[float]],
    labels: Sequence[str],
    normalize: str | None = None,
    title: str | None = None,
    ax: Axes | None = None,
    *,
    subtitle: str | None = None,
    footnote: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    annotations: Any = None,
) -> Figure:
    """Confusion matrix in counts (count + row share) or row/column share."""
    matrix = _check_cm(cm, labels)
    accuracy, recall, _predicted, total = _cm_stats(matrix)
    display = _normalise_cm(matrix, normalize)
    size = 6.4 if len(labels) <= 6 else 6.4 + 0.35 * (len(labels) - 6)
    fig, ax, own = setup(ax, (size, size), top=0.80, bottom=0.15, left=0.17, right=0.96)
    _draw_confusion(
        ax,
        display,
        labels,
        normalised=normalize is not None,
        show_y=True,
        row_totals=matrix.sum(axis=1) if normalize is None else None,
    )
    ax.set_xlabel(xlabel or "Predicted label", labelpad=9)
    ax.set_ylabel(ylabel or "True label", labelpad=9)

    if title is None:
        if normalize == "true":
            weakest = int(np.argmin(np.where(np.isfinite(recall), recall, 1.0)))
            if recall[weakest] >= 0.995:
                title = "Every class recovers all of its rows"
            else:
                title = (
                    f"{_label_text(labels[weakest])} recovers only "
                    f"{percent(recall[weakest], 0)} of its rows"
                )
        elif normalize == "pred":
            precision = np.divide(
                np.diag(matrix),
                matrix.sum(axis=0),
                out=np.zeros(len(labels)),
                where=matrix.sum(axis=0) > 0,
            )
            weakest = int(np.argmin(np.where(np.isfinite(precision), precision, 1.0)))
            title = (
                f"'{labels[weakest]}' predictions are right only "
                f"{percent(precision[weakest], 0)} of the time"
            )
        elif normalize == "all":
            title = f"{percent(accuracy)} of all cells land on the diagonal"
        else:
            worst_row, worst_col, worst_count = _worst_confusion(matrix, labels)
            if worst_count > 0:
                support = int(matrix[worst_row].sum())
                title = (
                    f"{worst_count} of {support:,} '{labels[worst_row]}' rows "
                    f"are read as '{labels[worst_col]}'"
                )
            else:
                title = f"{percent(accuracy)} of rows land on the diagonal"
    scope = {
        None: "counts, row share below",
        "true": "row-normalised (recall)",
        "pred": "column-normalised (precision)",
        "all": "normalised by total",
    }[normalize]
    if subtitle is None:
        subtitle = f"n = {total:,} rows · {len(labels)} classes · {scope}"
    if footnote is None:
        footnote = "Diagonal = correct predictions · sequential blue = density"
    if own:
        frame(fig, title, subtitle, footnote)
    else:
        finish(fig, ax, own, title, subtitle, footnote)
    apply_annotations(ax, annotations)
    return fig


def plot_confusion_pair(
    cm_counts: Sequence[Sequence[float]],
    labels: Sequence[str],
    title: str | None = None,
    *,
    subtitle: str | None = None,
    footnote: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    annotations: Any = None,
    panel_titles: Sequence[str] | None = None,
) -> Figure:
    """Recall and precision matrices, side by side on one percentage ramp.

    Each cell is a percentage: recall divides by the row total, precision by
    the column total.  Both panels share the 0-100 % colour ramp, so a 90 %
    recall cell and a 90 % precision cell have the same colour.  Counts are
    not shown: the matrices answer *where* the errors are, not *how many* rows
    the study holds.
    """
    matrix = _check_cm(cm_counts, labels)
    accuracy, recall, _predicted, _total = _cm_stats(matrix)
    recall_matrix = _normalise_cm(matrix, "true")
    precision_matrix = _normalise_cm(matrix, "pred")

    ensure_style()
    fig, axes = st.canvas(
        (10.6, 4.9),
        cols=2,
        top=0.79,
        bottom=0.16,
        left=0.085,
        right=0.985,
        wspace=0.12,
    )
    left_ax, right_ax = axes[0, 0], axes[0, 1]
    _draw_confusion(
        left_ax, recall_matrix, labels, normalised=True, show_y=True, vmax=1.0
    )
    _draw_confusion(
        right_ax, precision_matrix, labels, normalised=True, show_y=False, vmax=1.0
    )
    names = panel_titles or ("Recall", "Precision")
    for panel, name in zip((left_ax, right_ax), names, strict=False):
        panel_title(panel, name)
        panel.set_xlabel(xlabel or "Predicted label", labelpad=7)
    left_ax.set_ylabel(ylabel or "True label", labelpad=9)

    weakest_recall = int(np.argmin(np.where(np.isfinite(recall), recall, 1.0)))
    if title is None:
        title = (
            f"{percent(accuracy, 0)} of rows are right; {labels[weakest_recall]} "
            f"recovers {percent(recall[weakest_recall], 0)} of its rows"
        )
    frame(fig, title, subtitle, footnote)
    apply_annotations(left_ax, annotations)
    return fig
