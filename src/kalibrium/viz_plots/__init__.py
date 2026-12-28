"""Static editorial matplotlib charts for ML studies."""

from kalibrium.viz_plots.calibration import *  # noqa: F403
from kalibrium.viz_plots.classification import *  # noqa: F403
from kalibrium.viz_plots.common import *  # noqa: F403
from kalibrium.viz_plots.comparison import *  # noqa: F403
from kalibrium.viz_plots.confusion import *  # noqa: F403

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
    "FOOTNOTE",
    "GREEN",
    "GRID",
    "MAGENTA",
    "ORANGE",
    "RED",
    "SEQUENTIAL_BLUE",
    "STATUS",
    "SURFACE",
    "TEXT_PRIMARY",
    "TEXT_SECONDARY",
    "VIOLET",
    "YELLOW",
    "apply_style",
    "plot_checkpoint_benchmark",
    "plot_class_distribution",
    "plot_confusion_matrix",
    "plot_confusion_pair",
    "plot_coverage_curve",
    "plot_dataset_diff",
    "plot_headline",
    "plot_leaderboard",
    "plot_learning_curve",
    "plot_metric_by_period",
    "plot_per_class_bars",
    "plot_reliability_diagram",
    "plot_set_size_hist",
    "plot_stacked_share",
    "save_figure",
]
