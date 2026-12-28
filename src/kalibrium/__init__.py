"""Kalibrium — public package entrypoint.

Re-exports the core library implemented under ``ml_tool`` so both
``import kalibrium`` and legacy ``import ml_tool`` work seamlessly.
"""

from ml_tool import (
    acceleration,
    bootstrap_stats,
    calibration,
    conformal,
    evaluation,
    feature_selection,
    probabilistic,
    splits,
    timeseries,
)

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "acceleration",
    "bootstrap_stats",
    "calibration",
    "conformal",
    "evaluation",
    "feature_selection",
    "probabilistic",
    "splits",
    "timeseries",
]
