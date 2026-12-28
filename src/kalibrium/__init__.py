"""Kalibrium — modular, domain-organized ML toolkit.

Public domain namespaces (re-exporting the underlying ``ml_tool`` modules
with zero breaking changes to legacy ``import ml_tool`` callers):

- ``kalibrium.data``        — datasets, YAML configs, purged splits, hashing, SQLite store
- ``kalibrium.features``    — feature selection, time-series engineering, regularization, imbalance
- ``kalibrium.nlp``         — text / multi-label primitives and encoder serving
- ``kalibrium.training``    — losses, optimizers, heads/LoRA, Trainer, Numba HEBO HPO, GPU accel
- ``kalibrium.uncertainty`` — calibration, conformal prediction, QRA, thresholds, post-processing
- ``kalibrium.eval``        — evaluation, metrics, paired bootstrap SE, cascade benchmarks
- ``kalibrium.viz``         — editorial matplotlib charts & diagnostic galleries
- ``kalibrium.ops``         — run tracking, Hugging Face Hub, Colab runner, scaffolding
"""

from kalibrium import (
    data,
    eval,
    features,
    nlp,
    ops,
    training,
    uncertainty,
    viz,
)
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
    "data",
    "eval",
    "evaluation",
    "feature_selection",
    "features",
    "nlp",
    "ops",
    "probabilistic",
    "splits",
    "timeseries",
    "training",
    "uncertainty",
    "viz",
]
