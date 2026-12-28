"""Kalibrium — modular, domain-organized ML toolkit.

Public domain namespaces:

- ``kalibrium.data``        — datasets, YAML configs, purged splits, hashing, SQLite store
- ``kalibrium.features``    — transforms, feature selection, time-series engineering, regularization, imbalance
- ``kalibrium.transforms``  — leak-free linear, causal, arcsinh, power, and Johnson SU scalers
- ``kalibrium.nlp``         — text / multi-label primitives and encoder serving
- ``kalibrium.training``    — losses, optimizers, heads/LoRA, Trainer, Numba HEBO HPO, GPU accel
- ``kalibrium.uncertainty`` — calibration, conformal prediction, QRA, thresholds, post-processing
- ``kalibrium.eval``        — evaluation, metrics, paired bootstrap SE, cascade benchmarks
- ``kalibrium.viz``         — editorial matplotlib charts & diagnostic galleries
- ``kalibrium.ops``         — run tracking, Hugging Face Hub, Colab runner, scaffolding
"""

from kalibrium import (
    acceleration,
    bootstrap_stats,
    calibration,
    conformal,
    data,
    eval,
    evaluation,
    feature_selection,
    features,
    nlp,
    ops,
    probabilistic,
    splits,
    timeseries,
    training,
    transforms,
    uncertainty,
    viz,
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
    "transforms",
    "uncertainty",
    "viz",
]
