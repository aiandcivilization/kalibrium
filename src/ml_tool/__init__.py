"""Public Python package surface for ``ml_tool``.

Exposes scikit-learn style estimators, post-processing pipelines, dataset/split
utilities, experiment tracking, and PyTorch technique building blocks with PEP
562 lazy attribute loading so ``import ml_tool`` never requires optional
``[cli]``, ``[plots]``, ``[hub]``, or ``[train]`` dependencies.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.4.0"

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "acceleration",
        "bootstrap_stats",
        "calibration",
        "checkpoint_publication",
        "cli",
        "configs",
        "conformal",
        "dataset",
        "datasets",
        "early_stopping",
        "evaluation",
        "hashing",
        "hub",
        "imbalance",
        "layout",
        "metrics",
        "migrate",
        "multilabel_thresholds",
        "nlp",
        "ontology",
        "pipeline_benchmark",
        "plot_style",
        "plots",
        "plots_gallery",
        "plots_ml",
        "plots_ml_gallery",
        "plots_pipeline",
        "postprocess",
        "probabilistic",
        "regularization",
        "remote_colab",
        "scaffold",
        "serving",
        "splits",
        "store",
        "technique_hpo",
        "technique_losses",
        "technique_modules",
        "technique_optimizers",
        "technique_trainer",
        "techniques",
        "thresholds",
        "timeseries",
        "tracking",
    }
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Datasets & splits
    "Dataset": ("ml_tool.dataset", "Dataset"),
    "Fold": ("ml_tool.dataset", "Fold"),
    "ExplicitSplitter": ("ml_tool.splits", "ExplicitSplitter"),
    "RandomSplitter": ("ml_tool.splits", "RandomSplitter"),
    "TemporalSplitter": ("ml_tool.splits", "TemporalSplitter"),
    "WalkForwardSplitter": ("ml_tool.splits", "WalkForwardSplitter"),
    "PurgedTimeSeriesSplitter": ("ml_tool.splits", "PurgedTimeSeriesSplitter"),
    "audit_temporal_split": ("ml_tool.splits", "audit_temporal_split"),
    "KFoldSplitter": ("ml_tool.splits", "KFoldSplitter"),
    "SplitPlan": ("ml_tool.splits", "SplitPlan"),
    "SplitError": ("ml_tool.splits", "SplitError"),
    "TimeSeriesFeatureSpec": ("ml_tool.timeseries", "TimeSeriesFeatureSpec"),
    "add_time_series_features": ("ml_tool.timeseries", "add_time_series_features"),
    "audit_feature_leakage": ("ml_tool.timeseries", "audit_feature_leakage"),
    # Tracking & persistence
    "Store": ("ml_tool.store", "Store"),
    "ProjectNotFound": ("ml_tool.store", "ProjectNotFound"),
    "Tracker": ("ml_tool.tracking", "Tracker"),
    "RunHandle": ("ml_tool.tracking", "RunHandle"),
    "CheckpointPublication": (
        "ml_tool.checkpoint_publication",
        "CheckpointPublication",
    ),
    # Calibration, thresholding & conformal
    "BaseCalibrator": ("ml_tool.calibration", "BaseCalibrator"),
    "TemperatureScaler": ("ml_tool.calibration", "TemperatureScaler"),
    "OrdinalTemperatureScaler": ("ml_tool.calibration", "OrdinalTemperatureScaler"),
    "PlattScaler": ("ml_tool.calibration", "PlattScaler"),
    "IsotonicCalibrator": ("ml_tool.calibration", "IsotonicCalibrator"),
    "IsotonicRegressionCalibrator": (
        "ml_tool.calibration",
        "IsotonicRegressionCalibrator",
    ),
    "BetaCalibrator": ("ml_tool.calibration", "BetaCalibrator"),
    "VennAbersCalibrator": ("ml_tool.calibration", "VennAbersCalibrator"),
    "QuantileIsotonicCalibrator": ("ml_tool.calibration", "QuantileIsotonicCalibrator"),
    "CALIBRATORS": ("ml_tool.calibration", "CALIBRATORS"),
    "REGRESSION_CALIBRATORS": ("ml_tool.calibration", "REGRESSION_CALIBRATORS"),
    "MultilabelPlattCalibrator": (
        "ml_tool.multilabel_thresholds",
        "MultilabelPlattCalibrator",
    ),
    "MultilabelThresholdOptimizer": (
        "ml_tool.multilabel_thresholds",
        "MultilabelThresholdOptimizer",
    ),
    "ThresholdOptimizer": ("ml_tool.thresholds", "ThresholdOptimizer"),
    "SplitConformalClassifier": ("ml_tool.conformal", "SplitConformalClassifier"),
    "RPSOrdinalConformal": ("ml_tool.conformal", "RPSOrdinalConformal"),
    "SplitConformalRegressor": ("ml_tool.conformal", "SplitConformalRegressor"),
    "ConformalizedQuantileRegressor": (
        "ml_tool.conformal",
        "ConformalizedQuantileRegressor",
    ),
    "ConformalPIDRegressor": ("ml_tool.conformal", "ConformalPIDRegressor"),
    "WeightedConformalRegressor": ("ml_tool.conformal", "WeightedConformalRegressor"),
    "EnsembleConformalQuantileRegressor": (
        "ml_tool.conformal",
        "EnsembleConformalQuantileRegressor",
    ),
    "PostProcessingPipeline": ("ml_tool.postprocess", "PostProcessingPipeline"),
    # Training, NLP, serving, probabilistic, HPO & pipelines
    "EarlyStopping": ("ml_tool.early_stopping", "EarlyStopping"),
    "StopDecision": ("ml_tool.early_stopping", "StopDecision"),
    "EncoderClassifier": ("ml_tool.serving", "EncoderClassifier"),
    "LabelSchema": ("ml_tool.nlp", "LabelSchema"),
    "TextCleaner": ("ml_tool.nlp", "TextCleaner"),
    "TextDataset": ("ml_tool.nlp", "TextDataset"),
    "EmbeddingSpec": ("ml_tool.nlp", "EmbeddingSpec"),
    "MultiLabelReport": ("ml_tool.nlp", "MultiLabelReport"),
    "QuantileRegressionAveraging": (
        "ml_tool.probabilistic",
        "QuantileRegressionAveraging",
    ),
    "CascadePipeline": ("ml_tool.pipeline_benchmark", "CascadePipeline"),
    "PipelineBenchmark": ("ml_tool.pipeline_benchmark", "PipelineBenchmark"),
    "HEBOOptimizer": ("ml_tool.technique_hpo", "HEBOOptimizer"),
    "ParameterSpace": ("ml_tool.technique_hpo", "ParameterSpace"),
    "HpoParam": ("ml_tool.technique_hpo", "HpoParam"),
    "Technique": ("ml_tool.techniques", "Technique"),
    "BatchScheduleConfig": ("ml_tool.technique_trainer", "BatchScheduleConfig"),
    "EvaluationBatchMixin": ("ml_tool.technique_trainer", "EvaluationBatchMixin"),
    "TechniqueLossMixin": ("ml_tool.technique_trainer", "TechniqueLossMixin"),
    "AttentionBackendConfig": ("ml_tool.acceleration", "AttentionBackendConfig"),
    "BatchSizeEstimate": ("ml_tool.acceleration", "BatchSizeEstimate"),
    "BatchSizeEstimator": ("ml_tool.acceleration", "BatchSizeEstimator"),
    "KernelAccelerationConfig": ("ml_tool.acceleration", "KernelAccelerationConfig"),
    "InferenceOptimizationConfig": (
        "ml_tool.acceleration",
        "InferenceOptimizationConfig",
    ),
    "estimate_batch_size": ("ml_tool.acceleration", "estimate_batch_size"),
    "hardware_capabilities": ("ml_tool.acceleration", "hardware_capabilities"),
    "make_technique_trainer_class": (
        "ml_tool.technique_trainer",
        "make_technique_trainer_class",
    ),
    "build_technique_trainer": ("ml_tool.technique_trainer", "build_technique_trainer"),
}

__all__ = ["__version__", *sorted(_LAZY_EXPORTS), *sorted(_LAZY_SUBMODULES)]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        module = importlib.import_module(f"ml_tool.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module 'ml_tool' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
