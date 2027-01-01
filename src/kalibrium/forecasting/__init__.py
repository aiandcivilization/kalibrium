"""Probabilistic time-series forecasting, conformal pools, causal audit & recalibration.

Integrates MIT-licensed pure-NumPy engines (Copyright (c) 2026 Valery Manokhin)
from ``conformalforecasting`` and ``csp-forecaster`` alongside Kalibrium-native
ForecastZero / FM-ConformalBench recalibration wrappers and calibration metrics.

Namespaces:
    - Statistical & analytical conformal forecasters (``ConformalAutoForecast``,
      ``ConformalAutoARIMA``, ``ConformalAutoETS``, ``ConformalSCUM``,
      ``ConformalNBEATS``, ``ConformalNHITS``, ``ConformalMSSA``, etc.)
    - Conformal Seasonal Pools (``CSPForecaster``, ``CSP``, ``CSPPlus``, ``CSPUltra``)
    - Causal conformal audit suite (``certify_causal_conformal``, etc.)
    - Online recalibrators (``ScaledCQRCalibrator``, ``ACICQRCalibrator``)
    - Evaluation & calibration diagnostics (``wis``, ``amce``, ``relative_wis``,
      ``band_bloat_ratio``, ``saturation_rate``, ``evaluate``, etc.)
"""

from __future__ import annotations

from kalibrium.forecasting._vendor.conformalforecasting import (
    ConformalADIDA,
    ConformalAutoARIMA,
    ConformalAutoCES,
    ConformalAutoETS,
    ConformalAutoForecast,
    ConformalAutoIntermittent,
    ConformalAutoMFLES,
    ConformalAutoTBATS,
    ConformalAutoTheta,
    ConformalCrostonClassic,
    ConformalCrostonOptimized,
    ConformalCrostonSBA,
    ConformalDampedHolt,
    ConformalForecast,
    ConformalHolt,
    ConformalHoltWinters,
    ConformalIMAPA,
    ConformalMSSA,
    ConformalMSTL,
    ConformalMultHoltWinters,
    ConformalNBEATS,
    ConformalNBEATSConfig,
    ConformalNHITS,
    ConformalNHITSConfig,
    ConformalRenewal,
    ConformalSCUM,
    ConformalSES,
    ConformalSSA,
    ConformalSTLF,
    ConformalTBATS,
    ConformalTheta,
    ConformalTSB,
    ForecastResult,
    MSSAForecastResult,
    MSSAImputeResult,
    UnivariateResult,
)
from kalibrium.forecasting._vendor.csp_forecaster import (
    CSP,
    ConformalSeasonalPool,
    CSPAutoACF,
    CSPForecaster,
    CSPPlus,
    CSPUltra,
    PredictionInterval,
    PredictionResult,
    RollingQuantile,
)
from kalibrium.forecasting.causal_audit import (
    CausalAuditCheck,
    CausalConformalCertificate,
    audit_batch_counterfactual,
    audit_calibration_causality,
    audit_martingale_impossibility,
    audit_prefix_causality,
    certify_causal_conformal,
)
from kalibrium.forecasting.metrics import (
    amce,
    band_bloat_ratio,
    coverage,
    crps,
    evaluate,
    fva_lead_time,
    interval_score,
    mae,
    mase,
    pinball_loss,
    relative_wis,
    rmse,
    saturation_rate,
    smape,
    wis,
)
from kalibrium.forecasting.recalibration import (
    ACICQRCalibrator,
    RecalibrationResult,
    ScaledCQRCalibrator,
    recency_geb_quantile,
)

__all__ = [
    # Panel runner & result containers
    "ConformalForecast",
    "ForecastResult",
    "UnivariateResult",
    # Flagship unified & Auto* family (7 models)
    "ConformalAutoForecast",
    "ConformalAutoARIMA",
    "ConformalAutoTheta",
    "ConformalAutoMFLES",
    "ConformalAutoTBATS",
    "ConformalAutoCES",
    "ConformalSCUM",
    # Hyndman ETS & decomposition family (10 models)
    "ConformalAutoETS",
    "ConformalSES",
    "ConformalHolt",
    "ConformalDampedHolt",
    "ConformalHoltWinters",
    "ConformalMultHoltWinters",
    "ConformalSTLF",
    "ConformalMSTL",
    "ConformalTheta",
    "ConformalTBATS",
    # Intermittent & renewal demand family (8 models)
    "ConformalCrostonClassic",
    "ConformalCrostonOptimized",
    "ConformalCrostonSBA",
    "ConformalTSB",
    "ConformalADIDA",
    "ConformalIMAPA",
    "ConformalRenewal",
    "ConformalAutoIntermittent",
    # Analytical neural-basis conformal family (N-BEATS / N-HiTS)
    "ConformalNBEATS",
    "ConformalNBEATSConfig",
    "ConformalNHITS",
    "ConformalNHITSConfig",
    # Conformal Singular Spectrum Analysis family (SSA / MSSA)
    "ConformalMSSA",
    "ConformalSSA",
    "MSSAForecastResult",
    "MSSAImputeResult",
    # Conformal Seasonal Pools (CSP, CSP+, CSP-Ultra)
    "CSPForecaster",
    "CSP",
    "CSPPlus",
    "CSPUltra",
    "ConformalSeasonalPool",
    "CSPAutoACF",
    "RollingQuantile",
    "PredictionInterval",
    "PredictionResult",
    # Causal conformal audit suite
    "CausalAuditCheck",
    "CausalConformalCertificate",
    "audit_prefix_causality",
    "audit_batch_counterfactual",
    "audit_martingale_impossibility",
    "audit_calibration_causality",
    "certify_causal_conformal",
    # ForecastZero / FM-ConformalBench recalibrators
    "recency_geb_quantile",
    "RecalibrationResult",
    "ScaledCQRCalibrator",
    "ACICQRCalibrator",
    # Benchmark & calibration metrics
    "mae",
    "rmse",
    "smape",
    "mase",
    "coverage",
    "interval_score",
    "pinball_loss",
    "wis",
    "crps",
    "fva_lead_time",
    "evaluate",
    "amce",
    "relative_wis",
    "band_bloat_ratio",
    "saturation_rate",
]
