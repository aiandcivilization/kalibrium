"""Causal Conformal Forecasting certification and temporal leakage audit suite.

Re-exports the black-box causality audit primitives from the vendored
``conformalforecasting.causal_audit`` module (MIT License, Copyright (c) 2026
Valery Manokhin).
"""

from __future__ import annotations

from kalibrium.forecasting._vendor.conformalforecasting.causal_audit import (
    CausalAuditCheck,
    CausalConformalCertificate,
    audit_batch_counterfactual,
    audit_calibration_causality,
    audit_martingale_impossibility,
    audit_prefix_causality,
    certify_causal_conformal,
)

__all__ = [
    "CausalAuditCheck",
    "CausalConformalCertificate",
    "audit_prefix_causality",
    "audit_batch_counterfactual",
    "audit_martingale_impossibility",
    "audit_calibration_causality",
    "certify_causal_conformal",
]
