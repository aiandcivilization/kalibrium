"""Modular, pluggable feature redundancy, importance, and causal selection.

Replaces slow ``O(d^2)`` Predictive Power Score (PPS) matrices with a 3-stage
pipeline designed for both tabular ML and time-series forecasting:

1. ``RedundancyPruner`` — fast Spearman / Chatterjee's xi / hybrid clustering
   to collapse linear and non-monotonic duplicate features.
2. ``MRMRSelector`` — Maximum Relevance, Minimum Redundancy (MID/MIQ) using
   scikit-learn mutual information (GPL-free) with optional non-monotonic xi.
3. ``GroupedPermutationImportance`` — cluster-level, block-aware permutation
   importance on ANY validation loss (e.g. Winkler, pinball, MAE) with paired SE,
   plus optional lazy wrappers for ``sage-importance`` and ``tigramite`` (PCMCI).
"""

from kalibrium.feature_selection.causal import TigramiteCausalSelector
from kalibrium.feature_selection.ensemble import EnsembleDecomposer
from kalibrium.feature_selection.hsic import (
    DualTargetFeatureSelector,
    HSICLassoSelector,
)
from kalibrium.feature_selection.importance import (
    GroupedPermutationImportance,
    SageImportanceAdapter,
)
from kalibrium.feature_selection.io import load_sample_matrix
from kalibrium.feature_selection.mrmr import MRMRSelector
from kalibrium.feature_selection.pipeline import FeatureAuditPipeline
from kalibrium.feature_selection.redundancy import (
    RedundancyPruner,
    chatterjee_backend,
    chatterjee_xi,
    redundancy_matrix,
)
from kalibrium.feature_selection.schemas import (
    CausalLink,
    DualSelectionResult,
    EnsembleAuditReport,
    FeatureAuditReport,
    FeatureCluster,
    ImportanceRow,
    MemberDiagnostic,
    RedundancyReport,
    SelectionResult,
)

__all__ = [
    "CausalLink",
    "DualSelectionResult",
    "DualTargetFeatureSelector",
    "EnsembleAuditReport",
    "EnsembleDecomposer",
    "FeatureAuditPipeline",
    "FeatureAuditReport",
    "FeatureCluster",
    "GroupedPermutationImportance",
    "HSICLassoSelector",
    "ImportanceRow",
    "MRMRSelector",
    "MemberDiagnostic",
    "RedundancyPruner",
    "RedundancyReport",
    "SageImportanceAdapter",
    "SelectionResult",
    "TigramiteCausalSelector",
    "chatterjee_backend",
    "chatterjee_xi",
    "load_sample_matrix",
    "redundancy_matrix",
]
