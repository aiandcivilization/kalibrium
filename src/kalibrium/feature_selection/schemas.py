"""Typed result schemas for ``kalibrium.feature_selection``."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class FeatureCluster:
    """One group of redundant features and its chosen representative."""

    cluster_id: int
    representative: str
    members: tuple[str, ...]
    dropped: tuple[str, ...]
    min_similarity: float


@dataclass(frozen=True)
class RedundancyReport:
    """Output of :class:`RedundancyPruner`."""

    method: str
    threshold: float
    input_features: tuple[str, ...]
    kept_features: tuple[str, ...]
    dropped_features: tuple[str, ...]
    clusters: tuple[FeatureCluster, ...]
    dropped_constant: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SelectionResult:
    """Output of :class:`MRMRSelector`."""

    method: str
    task: str
    selected: tuple[str, ...]
    dropped: tuple[str, ...]
    relevance: dict[str, float]
    scores: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ImportanceRow:
    """Global importance estimate for one feature or correlated cluster."""

    name: str
    features: tuple[str, ...]
    mean_delta: float
    se_delta: float
    repeats: int
    is_signal: bool


@dataclass(frozen=True)
class CausalLink:
    """One lagged or contemporaneous causal link returned by PCMCI / PCMCI+."""

    source: str
    target: str
    lag: int
    score: float
    p_value: float
    link_type: str


@dataclass(frozen=True)
class FeatureAuditReport:
    """Unified output of :class:`FeatureAuditPipeline`."""

    input_count: int
    kept_features: tuple[str, ...]
    redundancy: RedundancyReport | None = None
    selection: SelectionResult | None = None
    importance: tuple[ImportanceRow, ...] = ()
    causal_links: tuple[CausalLink, ...] = ()
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
