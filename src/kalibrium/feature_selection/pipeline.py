"""Composable orchestrator chaining redundancy, mRMR, importance, and causality."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from kalibrium.feature_selection.causal import TigramiteCausalSelector
from kalibrium.feature_selection.importance import (
    GroupedPermutationImportance,
    SageImportanceAdapter,
)
from kalibrium.feature_selection.mrmr import MRMRSelector
from kalibrium.feature_selection.redundancy import RedundancyPruner, _prepare_matrix
from kalibrium.feature_selection.schemas import (
    CausalLink,
    FeatureAuditReport,
    ImportanceRow,
    RedundancyReport,
    SelectionResult,
)


class FeatureAuditPipeline:
    """Easily pluggable multi-stage feature audit pipeline.

    Each stage is optional and replaceable via dependency injection:
    - ``pruner``: :class:`RedundancyPruner` (collapses duplicate clusters).
    - ``selector``: :class:`MRMRSelector` (ranks non-redundant relevance).
    - ``importance``: :class:`GroupedPermutationImportance` or
      :class:`SageImportanceAdapter` (measures true downstream loss impact).
    - ``causal``: :class:`TigramiteCausalSelector` (optional lagged causal graph).

    Automatically flags the **mRMR synergy blind spot**: if a feature dropped by
    mRMR still shows statistically significant grouped/model importance, a
    warning is emitted in ``report.warnings`` so agents never prune interactions
    blindly.
    """

    def __init__(
        self,
        *,
        pruner: RedundancyPruner | None = None,
        selector: MRMRSelector | None = None,
        importance: GroupedPermutationImportance | SageImportanceAdapter | None = None,
        causal: TigramiteCausalSelector | None = None,
    ) -> None:
        self.pruner = pruner
        self.selector = selector
        self.importance = importance
        self.causal = causal
        self.report_: FeatureAuditReport | None = None

    def run(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        feature_names: Sequence[str] | None = None,
        X_eval: np.ndarray | None = None,
        y_eval: np.ndarray | None = None,
        causal_X: np.ndarray | None = None,
        causal_names: Sequence[str] | None = None,
    ) -> FeatureAuditReport:
        arr, names = _prepare_matrix(X, feature_names)
        current_X = arr
        current_names = list(names)
        warnings: list[str] = []

        red_report: RedundancyReport | None = None
        cluster_groups: dict[str, tuple[str, ...]] | None = None
        if self.pruner is not None:
            self.pruner.fit(current_X, y, feature_names=current_names)
            red_report = self.pruner.report_
            assert red_report is not None
            current_X, current_names = self.pruner.transform(
                current_X, feature_names=current_names
            )
            cluster_groups = {
                c.representative: c.members for c in red_report.clusters
            }

        sel_result: SelectionResult | None = None
        if self.selector is not None:
            self.selector.fit(current_X, y, feature_names=current_names)
            sel_result = self.selector.result_
            assert sel_result is not None
            current_names = list(sel_result.selected)

        imp_rows: tuple[ImportanceRow, ...] = ()
        if self.importance is not None:
            eval_X = np.asarray(X_eval, dtype=np.float64) if X_eval is not None else arr
            eval_y = np.asarray(y_eval) if y_eval is not None else np.asarray(y)
            if isinstance(self.importance, GroupedPermutationImportance):
                self.importance.fit(
                    eval_X,
                    eval_y,
                    feature_names=names,
                    groups=cluster_groups,
                )
            else:
                grp_list = list(cluster_groups.values()) if cluster_groups else None
                self.importance.fit(
                    eval_X,
                    eval_y,
                    feature_names=names,
                    groups=[list(g) for g in grp_list] if grp_list else None,
                )
            imp_rows = self.importance.rows_

            # Synergy blind-spot guard: alert if mRMR dropped a feature whose
            # cluster still carries significant model-level importance.
            if sel_result is not None and sel_result.dropped:
                dropped_set = set(sel_result.dropped)
                for row in imp_rows:
                    if row.is_signal and (row.name in dropped_set or dropped_set.intersection(row.features)):
                        warnings.append(
                            f"SYNERGY_WARNING: mRMR dropped '{row.name}' "
                            f"(mean_delta={row.mean_delta}, se={row.se_delta}), "
                            "but downstream importance shows real signal (possible interaction)."
                        )

        causal_links: tuple[CausalLink, ...] = ()
        if self.causal is not None:
            c_X = causal_X if causal_X is not None else arr
            c_names = list(causal_names) if causal_names is not None else list(names)
            self.causal.fit(c_X, feature_names=c_names)
            causal_links = self.causal.links_

        metadata: dict[str, Any] = {
            "stages": [
                name
                for name, obj in (
                    ("redundancy", self.pruner),
                    ("mrmr", self.selector),
                    ("importance", self.importance),
                    ("causal", self.causal),
                )
                if obj is not None
            ]
        }
        self.report_ = FeatureAuditReport(
            input_count=len(names),
            kept_features=tuple(current_names),
            redundancy=red_report,
            selection=sel_result,
            importance=imp_rows,
            causal_links=causal_links,
            warnings=tuple(warnings),
            metadata=metadata,
        )
        return self.report_
