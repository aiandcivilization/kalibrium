"""Unified dataset leakage, causality, temporality, and drift auditor.

Consolidates structural checks across every dataset type (i.i.d. tabular,
grouped/entity, time series, panel, and multi-label) into one reusable
:class:`LeakageAuditor` class returning a structured :class:`LeakageReport`.

Reuses :func:`kalibrium.splits.audit_temporal_split` and
:func:`kalibrium.timeseries.audit_feature_leakage` rather than duplicating them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import polars as pl
from scipy.stats import ks_2samp

from kalibrium.splits import SplitError, audit_temporal_split
from kalibrium.timeseries import audit_feature_leakage

__all__ = [
    "LeakageAuditor",
    "LeakageFinding",
    "LeakageReport",
]

DatasetKind = Literal["tabular", "grouped", "timeseries", "panel", "multilabel"]
Severity = Literal["error", "warning", "info"]
_CANONICAL_ROLES = ("train", "calib", "valid", "test")


@dataclass(frozen=True)
class LeakageFinding:
    """One leakage, causality, balance, or distribution-shift finding."""

    check: str
    severity: Severity
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "severity": self.severity,
            "message": self.message,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class LeakageReport:
    """Aggregated outcome from :class:`LeakageAuditor.audit`."""

    ok: bool
    dataset_kind: DatasetKind
    findings: tuple[LeakageFinding, ...]
    checks_run: tuple[str, ...]
    drift: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def n_errors(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def n_warnings(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")

    def raise_for_errors(self) -> None:
        """Raise ``ValueError`` summarizing every blocking leakage error."""
        errors = [f for f in self.findings if f.severity == "error"]
        if not errors:
            return
        details = "; ".join(f"[{f.check}] {f.message}" for f in errors)
        raise ValueError(f"Leakage audit failed with {len(errors)} error(s): {details}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "dataset_kind": self.dataset_kind,
            "n_errors": self.n_errors,
            "n_warnings": self.n_warnings,
            "checks_run": list(self.checks_run),
            "findings": [f.to_dict() for f in self.findings],
            "drift": dict(self.drift),
        }


class LeakageAuditor:
    """Audit splits and features for leakage, causality violations, and drift.

    Args:
        dataset_kind: One of ``"tabular"``, ``"grouped"``, ``"timeseries"``,
            ``"panel"``, or ``"multilabel"``.
        time_col: Timestamp column for temporal/panel ordering checks.
        group_col: Entity/group column checked for cross-split leakage.
        key_col: Unique row identifier column checked for cross-split reuse.
        target_col: Scalar/categorical target column for proxy correlation and
            class-presence checks.
        target_cols: Binary label columns for multi-label prevalence checks.
        feature_cols: Model feature columns checked for duplicates, proxy
            correlation, forbidden prefixes, and covariate shift.
        label_end_col: End timestamp of each row's target horizon; ensures no
            earlier split row observes outcomes inside a later split.
        horizon: Forecast horizon passed to feature lag audits.
        min_gap: Minimum purged/embargoed units required between adjacent roles.
        forbidden_prefixes: Column prefixes disallowed as features (leakage names).
        corr_threshold: Absolute Pearson correlation warning threshold against
            numeric target (``>= 0.9999`` escalates to error).
        drift_ks_threshold: Two-sample KS statistic warning threshold between
            ``train`` and evaluation splits.
    """

    def __init__(
        self,
        *,
        dataset_kind: DatasetKind = "tabular",
        time_col: str | None = None,
        group_col: str | None = None,
        key_col: str | None = None,
        target_col: str | None = None,
        target_cols: Sequence[str] = (),
        feature_cols: Sequence[str] = (),
        label_end_col: str | None = None,
        horizon: int = 0,
        min_gap: int = 0,
        forbidden_prefixes: Sequence[str] = (),
        corr_threshold: float = 0.995,
        drift_ks_threshold: float = 0.25,
    ) -> None:
        self.dataset_kind: DatasetKind = dataset_kind
        self.time_col = time_col
        self.group_col = group_col
        self.key_col = key_col
        self.target_col = target_col
        self.target_cols = tuple(target_cols)
        self.feature_cols = tuple(feature_cols)
        self.label_end_col = label_end_col
        self.horizon = int(horizon)
        self.min_gap = int(min_gap)
        self.forbidden_prefixes = tuple(forbidden_prefixes)
        self.corr_threshold = float(corr_threshold)
        self.drift_ks_threshold = float(drift_ks_threshold)

    def audit(
        self,
        parts: Mapping[str, pl.DataFrame],
        *,
        source: pl.DataFrame | None = None,
    ) -> LeakageReport:
        """Execute all applicable leakage, causality, and shift checks."""
        findings: list[LeakageFinding] = []
        checks: list[str] = []

        present = [r for r in _CANONICAL_ROLES if r in parts] + sorted(
            set(parts) - set(_CANONICAL_ROLES)
        )
        if len(present) < 2:
            raise ValueError("LeakageAuditor.audit requires at least two split roles")

        checks.append("non_empty_and_schema")
        self._check_non_empty_and_schema(parts, present, findings)

        if self.key_col:
            checks.append("key_overlap")
            self._check_value_overlap(
                parts, present, self.key_col, "key_overlap", "error", findings
            )

        if self.group_col:
            checks.append("group_overlap")
            if self.dataset_kind == "panel":
                # In panel forecasts, entities normally repeat over time; warn only if info needed.
                overlap = self._count_value_overlap(parts, present, self.group_col)
                if overlap:
                    findings.append(
                        LeakageFinding(
                            check="group_overlap",
                            severity="info",
                            message=(
                                f"panel entities repeat across splits on {self.group_col!r} "
                                f"({overlap} shared pair(s)); ensure temporal ordering is strict"
                            ),
                            details={"shared_entity_count": overlap},
                        )
                    )
            else:
                self._check_value_overlap(
                    parts, present, self.group_col, "group_overlap", "error", findings
                )

        if self.time_col:
            checks.append("temporal_order_and_gap")
            self._check_temporal_order(parts, present, source, findings)

        if self.time_col and self.label_end_col:
            checks.append("label_horizon_overlap")
            self._check_label_horizon_overlap(parts, present, findings)

        if self.feature_cols:
            checks.append("duplicate_feature_rows")
            self._check_duplicate_feature_rows(parts, present, findings)

        if self.time_col and self.target_col and self.feature_cols:
            checks.append("feature_leakage_rules")
            self._check_ts_feature_rules(parts, present, findings)

        if self.target_col and self.feature_cols and "train" in parts:
            checks.append("target_proxy_correlation")
            self._check_target_proxy_corr(parts["train"], findings)

        if (self.target_col or self.target_cols) and "train" in parts:
            checks.append("class_presence")
            self._check_class_presence(parts, present, findings)

        drift: dict[str, dict[str, float]] = {}
        if self.feature_cols and "train" in parts:
            checks.append("covariate_drift")
            drift = self._check_covariate_drift(parts, present, findings)

        ok = all(f.severity != "error" for f in findings)
        return LeakageReport(
            ok=ok,
            dataset_kind=self.dataset_kind,
            findings=tuple(findings),
            checks_run=tuple(checks),
            drift=drift,
        )

    def _check_non_empty_and_schema(
        self,
        parts: Mapping[str, pl.DataFrame],
        present: list[str],
        findings: list[LeakageFinding],
    ) -> None:
        base_cols = set(parts[present[0]].columns)
        for role in present:
            df = parts[role]
            if df.is_empty():
                findings.append(
                    LeakageFinding("empty_split", "error", f"split {role!r} is empty")
                )
            diff = sorted(base_cols ^ set(df.columns))
            if diff:
                findings.append(
                    LeakageFinding(
                        "schema_alignment",
                        "warning",
                        f"split {role!r} columns differ from {present[0]!r}: {diff[:8]}",
                        details={"diff_columns": diff},
                    )
                )

    def _count_value_overlap(
        self, parts: Mapping[str, pl.DataFrame], present: list[str], col: str
    ) -> int:
        seen: set[Any] = set()
        shared: set[Any] = set()
        for role in present:
            df = parts[role]
            if col not in df.columns:
                continue
            vals = set(df[col].drop_nulls().unique().to_list())
            shared |= seen & vals
            seen |= vals
        return len(shared)

    def _check_value_overlap(
        self,
        parts: Mapping[str, pl.DataFrame],
        present: list[str],
        col: str,
        check: str,
        severity: Severity,
        findings: list[LeakageFinding],
    ) -> None:
        overlaps: list[tuple[str, str, int]] = []
        role_sets: dict[str, set[Any]] = {}
        for role in present:
            df = parts[role]
            if col not in df.columns:
                findings.append(
                    LeakageFinding(
                        check,
                        "error",
                        f"column {col!r} missing from split {role!r}",
                    )
                )
                return
            vals = set(df[col].drop_nulls().unique().to_list())
            role_sets[role] = vals
        names = list(role_sets)
        for i, r1 in enumerate(names):
            for r2 in names[i + 1 :]:
                inter = role_sets[r1] & role_sets[r2]
                if inter:
                    overlaps.append((r1, r2, len(inter)))
        if overlaps:
            summary = ", ".join(f"{r1}&{r2}={cnt}" for r1, r2, cnt in overlaps)
            findings.append(
                LeakageFinding(
                    check,
                    severity,
                    f"overlapping {col!r} values across splits ({summary})",
                    details={"overlaps": overlaps},
                )
            )

    def _check_temporal_order(
        self,
        parts: Mapping[str, pl.DataFrame],
        present: list[str],
        source: pl.DataFrame | None,
        findings: list[LeakageFinding],
    ) -> None:
        assert self.time_col is not None
        canonical_parts = {r: parts[r] for r in _CANONICAL_ROLES if r in parts}
        if len(canonical_parts) < 2:
            return
        try:
            audit_temporal_split(
                canonical_parts,
                time_col=self.time_col,
                frame=source,
                min_gap=self.min_gap,
                by_timestamp=True,
            )
        except SplitError as exc:
            findings.append(
                LeakageFinding(
                    "temporal_order_and_gap",
                    "error",
                    str(exc),
                    details={"time_col": self.time_col, "min_gap": self.min_gap},
                )
            )

    def _check_label_horizon_overlap(
        self,
        parts: Mapping[str, pl.DataFrame],
        present: list[str],
        findings: list[LeakageFinding],
    ) -> None:
        assert self.time_col is not None and self.label_end_col is not None
        ordered = [r for r in _CANONICAL_ROLES if r in parts]
        for left_role, right_role in zip(ordered, ordered[1:], strict=False):
            left_df, right_df = parts[left_role], parts[right_role]
            if (
                self.label_end_col not in left_df.columns
                or self.time_col not in right_df.columns
                or left_df.is_empty()
                or right_df.is_empty()
            ):
                continue
            right_start = right_df[self.time_col].min()
            leaking = left_df.filter(
                pl.col(self.label_end_col).is_not_null()
                & (pl.col(self.label_end_col) >= right_start)
            ).height
            if leaking > 0:
                findings.append(
                    LeakageFinding(
                        "label_horizon_overlap",
                        "error",
                        (
                            f"{leaking} row(s) in {left_role!r} have "
                            f"{self.label_end_col} >= min({right_role}.{self.time_col})"
                        ),
                        details={
                            "left": left_role,
                            "right": right_role,
                            "leaking_rows": int(leaking),
                        },
                    )
                )

    def _check_duplicate_feature_rows(
        self,
        parts: Mapping[str, pl.DataFrame],
        present: list[str],
        findings: list[LeakageFinding],
    ) -> None:
        hashes: dict[str, set[int]] = {}
        for role in present:
            df = parts[role]
            if df.is_empty():
                continue
            cols = [c for c in self.feature_cols if c in df.columns]
            if not cols:
                continue
            role_hashes = set(df.select(cols).hash_rows(seed=0).unique().to_list())
            hashes[role] = role_hashes
        names = list(hashes)
        overlaps: list[tuple[str, str, int]] = []
        for i, r1 in enumerate(names):
            for r2 in names[i + 1 :]:
                cnt = len(hashes[r1] & hashes[r2])
                if cnt > 0:
                    overlaps.append((r1, r2, cnt))
        if overlaps:
            summary = ", ".join(f"{r1}&{r2}={cnt}" for r1, r2, cnt in overlaps)
            findings.append(
                LeakageFinding(
                    "duplicate_feature_rows",
                    "warning",
                    f"identical feature vectors appear across splits ({summary})",
                    details={"overlaps": overlaps},
                )
            )

    def _check_ts_feature_rules(
        self,
        parts: Mapping[str, pl.DataFrame],
        present: list[str],
        findings: list[LeakageFinding],
    ) -> None:
        assert self.time_col is not None and self.target_col is not None
        group_cols = (self.group_col,) if self.group_col else ()
        horizon = self.horizon if self.horizon > 0 else None
        for role in present:
            df = parts[role]
            if df.is_empty():
                continue
            try:
                audit_feature_leakage(
                    df,
                    time_col=self.time_col,
                    target_col=self.target_col,
                    feature_cols=self.feature_cols,
                    group_cols=group_cols,
                    forbidden_prefixes=self.forbidden_prefixes,
                    horizon=horizon,
                )
            except (TypeError, ValueError) as exc:
                findings.append(
                    LeakageFinding(
                        "feature_leakage_rules",
                        "error",
                        f"[{role}] {exc}",
                        details={"role": role},
                    )
                )

    def _check_target_proxy_corr(
        self, train: pl.DataFrame, findings: list[LeakageFinding]
    ) -> None:
        assert self.target_col is not None
        if (
            self.target_col not in train.columns
            or not train.schema[self.target_col].is_numeric()
        ):
            return
        y = train[self.target_col].to_numpy().astype(np.float64, copy=False)
        finite_y = np.isfinite(y)
        suspects: list[tuple[str, float]] = []
        for col in self.feature_cols:
            if col == self.target_col or col not in train.columns:
                continue
            if not train.schema[col].is_numeric():
                continue
            x = train[col].to_numpy().astype(np.float64, copy=False)
            mask = finite_y & np.isfinite(x)
            if int(mask.sum()) < 5:
                continue
            xs, ys = x[mask], y[mask]
            if float(np.std(xs)) == 0.0 or float(np.std(ys)) == 0.0:
                continue
            r = float(abs(np.corrcoef(xs, ys)[0, 1]))
            if r >= self.corr_threshold:
                suspects.append((col, round(r, 6)))
        for col, r in suspects:
            sev: Severity = "error" if r >= 0.9999 else "warning"
            findings.append(
                LeakageFinding(
                    "target_proxy_correlation",
                    sev,
                    f"feature {col!r} has |r|={r:.4f} with target {self.target_col!r} in train",
                    details={"feature": col, "abs_pearson_r": r},
                )
            )

    def _check_class_presence(
        self,
        parts: Mapping[str, pl.DataFrame],
        present: list[str],
        findings: list[LeakageFinding],
    ) -> None:
        train = parts["train"]
        if self.dataset_kind == "multilabel" and self.target_cols:
            for col in self.target_cols:
                if col not in train.columns:
                    continue
                for role in present:
                    df = parts[role]
                    if col not in df.columns or df.is_empty():
                        continue
                    pos = int((df[col].fill_null(0) > 0).sum())
                    if pos == 0:
                        findings.append(
                            LeakageFinding(
                                "multilabel_zero_positives",
                                "warning",
                                f"label {col!r} has 0 positive rows in {role!r}",
                                details={"label": col, "role": role},
                            )
                        )
            return
        if not self.target_col or self.target_col not in train.columns:
            return
        if train.schema[self.target_col].is_float():
            return
        train_classes = set(train[self.target_col].drop_nulls().unique().to_list())
        for role in present:
            if role == "train" or self.target_col not in parts[role].columns:
                continue
            role_classes = set(
                parts[role][self.target_col].drop_nulls().unique().to_list()
            )
            unseen = sorted(str(c) for c in (role_classes - train_classes))
            missing = sorted(str(c) for c in (train_classes - role_classes))
            if unseen:
                findings.append(
                    LeakageFinding(
                        "unseen_class_in_eval",
                        "error",
                        f"split {role!r} contains class(es) absent from train: {unseen}",
                        details={"role": role, "unseen_classes": unseen},
                    )
                )
            if missing and len(train_classes) <= 50:
                findings.append(
                    LeakageFinding(
                        "missing_class_in_eval",
                        "warning",
                        f"split {role!r} omits class(es) seen in train: {missing[:10]}",
                        details={"role": role, "missing_classes": missing},
                    )
                )

    def _check_covariate_drift(
        self,
        parts: Mapping[str, pl.DataFrame],
        present: list[str],
        findings: list[LeakageFinding],
    ) -> dict[str, dict[str, float]]:
        train = parts["train"]
        drift_map: dict[str, dict[str, float]] = {}
        eval_roles = [r for r in present if r != "train" and not parts[r].is_empty()]
        for role in eval_roles:
            other = parts[role]
            role_drift: dict[str, float] = {}
            for col in self.feature_cols:
                if col not in train.columns or col not in other.columns:
                    continue
                if not (
                    train.schema[col].is_numeric() and other.schema[col].is_numeric()
                ):
                    continue
                a = train[col].drop_nulls().to_numpy().astype(np.float64, copy=False)
                b = other[col].drop_nulls().to_numpy().astype(np.float64, copy=False)
                a = a[np.isfinite(a)]
                b = b[np.isfinite(b)]
                if a.size < 10 or b.size < 10:
                    continue
                ks = float(ks_2samp(a, b).statistic)
                role_drift[col] = round(ks, 4)
                if ks >= self.drift_ks_threshold:
                    findings.append(
                        LeakageFinding(
                            "covariate_drift",
                            "warning",
                            f"feature {col!r} shifts between train and {role!r} (KS={ks:.3f})",
                            details={
                                "feature": col,
                                "role": role,
                                "ks_statistic": round(ks, 4),
                            },
                        )
                    )
            if role_drift:
                drift_map[role] = role_drift
        return drift_map
