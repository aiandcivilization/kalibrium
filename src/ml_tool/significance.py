"""Statistical significance testing and multiple-testing correction.

Provides class-based, paired model-comparison tests across i.i.d. tabular,
grouped/clustered, and autocorrelated time-series evaluation setups:

* :class:`PairedSignificanceTester`:
  - Paired Student-t test (row- or cluster-level differences).
  - Diebold-Mariano test (1995) with Newey-West / Bartlett HAC variance (1987)
    and Harvey-Leybourne-Newbold (1997) finite-sample adjustment.
  - Wilcoxon signed-rank test (non-parametric, heavy-tail safe).
  - Paired sign-flip permutation test (row, group/cluster, or temporal block).
  - Paired percentile bootstrap CI (row, group/cluster, or moving-block).
* :class:`MultipleTestingAdjuster`:
  - Holm-Bonferroni (1979) step-down FWER control.
  - Benjamini-Hochberg (1995) step-up FDR control.

Convention: differences are always computed as ``delta = b - a``.
When ``higher_is_better=False`` (loss/error metrics such as Winkler, MAE,
RMSE, log loss), ``delta < 0`` means model ``b`` improves over model ``a``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy import stats

__all__ = [
    "ComparisonResult",
    "MultipleTestResult",
    "MultipleTestingAdjuster",
    "PairedSignificanceTester",
]

AdjustMethod = Literal["holm", "bh"]


def _as_paired_arrays(
    loss_a: Sequence[float] | np.ndarray,
    loss_b: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(loss_a, dtype=np.float64).ravel()
    b = np.asarray(loss_b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(
            f"paired arrays must have identical length, got {a.shape[0]} vs {b.shape[0]}"
        )
    if a.size == 0:
        raise ValueError("paired arrays must be non-empty")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("paired arrays must contain only finite values")
    return a, b


def _aggregate_groups(
    values: np.ndarray,
    groups: Sequence[Any] | np.ndarray,
) -> np.ndarray:
    grp = np.asarray(groups, dtype=object).ravel()
    if grp.shape[0] != values.shape[0]:
        raise ValueError(
            f"groups length ({grp.shape[0]}) must match observations ({values.shape[0]})"
        )
    buckets: dict[Any, list[float]] = {}
    for g, v in zip(grp.tolist(), values.tolist(), strict=True):
        buckets.setdefault(g, []).append(v)
    return np.asarray([np.mean(vs) for vs in buckets.values()], dtype=np.float64)


def _aggregate_blocks(values: np.ndarray, block_size: int) -> np.ndarray:
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if block_size == 1 or values.size <= block_size:
        return values
    n_blocks = int(math.ceil(values.size / block_size))
    return np.asarray(
        [
            float(values[i * block_size : (i + 1) * block_size].mean())
            for i in range(n_blocks)
        ],
        dtype=np.float64,
    )


def _direction(
    delta: float, p_value: float, alpha: float, higher_is_better: bool
) -> str:
    if p_value >= alpha:
        return "inconclusive"
    if higher_is_better:
        return "b_better" if delta > 0.0 else "a_better"
    return "b_better" if delta < 0.0 else "a_better"


def _hac_variance(d: np.ndarray, max_lag: int) -> float:
    """Newey-West / Bartlett HAC estimate of Var(mean(d))."""
    n = d.size
    centered = d - float(np.mean(d))
    gamma0 = float(np.dot(centered, centered) / n)
    if max_lag <= 0 or n <= 2:
        return gamma0 / max(n, 1)
    lag_cap = min(max_lag, n - 1)
    total = gamma0
    for lag in range(1, lag_cap + 1):
        weight = 1.0 - lag / (lag_cap + 1.0)
        cov = float(np.dot(centered[lag:], centered[:-lag]) / n)
        total += 2.0 * weight * cov
    # Bartlett weights guarantee PSD asymptotically; guard rare finite-sample rounding.
    return max(total, 0.0) / n


@dataclass(frozen=True)
class ComparisonResult:
    """Outcome of a single paired statistical comparison (``delta = b - a``)."""

    name: str
    test: str
    n_units: int
    mean_a: float
    mean_b: float
    delta: float
    se: float
    statistic: float
    p_value: float
    ci_lo: float
    ci_hi: float
    level: float
    significant: bool
    higher_is_better: bool
    verdict: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "test": self.test,
            "n_units": self.n_units,
            "mean_a": self.mean_a,
            "mean_b": self.mean_b,
            "delta": self.delta,
            "se": self.se,
            "statistic": self.statistic,
            "p_value": self.p_value,
            "ci_lo": self.ci_lo,
            "ci_hi": self.ci_hi,
            "level": self.level,
            "significant": self.significant,
            "higher_is_better": self.higher_is_better,
            "verdict": self.verdict,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class MultipleTestResult:
    """Adjusted p-values and rejection flags across multiple comparisons."""

    method: AdjustMethod
    alpha: float
    comparisons: tuple[ComparisonResult, ...]
    adjusted_p_values: tuple[float, ...]
    rejected: tuple[bool, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "alpha": self.alpha,
            "n_tests": len(self.comparisons),
            "n_rejected": int(sum(self.rejected)),
            "results": [
                {
                    "name": c.name,
                    "test": c.test,
                    "delta": c.delta,
                    "p_raw": c.p_value,
                    "p_adjusted": p_adj,
                    "rejected": rej,
                    "verdict": c.verdict if rej else "inconclusive",
                }
                for c, p_adj, rej in zip(
                    self.comparisons,
                    self.adjusted_p_values,
                    self.rejected,
                    strict=True,
                )
            ],
        }


class PairedSignificanceTester:
    """Run paired model comparisons for tabular, grouped, and time-series losses.

    Args:
        level: Confidence level in ``(0, 1)`` (default ``0.95``).
        seed: Random seed used for permutation and bootstrap procedures.
        higher_is_better: Set ``True`` for utility/score metrics (accuracy,
            F1, R2) or ``False`` for loss metrics (MAE, RMSE, Winkler, pinball).
    """

    def __init__(
        self,
        *,
        level: float = 0.95,
        seed: int = 42,
        higher_is_better: bool = False,
    ) -> None:
        if not 0.0 < level < 1.0:
            raise ValueError(f"level must be in (0, 1), got {level}")
        self.level = float(level)
        self.alpha = 1.0 - self.level
        self.seed = int(seed)
        self.higher_is_better = bool(higher_is_better)

    def _zero_diff_result(
        self,
        name: str,
        test: str,
        n_units: int,
        mean_a: float,
        mean_b: float,
        delta: float,
        metadata: dict[str, Any] | None = None,
    ) -> ComparisonResult:
        p_val = 1.0 if abs(delta) == 0.0 else 0.0
        stat = 0.0 if abs(delta) == 0.0 else float(math.copysign(math.inf, delta))
        return ComparisonResult(
            name=name,
            test=test,
            n_units=n_units,
            mean_a=mean_a,
            mean_b=mean_b,
            delta=delta,
            se=0.0,
            statistic=stat,
            p_value=p_val,
            ci_lo=delta,
            ci_hi=delta,
            level=self.level,
            significant=p_val < self.alpha,
            higher_is_better=self.higher_is_better,
            verdict=_direction(delta, p_val, self.alpha, self.higher_is_better),
            metadata=metadata or {},
        )

    def paired_t(
        self,
        loss_a: Sequence[float] | np.ndarray,
        loss_b: Sequence[float] | np.ndarray,
        *,
        groups: Sequence[Any] | np.ndarray | None = None,
        name: str = "comparison",
    ) -> ComparisonResult:
        """Two-sided paired Student-t test (optionally aggregated by group)."""
        a, b = _as_paired_arrays(loss_a, loss_b)
        d = b - a
        if groups is not None:
            d = _aggregate_groups(d, groups)
            a_mean = float(_aggregate_groups(a, groups).mean())
            b_mean = float(_aggregate_groups(b, groups).mean())
        else:
            a_mean = float(a.mean())
            b_mean = float(b.mean())
        n = int(d.size)
        delta = float(d.mean())
        if n < 2:
            raise ValueError("paired_t requires at least 2 observations/groups")
        std = float(d.std(ddof=1))
        if std == 0.0:
            return self._zero_diff_result(name, "paired_t", n, a_mean, b_mean, delta)
        se = std / math.sqrt(n)
        t_stat = delta / se
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
        t_crit = float(stats.t.ppf(1.0 - self.alpha / 2.0, df=n - 1))
        return ComparisonResult(
            name=name,
            test="paired_t",
            n_units=n,
            mean_a=a_mean,
            mean_b=b_mean,
            delta=delta,
            se=se,
            statistic=t_stat,
            p_value=p_val,
            ci_lo=delta - t_crit * se,
            ci_hi=delta + t_crit * se,
            level=self.level,
            significant=p_val < self.alpha,
            higher_is_better=self.higher_is_better,
            verdict=_direction(delta, p_val, self.alpha, self.higher_is_better),
            metadata={"df": n - 1, "grouped": groups is not None},
        )

    def diebold_mariano(
        self,
        loss_a: Sequence[float] | np.ndarray,
        loss_b: Sequence[float] | np.ndarray,
        *,
        horizon: int = 1,
        max_lag: int | None = None,
        small_sample: bool = True,
        name: str = "comparison",
    ) -> ComparisonResult:
        """Diebold-Mariano (1995) test with Newey-West HAC variance.

        Uses the Bartlett kernel (Newey & West 1987) to account for serial
        autocorrelation in multi-step forecast error differentials, plus the
        Harvey-Leybourne-Newbold (1997) finite-sample adjustment when
        ``small_sample=True``.
        """
        a, b = _as_paired_arrays(loss_a, loss_b)
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        d = b - a
        n = int(d.size)
        if n < 3:
            raise ValueError("diebold_mariano requires at least 3 time steps")
        a_mean = float(a.mean())
        b_mean = float(b.mean())
        delta = float(d.mean())
        lag = max(0, horizon - 1) if max_lag is None else int(max_lag)
        if lag < 0:
            raise ValueError(f"max_lag must be >= 0, got {lag}")
        var_mean = _hac_variance(d, lag)
        se = math.sqrt(var_mean) if var_mean > 0.0 else 0.0
        if se == 0.0:
            return self._zero_diff_result(
                name,
                "diebold_mariano",
                n,
                a_mean,
                b_mean,
                delta,
                metadata={"horizon": horizon, "max_lag": lag},
            )
        dm_raw = delta / se
        if small_sample:
            # Harvey, Leybourne & Newbold (1997) correction factor.
            h_eff = min(horizon, max(1, (n - 1) // 2))
            factor_sq = (n + 1.0 - 2.0 * h_eff + h_eff * (h_eff - 1.0) / n) / n
            factor = math.sqrt(max(factor_sq, 1e-12))
            stat = dm_raw * factor
            p_val = float(2.0 * stats.t.sf(abs(stat), df=n - 1))
            crit = float(stats.t.ppf(1.0 - self.alpha / 2.0, df=n - 1))
            se_eff = se / factor
        else:
            stat = dm_raw
            p_val = float(2.0 * stats.norm.sf(abs(stat)))
            crit = float(stats.norm.ppf(1.0 - self.alpha / 2.0))
            se_eff = se
        return ComparisonResult(
            name=name,
            test="diebold_mariano",
            n_units=n,
            mean_a=a_mean,
            mean_b=b_mean,
            delta=delta,
            se=se_eff,
            statistic=stat,
            p_value=p_val,
            ci_lo=delta - crit * se_eff,
            ci_hi=delta + crit * se_eff,
            level=self.level,
            significant=p_val < self.alpha,
            higher_is_better=self.higher_is_better,
            verdict=_direction(delta, p_val, self.alpha, self.higher_is_better),
            metadata={
                "horizon": int(horizon),
                "max_lag": lag,
                "small_sample_hln": bool(small_sample),
            },
        )

    def wilcoxon(
        self,
        loss_a: Sequence[float] | np.ndarray,
        loss_b: Sequence[float] | np.ndarray,
        *,
        groups: Sequence[Any] | np.ndarray | None = None,
        name: str = "comparison",
    ) -> ComparisonResult:
        """Non-parametric Wilcoxon signed-rank test on paired differences."""
        a, b = _as_paired_arrays(loss_a, loss_b)
        d = b - a
        if groups is not None:
            d = _aggregate_groups(d, groups)
            a_mean = float(_aggregate_groups(a, groups).mean())
            b_mean = float(_aggregate_groups(b, groups).mean())
        else:
            a_mean = float(a.mean())
            b_mean = float(b.mean())
        n = int(d.size)
        delta = float(d.mean())
        if np.allclose(d, 0.0):
            return self._zero_diff_result(name, "wilcoxon", n, a_mean, b_mean, 0.0)
        res = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        stat = float(res.statistic)
        p_val = float(res.pvalue)
        se = float(d.std(ddof=1) / math.sqrt(n)) if n >= 2 else 0.0
        crit = float(stats.norm.ppf(1.0 - self.alpha / 2.0))
        return ComparisonResult(
            name=name,
            test="wilcoxon",
            n_units=n,
            mean_a=a_mean,
            mean_b=b_mean,
            delta=delta,
            se=se,
            statistic=stat,
            p_value=p_val,
            ci_lo=delta - crit * se,
            ci_hi=delta + crit * se,
            level=self.level,
            significant=p_val < self.alpha,
            higher_is_better=self.higher_is_better,
            verdict=_direction(delta, p_val, self.alpha, self.higher_is_better),
            metadata={
                "median_delta": float(np.median(d)),
                "grouped": groups is not None,
            },
        )

    def permutation(
        self,
        loss_a: Sequence[float] | np.ndarray,
        loss_b: Sequence[float] | np.ndarray,
        *,
        groups: Sequence[Any] | np.ndarray | None = None,
        block_size: int = 1,
        n_perm: int = 2000,
        name: str = "comparison",
    ) -> ComparisonResult:
        """Paired sign-flip permutation test at row, group, or block level."""
        if n_perm < 1:
            raise ValueError(f"n_perm must be >= 1, got {n_perm}")
        a, b = _as_paired_arrays(loss_a, loss_b)
        d = b - a
        if groups is not None:
            units = _aggregate_groups(d, groups)
            a_mean = float(_aggregate_groups(a, groups).mean())
            b_mean = float(_aggregate_groups(b, groups).mean())
        else:
            units = _aggregate_blocks(d, block_size)
            a_mean = float(a.mean())
            b_mean = float(b.mean())
        n_units = int(units.size)
        obs = float(units.mean())
        if np.allclose(units, 0.0):
            return self._zero_diff_result(
                name, "paired_permutation", n_units, a_mean, b_mean, 0.0
            )
        rng = np.random.default_rng(self.seed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n_units))
        null_means = (signs @ units) / n_units
        # Plus-one smoothing guarantees non-zero p-values (Phipson & Smyth 2010).
        exceed = int(np.sum(np.abs(null_means) >= abs(obs) - 1e-15))
        p_val = float((exceed + 1) / (n_perm + 1))
        se = float(np.std(null_means, ddof=1)) if n_perm > 1 else 0.0
        crit = float(stats.norm.ppf(1.0 - self.alpha / 2.0))
        return ComparisonResult(
            name=name,
            test="paired_permutation",
            n_units=n_units,
            mean_a=a_mean,
            mean_b=b_mean,
            delta=obs,
            se=se,
            statistic=obs / se if se > 0.0 else 0.0,
            p_value=p_val,
            ci_lo=obs - crit * se,
            ci_hi=obs + crit * se,
            level=self.level,
            significant=p_val < self.alpha,
            higher_is_better=self.higher_is_better,
            verdict=_direction(obs, p_val, self.alpha, self.higher_is_better),
            metadata={
                "n_perm": int(n_perm),
                "block_size": int(block_size),
                "grouped": groups is not None,
            },
        )

    def bootstrap(
        self,
        loss_a: Sequence[float] | np.ndarray,
        loss_b: Sequence[float] | np.ndarray,
        *,
        groups: Sequence[Any] | np.ndarray | None = None,
        block_size: int = 1,
        n_boot: int = 2000,
        name: str = "comparison",
    ) -> ComparisonResult:
        """Paired percentile bootstrap CI (supports cluster and block resampling)."""
        if n_boot < 1:
            raise ValueError(f"n_boot must be >= 1, got {n_boot}")
        a, b = _as_paired_arrays(loss_a, loss_b)
        d = b - a
        if groups is not None:
            units = _aggregate_groups(d, groups)
            a_mean = float(_aggregate_groups(a, groups).mean())
            b_mean = float(_aggregate_groups(b, groups).mean())
        else:
            units = _aggregate_blocks(d, block_size)
            a_mean = float(a.mean())
            b_mean = float(b.mean())
        n_units = int(units.size)
        obs = float(units.mean())
        rng = np.random.default_rng(self.seed)
        idx = rng.integers(0, n_units, size=(n_boot, n_units))
        draws = units[idx].mean(axis=1)
        lo_q = 100.0 * (self.alpha / 2.0)
        hi_q = 100.0 * (1.0 - self.alpha / 2.0)
        ci_lo, ci_hi = (float(v) for v in np.percentile(draws, [lo_q, hi_q]))
        se = float(np.std(draws, ddof=1)) if n_boot > 1 else 0.0
        # Two-sided bootstrap p-value around H0: delta = 0.
        p_pos = (float(np.sum(draws >= 0.0)) + 1.0) / (n_boot + 1.0)
        p_neg = (float(np.sum(draws <= 0.0)) + 1.0) / (n_boot + 1.0)
        p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        return ComparisonResult(
            name=name,
            test="paired_bootstrap",
            n_units=n_units,
            mean_a=a_mean,
            mean_b=b_mean,
            delta=obs,
            se=se,
            statistic=obs / se if se > 0.0 else 0.0,
            p_value=p_val,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            level=self.level,
            significant=not (ci_lo <= 0.0 <= ci_hi),
            higher_is_better=self.higher_is_better,
            verdict=_direction(obs, p_val, self.alpha, self.higher_is_better),
            metadata={
                "n_boot": int(n_boot),
                "block_size": int(block_size),
                "grouped": groups is not None,
            },
        )

    def compare_all(
        self,
        loss_a: Sequence[float] | np.ndarray,
        loss_b: Sequence[float] | np.ndarray,
        *,
        horizon: int = 1,
        groups: Sequence[Any] | np.ndarray | None = None,
        block_size: int = 1,
        n_resamples: int = 2000,
        name: str = "comparison",
    ) -> dict[str, ComparisonResult]:
        """Run parametric, HAC, non-parametric, and resampling comparisons."""
        results = {
            "paired_t": self.paired_t(loss_a, loss_b, groups=groups, name=name),
            "wilcoxon": self.wilcoxon(loss_a, loss_b, groups=groups, name=name),
            "paired_permutation": self.permutation(
                loss_a,
                loss_b,
                groups=groups,
                block_size=block_size,
                n_perm=n_resamples,
                name=name,
            ),
            "paired_bootstrap": self.bootstrap(
                loss_a,
                loss_b,
                groups=groups,
                block_size=block_size,
                n_boot=n_resamples,
                name=name,
            ),
        }
        if groups is None and len(loss_a) >= 3:
            results["diebold_mariano"] = self.diebold_mariano(
                loss_a, loss_b, horizon=horizon, name=name
            )
        return results


class MultipleTestingAdjuster:
    """Adjust p-values across multiple hypotheses (Holm-Bonferroni or BH-FDR).

    Args:
        method: ``"holm"`` (step-down FWER control, Holm 1979) or ``"bh"``
            (step-up FDR control, Benjamini & Hochberg 1995).
        alpha: Significance threshold after adjustment (default ``0.05``).
    """

    def __init__(
        self,
        method: AdjustMethod = "holm",
        *,
        alpha: float = 0.05,
    ) -> None:
        if method not in ("holm", "bh"):
            raise ValueError(f"method must be 'holm' or 'bh', got {method!r}")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.method: AdjustMethod = method
        self.alpha = float(alpha)

    def adjust_p_values(self, p_values: Sequence[float]) -> np.ndarray:
        """Return adjusted p-values in the original input order."""
        p = np.asarray(p_values, dtype=np.float64).ravel()
        m = int(p.size)
        if m == 0:
            return np.empty(0, dtype=np.float64)
        if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
            raise ValueError("p_values must be finite numbers in [0, 1]")
        order = np.argsort(p)
        sorted_p = p[order]
        adjusted_sorted = np.empty(m, dtype=np.float64)
        if self.method == "holm":
            multipliers = m - np.arange(m, dtype=np.float64)
            raw = multipliers * sorted_p
            adjusted_sorted = np.maximum.accumulate(raw)
        else:
            ranks = np.arange(1, m + 1, dtype=np.float64)
            raw = (m / ranks) * sorted_p
            adjusted_sorted = np.minimum.accumulate(raw[::-1])[::-1]
        adjusted_sorted = np.clip(adjusted_sorted, 0.0, 1.0)
        out = np.empty(m, dtype=np.float64)
        out[order] = adjusted_sorted
        return out

    def adjust(self, comparisons: Sequence[ComparisonResult]) -> MultipleTestResult:
        """Apply multiple-testing correction to a sequence of comparison results."""
        comp_tuple = tuple(comparisons)
        adj = self.adjust_p_values([c.p_value for c in comp_tuple])
        adj_tuple = tuple(float(v) for v in adj)
        rejected = tuple(bool(v < self.alpha) for v in adj_tuple)
        return MultipleTestResult(
            method=self.method,
            alpha=self.alpha,
            comparisons=comp_tuple,
            adjusted_p_values=adj_tuple,
            rejected=rejected,
        )
