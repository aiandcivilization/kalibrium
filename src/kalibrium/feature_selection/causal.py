"""Lazy pluggable wrapper around ``tigramite`` PCMCI / PCMCI+ causal discovery.

Protects against three practical failure modes of causal discovery in ML labs:
1. Running PCMCI on 200 expanded lag columns explodes in ``O(d^2)`` — guarded
   by ``max_vars`` (pass compact raw variables, not post-lag frames).
2. Leaked lags shorter than the real forecast cutoff — guarded by ``min_lag``.
3. Missing optional ``tigramite`` dependency — lazy import with an explicit
   install hint (``uv sync --extra causal``).
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from kalibrium.feature_selection.schemas import CausalLink


class TigramiteCausalSelector:
    """Causal parent discovery for compact multivariate time series.

    Parameters
    ----------
    target_col:
        Name of the target variable inside ``feature_names``.
    min_lag:
        Minimum lag (in steps) returned as forecast-safe causal parents
        (e.g. ``1`` for one-step, or ``48`` for 48-hour hourly cutoff).
    max_lag:
        Maximum lag explored by PCMCI/PCMCI+ (``tau_max``).
    algorithm:
        ``"pcmci"`` (lagged links only) or ``"pcmci_plus"`` (adds
        contemporaneous links at lag 0).
    alpha_level:
        Significance threshold for conditional independence pruning.
    max_vars:
        Hard guard against running ``O(d^2)`` causal discovery on exploded
        lag-engineered tables.
    """

    def __init__(
        self,
        target_col: str,
        *,
        min_lag: int = 1,
        max_lag: int = 24,
        algorithm: Literal["pcmci", "pcmci_plus"] = "pcmci",
        alpha_level: float = 0.01,
        max_vars: int = 35,
    ) -> None:
        if min_lag < 0 or max_lag < max(1, min_lag):
            raise ValueError(
                f"Invalid lags: min_lag={min_lag}, max_lag={max_lag} (need 0 <= min_lag <= max_lag, max_lag >= 1)"
            )
        if algorithm not in ("pcmci", "pcmci_plus"):
            raise ValueError(f"Unknown algorithm: {algorithm!r}")
        self.target_col = target_col
        self.min_lag = int(min_lag)
        self.max_lag = int(max_lag)
        self.algorithm = algorithm
        self.alpha_level = float(alpha_level)
        self.max_vars = int(max_vars)
        self.links_: tuple[CausalLink, ...] = ()

    @staticmethod
    def _import_tigramite() -> tuple[Any, Any, Any]:
        try:
            pp = importlib.import_module("tigramite.data_processing")
            parcorr_mod = importlib.import_module("tigramite.independence_tests.parcorr")
            pcmci_mod = importlib.import_module("tigramite.pcmci")
        except ImportError as exc:
            raise ImportError(
                "TigramiteCausalSelector requires optional package 'tigramite'. "
                "Install it with: uv sync --extra causal"
            ) from exc
        return pp, parcorr_mod.ParCorr, pcmci_mod.PCMCI

    def _validate_inputs(
        self,
        X: np.ndarray,
        feature_names: Sequence[str],
    ) -> tuple[np.ndarray, list[str], int]:
        arr = np.asarray(X, dtype=np.float64)
        names = list(feature_names)
        if arr.ndim != 2 or arr.shape[1] != len(names):
            raise ValueError(
                f"X shape {arr.shape} does not match feature_names length {len(names)}"
            )
        if len(names) > self.max_vars:
            raise ValueError(
                f"Refusing PCMCI on {len(names)} variables (max_vars={self.max_vars}). "
                "Run RedundancyPruner or pass compact raw variables before lag expansion."
            )
        if self.target_col not in names:
            raise ValueError(f"target_col {self.target_col!r} not in feature_names")
        return arr, names, names.index(self.target_col)

    def fit(
        self,
        X: np.ndarray,
        *,
        feature_names: Sequence[str],
        cond_ind_test: Any | None = None,
    ) -> TigramiteCausalSelector:
        arr, names, target_idx = self._validate_inputs(X, feature_names)
        pp, ParCorr, PCMCI = self._import_tigramite()

        # Replace non-finite values with causal forward-fill fallback column median.
        clean = arr.copy()
        for j in range(clean.shape[1]):
            col = clean[:, j]
            finite = np.isfinite(col)
            fill = float(np.median(col[finite])) if finite.any() else 0.0
            clean[~finite, j] = fill

        dataframe = pp.DataFrame(clean, var_names=names)
        ci_test = cond_ind_test if cond_ind_test is not None else ParCorr(significance="analytic")
        pcmci = PCMCI(dataframe=dataframe, cond_ind_test=ci_test, verbosity=0)
        if self.algorithm == "pcmci":
            results = pcmci.run_pcmci(
                tau_min=self.min_lag,
                tau_max=self.max_lag,
                pc_alpha=self.alpha_level,
            )
        else:
            results = pcmci.run_pcmciplus(
                tau_min=self.min_lag,
                tau_max=self.max_lag,
                pc_alpha=self.alpha_level,
            )

        graph = results["graph"]
        val_matrix = results["val_matrix"]
        p_matrix = results["p_matrix"]

        links: list[CausalLink] = []
        for src_idx, src_name in enumerate(names):
            for lag in range(self.min_lag, self.max_lag + 1):
                link_type = str(graph[src_idx, target_idx, lag])
                p_val = float(p_matrix[src_idx, target_idx, lag])
                if not link_type or p_val > self.alpha_level:
                    continue
                links.append(
                    CausalLink(
                        source=src_name,
                        target=self.target_col,
                        lag=lag,
                        score=round(float(val_matrix[src_idx, target_idx, lag]), 6),
                        p_value=round(p_val, 8),
                        link_type=link_type,
                    )
                )
        links.sort(key=lambda lk: (-abs(lk.score), lk.lag))
        self.links_ = tuple(links)
        return self

    def parent_names(self) -> list[str]:
        """Return unique causal source names ordered by strongest effect."""
        seen: list[str] = []
        for lk in self.links_:
            if lk.source not in seen:
                seen.append(lk.source)
        return seen
