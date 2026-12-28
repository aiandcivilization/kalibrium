"""Leak-free Prefix@k and Causal(+arcsinh) normalizers (arXiv:2606.09954).

Eliminates look-ahead leakage induced by global or non-causal RevIN statistics
in autoregressive and long-context time-series models.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, override

import numpy as np
import polars as pl

from kalibrium.transforms._base import (
    MAD_SCALE_NORMAL,
    BaseScaler,
    from_matrix,
    get_transform_kernels,
    safe_scale,
    to_matrix,
)

CausalMode = Literal["causal", "prefix"]


@dataclass(frozen=True, slots=True)
class CausalNormState:
    """Per-step causal location/scale statistics for exact leak-free inversion."""

    locs: np.ndarray
    scales: np.ndarray
    apply_arcsinh: bool


def _causal_col_numpy(
    col: np.ndarray,
    *,
    window: int,
    min_periods: int,
    robust: bool,
    eps: float,
    apply_arcsinh: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = col.size
    out = np.full(n, np.nan, dtype=np.float64)
    locs = np.full(n, np.nan, dtype=np.float64)
    scales = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        val = col[i]
        if not np.isfinite(val):
            continue
        start = 0 if window <= 0 else max(0, i - window)
        hist = col[start:i]
        hist = hist[np.isfinite(hist)]
        if hist.size < min_periods:
            continue
        if robust:
            loc = float(np.median(hist))
            raw_scale = float(np.median(np.abs(hist - loc))) * MAD_SCALE_NORMAL
        else:
            loc = float(np.mean(hist))
            raw_scale = float(np.std(hist))
        sc = raw_scale if raw_scale > eps else 1.0
        z = (val - loc) / sc
        out[i] = np.arcsinh(z) if apply_arcsinh else z
        locs[i] = loc
        scales[i] = sc
    return out, locs, scales


class CausalWindowNormalizer(BaseScaler):
    """Strictly causal (past-only) or ``Prefix@k`` normalizer with optional ``arcsinh``.

    Implements the two leak-free regimes highlighted by Vilhes et al. (2026,
    arXiv:2606.09954):
    - ``mode="causal"``: row ``t`` is normalized strictly from past rows
      ``[max(0, t - window), t)`` (``window=None`` -> expanding history).
    - ``mode="prefix"``: all rows are normalized using only the initial
      ``prefix_len`` rows (fitted deterministically on the prefix).
    - ``apply_arcsinh=True``: composes ``arcsinh(z)`` for tail robustness
      (``Causal+sinh^-1``).
    """

    def __init__(
        self,
        *,
        mode: CausalMode = "causal",
        window: int | None = None,
        prefix_len: int = 96,
        min_periods: int = 16,
        robust: bool = False,
        apply_arcsinh: bool = True,
        eps: float = 1e-8,
    ) -> None:
        if mode not in ("causal", "prefix"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'causal' or 'prefix'.")
        if window is not None and window < 1:
            raise ValueError(f"window must be >= 1 or None, got {window}")
        if prefix_len < 1:
            raise ValueError(f"prefix_len must be >= 1, got {prefix_len}")
        if min_periods < 1:
            raise ValueError(f"min_periods must be >= 1, got {min_periods}")
        super().__init__()
        self.mode: CausalMode = mode
        self.window = window
        self.prefix_len = int(prefix_len)
        self.min_periods = int(min_periods)
        self.robust = robust
        self.apply_arcsinh = apply_arcsinh
        self.eps = float(eps)
        self.prefix_loc_: np.ndarray = np.empty(0, dtype=np.float64)
        self.prefix_scale_: np.ndarray = np.empty(0, dtype=np.float64)
        self.last_state_: CausalNormState | None = None

    @override
    def _fit_matrix(self, mat: np.ndarray) -> None:
        d = mat.shape[1]
        prefix = mat[: self.prefix_len]
        locs = np.zeros(d, dtype=np.float64)
        scales = np.ones(d, dtype=np.float64)
        for j in range(d):
            finite = prefix[:, j]
            finite = finite[np.isfinite(finite)]
            if finite.size == 0:
                continue
            if self.robust:
                med = float(np.median(finite))
                locs[j] = med
                scales[j] = float(np.median(np.abs(finite - med))) * MAD_SCALE_NORMAL
            else:
                locs[j] = float(np.mean(finite))
                scales[j] = float(np.std(finite))
        self.prefix_loc_ = locs
        self.prefix_scale_ = safe_scale(scales, self.eps)

    @override
    def _transform_matrix(self, mat: np.ndarray) -> np.ndarray:
        if self.mode == "prefix":
            z = np.where(
                np.isfinite(mat),
                (mat - self.prefix_loc_) / self.prefix_scale_,
                np.nan,
            )
            out = np.arcsinh(z) if self.apply_arcsinh else z
            self.last_state_ = CausalNormState(
                locs=np.broadcast_to(self.prefix_loc_, mat.shape).copy(),
                scales=np.broadcast_to(self.prefix_scale_, mat.shape).copy(),
                apply_arcsinh=self.apply_arcsinh,
            )
            return out

        n, d = mat.shape
        out = np.full((n, d), np.nan, dtype=np.float64)
        locs = np.full((n, d), np.nan, dtype=np.float64)
        scales = np.full((n, d), np.nan, dtype=np.float64)
        win = 0 if self.window is None else int(self.window)
        kernels = get_transform_kernels()

        for j in range(d):
            col = np.ascontiguousarray(mat[:, j], dtype=np.float64)
            if kernels is not None:
                key = "causal_median_mad_nb" if self.robust else "causal_mean_std_nb"
                o_j, l_j, s_j = kernels[key](
                    col, win, self.min_periods, self.eps, self.apply_arcsinh
                )
            else:
                o_j, l_j, s_j = _causal_col_numpy(
                    col,
                    window=win,
                    min_periods=self.min_periods,
                    robust=self.robust,
                    eps=self.eps,
                    apply_arcsinh=self.apply_arcsinh,
                )
            out[:, j] = o_j
            locs[:, j] = l_j
            scales[:, j] = s_j

        self.last_state_ = CausalNormState(
            locs=locs, scales=scales, apply_arcsinh=self.apply_arcsinh
        )
        return out

    @override
    def _inverse_matrix(self, mat: np.ndarray) -> np.ndarray:
        if self.mode == "prefix":
            z = np.sinh(mat) if self.apply_arcsinh else mat
            return np.where(np.isfinite(z), z * self.prefix_scale_ + self.prefix_loc_, np.nan)
        if self.last_state_ is None or self.last_state_.locs.shape != mat.shape:
            raise RuntimeError(
                "Causal mode inverse_transform requires matching last_state_ from transform(), "
                "or pass explicit state via inverse_with_state()."
            )
        z = np.sinh(mat) if self.apply_arcsinh else mat
        return np.where(np.isfinite(z), z * self.last_state_.scales + self.last_state_.locs, np.nan)

    def inverse_with_state(
        self,
        X: np.ndarray | pl.DataFrame,
        state: CausalNormState,
        *,
        columns: Sequence[str] | None = None,
    ) -> np.ndarray | pl.DataFrame:
        """Invert causal normalized predictions using an explicit :class:`CausalNormState`."""
        use_cols = columns if columns is not None else (
            self.feature_names_ if isinstance(X, pl.DataFrame) else None
        )
        mat, env = to_matrix(X, use_cols)
        z = np.sinh(mat) if state.apply_arcsinh else mat
        raw = np.where(np.isfinite(z), z * state.scales + state.locs, np.nan)
        return from_matrix(raw, env)
