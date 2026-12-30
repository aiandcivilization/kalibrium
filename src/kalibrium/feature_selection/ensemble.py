"""Multi-model NWP ensemble decomposition & zero-training member audit.

Implements two complementary ideas from weather ensemble postprocessing:

- **Internal degrees of freedom** (Höhlein et al., arXiv:2309.04452): summarize
  multi-member ensembles via ``mean``, ``std``, ``range``, ``iqr`` and ``skew``
  instead of blindly concatenating collinear raw columns.
- **Non-exchangeable group deviations & dual mu/sigma screening** (MIXSAMOS-GB,
  Jobst 2024, arXiv:2412.09583): because distinct NWP models (e.g. ICON-D2,
  ICON-EU, ECMWF IFS, GFS) have different biases and resolutions, evaluate each
  deviation ``d_m = x_m - mean`` separately against the **location residual**
  ``r = y - f(mean)`` and the **dispersion residual** ``|r|``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.optimize import minimize

from kalibrium.feature_selection.redundancy import chatterjee_xi
from kalibrium.feature_selection.schemas import EnsembleAuditReport, MemberDiagnostic


def _as_member_matrix(
    members: Mapping[str, np.ndarray],
    names: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    if not members:
        raise ValueError("members mapping must contain at least one model array.")
    keys = names if names is not None else tuple(members.keys())
    cols: list[np.ndarray] = []
    n_rows: int | None = None
    for k in keys:
        arr = np.asarray(members[k], dtype=np.float64).ravel()
        if n_rows is None:
            n_rows = arr.shape[0]
        elif arr.shape[0] != n_rows:
            raise ValueError(f"Member {k!r} has {arr.shape[0]} rows, expected {n_rows}.")
        cols.append(arr)
    return np.column_stack(cols), keys


class EnsembleDecomposer:
    """Decompose non-exchangeable ensemble members into summary, deviations, and weights.

    Fits strictly on training data (ridge-shrunk convex member weights, linear
    mean-only baseline, optional standardization statistics) and emits a
    zero-training :class:`EnsembleAuditReport` separating location (``mu``) and
    dispersion (``sigma``) utility per member.
    """

    def __init__(
        self,
        *,
        mu_threshold: float = 0.04,
        sigma_threshold: float = 0.08,
        ridge: float = 1e-2,
        include_anomalies: bool = False,
        max_samples: int = 8000,
        seed: int = 42,
    ) -> None:
        self.mu_threshold = float(mu_threshold)
        self.sigma_threshold = float(sigma_threshold)
        self.ridge = float(ridge)
        self.include_anomalies = bool(include_anomalies)
        self.max_samples = int(max_samples)
        self.seed = int(seed)
        self.member_names_: tuple[str, ...] = ()
        self.weights_: dict[str, float] = {}
        self.member_mean_: np.ndarray | None = None
        self.member_std_: np.ndarray | None = None
        self.report_: EnsembleAuditReport | None = None

    def _fit_convex_weights(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fit non-negative weights summing to 1 shrunk toward uniform (prevents overfitting)."""
        m = X.shape[1]
        uniform = np.full(m, 1.0 / m, dtype=np.float64)
        if m == 1:
            return uniform
        scale = max(float(np.var(y)), 1e-12)

        def loss(w: np.ndarray) -> float:
            err = X @ w - y
            return float(np.mean(err * err) / scale + self.ridge * np.sum((w - uniform) ** 2))

        res = minimize(
            loss,
            uniform,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        )
        w = np.clip(res.x if res.success else uniform, 0.0, 1.0)
        total = float(np.sum(w))
        return w / total if total > 0 else uniform

    @staticmethod
    def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
        ok = np.isfinite(a) & np.isfinite(b)
        if int(ok.sum()) < 20:
            return 0.0
        sa, sb = a[ok], b[ok]
        if sa.std() < 1e-12 or sb.std() < 1e-12:
            return 0.0
        return float(abs(np.corrcoef(sa, sb)[0, 1]))

    @staticmethod
    def _signed_corr(a: np.ndarray, b: np.ndarray) -> float:
        ok = np.isfinite(a) & np.isfinite(b)
        if int(ok.sum()) < 20:
            return 0.0
        sa, sb = a[ok], b[ok]
        if sa.std() < 1e-12 or sb.std() < 1e-12:
            return 0.0
        return float(np.corrcoef(sa, sb)[0, 1])

    def _subsample(self, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
        n = arrays[0].shape[0]
        if n <= self.max_samples or self.max_samples < 30:
            return arrays
        idx = np.linspace(0, n - 1, self.max_samples, dtype=int)
        return tuple(a[idx] for a in arrays)

    def fit(self, members: Mapping[str, np.ndarray], y: np.ndarray) -> EnsembleDecomposer:
        X, names = _as_member_matrix(members)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if X.shape[0] != y_arr.shape[0]:
            raise ValueError(f"members have {X.shape[0]} rows, y has {y_arr.shape[0]}.")
        valid = np.isfinite(y_arr) & np.all(np.isfinite(X), axis=1)
        if int(valid.sum()) < 20:
            raise ValueError(f"Need at least 20 complete finite rows, got {int(valid.sum())}.")

        Xv, yv = X[valid], y_arr[valid]
        self.member_names_ = names
        self.member_mean_ = np.mean(Xv, axis=0)
        self.member_std_ = np.maximum(np.std(Xv, axis=0), 1e-8)

        weights = self._fit_convex_weights(Xv, yv)
        self.weights_ = {k: round(float(w), 6) for k, w in zip(names, weights, strict=True)}

        ens_mean = np.mean(Xv, axis=1)
        ens_std = np.std(Xv, axis=1)
        slope, intercept = np.polyfit(ens_mean, yv, 1) if ens_mean.std() > 1e-12 else (0.0, float(np.mean(yv)))
        resid = yv - (slope * ens_mean + intercept)
        abs_resid = np.abs(resid)
        base_r2 = float(1.0 - np.var(resid) / max(np.var(yv), 1e-12))

        (ens_std_s, abs_resid_s, resid_s) = self._subsample(ens_std, abs_resid, resid)
        spread_corr = self._signed_corr(ens_std, abs_resid)
        spread_xi = float(chatterjee_xi(ens_std_s, abs_resid_s, seed=self.seed))

        diags: list[MemberDiagnostic] = []
        keep_mu: list[str] = []
        keep_sigma: list[str] = []
        redundant: list[str] = []

        for j, name in enumerate(names):
            dev = Xv[:, j] - ens_mean
            (dev_s,) = self._subsample(dev)
            mu_c = self._signed_corr(dev, resid)
            mu_x = float(chatterjee_xi(dev_s, resid_s, seed=self.seed))
            sig_c = self._abs_corr(np.abs(dev), abs_resid)
            sig_x = float(chatterjee_xi(np.abs(dev_s), abs_resid_s, seed=self.seed))

            use_mu = max(abs(mu_c), mu_x) >= self.mu_threshold
            use_sig = max(sig_c, sig_x) >= self.sigma_threshold
            if use_mu and use_sig:
                verdict = "keep_both"
            elif use_mu:
                verdict = "keep_mu"
            elif use_sig:
                verdict = "keep_sigma"
            else:
                verdict = "redundant"
            if use_mu:
                keep_mu.append(name)
            if use_sig:
                keep_sigma.append(name)
            if not use_mu and not use_sig:
                redundant.append(name)

            diags.append(
                MemberDiagnostic(
                    name=name,
                    weight=float(self.weights_[name]),
                    mu_corr=round(mu_c, 4),
                    mu_xi=round(mu_x, 4),
                    sigma_corr=round(sig_c, 4),
                    sigma_xi=round(sig_x, 4),
                    verdict=verdict,
                )
            )

        self.report_ = EnsembleAuditReport(
            base_r2_mean_only=round(base_r2, 4),
            spread_sigma_corr=round(spread_corr, 4),
            spread_sigma_xi=round(spread_xi, 4),
            members=tuple(diags),
            keep_for_mu=tuple(keep_mu),
            keep_for_sigma=tuple(keep_sigma),
            redundant=tuple(redundant),
        )
        return self

    def transform(
        self,
        members: Mapping[str, np.ndarray],
        *,
        prefix: str = "ens",
        only_kept_deviations: bool = True,
    ) -> dict[str, np.ndarray]:
        """Build summary statistics, weighted mean, and non-redundant deviations."""
        if not self.member_names_ or self.report_ is None:
            raise RuntimeError("Call fit() before transform().")
        X, names = _as_member_matrix(members, self.member_names_)
        w = np.array([self.weights_[k] for k in names], dtype=np.float64)

        ens_mean = np.nanmean(X, axis=1)
        ens_wmean = np.sum(np.nan_to_num(X, nan=0.0) * w[None, :], axis=1)
        ens_std = np.nanstd(X, axis=1)
        ens_min = np.nanmin(X, axis=1)
        ens_max = np.nanmax(X, axis=1)
        q25 = np.nanpercentile(X, 25, axis=1)
        q75 = np.nanpercentile(X, 75, axis=1)
        centered = X - ens_mean[:, None]
        denom = np.maximum(ens_std, 1e-8)
        ens_skew = np.nanmean((centered / denom[:, None]) ** 3, axis=1)

        out: dict[str, np.ndarray] = {
            f"{prefix}_mean": ens_mean,
            f"{prefix}_weighted_mean": ens_wmean,
            f"{prefix}_std": ens_std,
            f"{prefix}_range": ens_max - ens_min,
            f"{prefix}_iqr": q75 - q25,
            f"{prefix}_skew": np.where(ens_std > 1e-8, ens_skew, 0.0),
        }

        kept_set = set(self.report_.keep_for_mu) | set(self.report_.keep_for_sigma)
        for j, name in enumerate(names):
            if only_kept_deviations and name not in kept_set:
                continue
            out[f"{prefix}_dev_{name}"] = X[:, j] - ens_mean
            if self.include_anomalies and self.member_mean_ is not None and self.member_std_ is not None:
                out[f"{prefix}_anom_{name}"] = (X[:, j] - self.member_mean_[j]) / self.member_std_[j]
        return out

    def fit_transform(
        self,
        members: Mapping[str, np.ndarray],
        y: np.ndarray,
        *,
        prefix: str = "ens",
        only_kept_deviations: bool = True,
    ) -> dict[str, np.ndarray]:
        self.fit(members, y)
        return self.transform(members, prefix=prefix, only_kept_deviations=only_kept_deviations)
