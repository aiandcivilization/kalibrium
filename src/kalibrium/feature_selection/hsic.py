"""Nonlinear kernel feature selection (HSIC Lasso) and dual mu/sigma selection.

- :class:`HSICLassoSelector` implements RBF-kernel Hilbert-Schmidt Independence
  Criterion Lasso (Yamada et al., arXiv:1608.04048) in pure NumPy +
  ``sklearn.linear_model.Lasso(positive=True)`` for fast, model-free nonlinear
  relevance/redundancy screening.
- :class:`DualTargetFeatureSelector` (MIXSAMOS-GB, Jobst 2024, arXiv:2412.09583)
  selects separate compact subsets for **location** (``y``) and **dispersion**
  (``|y - baseline|``) and returns their ordered union (ideal for probabilistic
  foundation models such as Chronos-3).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

from kalibrium.feature_selection.mrmr import MRMRSelector
from kalibrium.feature_selection.redundancy import _prepare_matrix
from kalibrium.feature_selection.schemas import DualSelectionResult, SelectionResult


def _median_rbf_gram(col: np.ndarray) -> np.ndarray:
    """Normalized double-centered RBF Gram matrix for one 1D feature vector."""
    x = np.asarray(col, dtype=np.float64).reshape(-1, 1)
    std = float(np.std(x))
    if std < 1e-12:
        n = x.shape[0]
        return np.zeros((n, n), dtype=np.float64)
    xs = (x - float(np.mean(x))) / std
    d2 = (xs - xs.T) ** 2
    sigma2 = max(float(np.median(d2[d2 > 0])) if np.any(d2 > 0) else 1.0, 1e-6)
    K = np.exp(-d2 / (2.0 * sigma2))
    # Double centering: H K H without explicitly allocating H.
    row_m = np.mean(K, axis=1, keepdims=True)
    col_m = np.mean(K, axis=0, keepdims=True)
    grand = float(np.mean(K))
    Kc = K - row_m - col_m + grand
    norm = float(np.linalg.norm(Kc, ord="fro"))
    return Kc / norm if norm > 1e-12 else np.zeros_like(Kc)


class HSICLassoSelector:
    """Model-free nonlinear feature selector via RBF-kernel HSIC Lasso.

    Solves ``min_{beta >= 0} 0.5 * ||vec(L) - sum_j beta_j vec(K_j)||^2 + alpha * ||beta||_1``
    on chronologically subsampled rows (default ``max_samples=400`` keeps the
    Gram vectorization fast and memory-safe even for 100k-row datasets).
    """

    def __init__(
        self,
        *,
        k: int | None = None,
        alpha: float = 0.05,
        max_samples: int = 400,
        protected: Sequence[str] = (),
    ) -> None:
        self.k = k
        self.alpha = float(alpha)
        self.max_samples = int(max_samples)
        self.protected = tuple(protected)
        self.result_: SelectionResult | None = None

    def _clean_subsample(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        yv = np.asarray(y, dtype=np.float64).ravel()
        ok = np.isfinite(yv)
        Xc = np.asarray(X[ok], dtype=np.float64).copy()
        yc = yv[ok]
        for j in range(Xc.shape[1]):
            col = Xc[:, j]
            fin = np.isfinite(col)
            Xc[~fin, j] = float(np.median(col[fin])) if fin.any() else 0.0
        n = Xc.shape[0]
        if n > self.max_samples and self.max_samples >= 20:
            idx = np.linspace(0, n - 1, self.max_samples, dtype=int)
            Xc, yc = Xc[idx], yc[idx]
        return Xc, yc

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        feature_names: Sequence[str] | None = None,
    ) -> HSICLassoSelector:
        arr, names = _prepare_matrix(X, feature_names)
        d = len(names)
        if d == 0:
            self.result_ = SelectionResult(
                method="hsic_lasso",
                task="regression",
                selected=(),
                dropped=(),
                relevance={},
                scores={},
            )
            return self

        Xs, ys = self._clean_subsample(arr, y)
        if Xs.shape[0] < 10:
            raise ValueError(f"Need at least 10 finite rows for HSIC Lasso, got {Xs.shape[0]}.")

        L = _median_rbf_gram(ys).ravel()
        K_vecs = np.column_stack([_median_rbf_gram(Xs[:, j]).ravel() for j in range(d)])
        # Exact n^2-invariant HSIC Lasso objective (Yamada et al., 1608.04048):
        #   min_{beta >= 0} 0.5 * beta^T G beta - beta^T c + (alpha * max(c)) * 1^T beta
        # where G_{jk} = <K_j, K_k>_F in [-1, 1] and c_j = <K_j, L>_F in [0, 1].
        G = K_vecs.T @ K_vecs
        c = np.maximum(K_vecs.T @ L, 0.0)
        raw_hsic = c
        lam = self.alpha * float(np.max(c)) if np.max(c) > 0 else 0.0

        def _obj_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
            Gb = G @ beta
            val = 0.5 * float(beta @ Gb) - float(c @ beta) + lam * float(np.sum(beta))
            grad = Gb - c + lam
            return val, grad

        opt = minimize(
            _obj_and_grad,
            np.zeros(d, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, None)] * d,
        )
        coef = np.maximum(opt.x, 0.0)

        k_target = d if self.k is None else max(1, min(int(self.k), d))
        protected_set = set(self.protected)
        order = sorted(
            range(d),
            key=lambda j: (
                names[j] not in protected_set,
                -float(coef[j]),
                -float(raw_hsic[j]),
            ),
        )
        # Prefer non-zero HSIC-Lasso coefficients; top up by marginal HSIC if k requested.
        selected_idx = order[:k_target]
        selected = tuple(names[j] for j in selected_idx)
        sel_set = set(selected)
        dropped = tuple(n for n in names if n not in sel_set)

        self.result_ = SelectionResult(
            method="hsic_lasso",
            task="regression",
            selected=selected,
            dropped=dropped,
            relevance={names[j]: round(float(raw_hsic[j]), 6) for j in range(d)},
            scores={names[j]: round(float(coef[j]), 6) for j in range(d)},
        )
        return self

    def transform(
        self,
        X: np.ndarray,
        *,
        feature_names: Sequence[str] | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        if self.result_ is None:
            raise RuntimeError("Call fit() before transform().")
        arr, names = _prepare_matrix(X, feature_names)
        idx_map = {n: i for i, n in enumerate(names)}
        idx = [idx_map[n] for n in self.result_.selected if n in idx_map]
        kept = [names[i] for i in idx]
        return arr[:, idx], kept


class DualTargetFeatureSelector:
    """Select compact, non-redundant features separately for ``mu`` and ``sigma``.

    Inspired by MIXSAMOS-GB (arXiv:2412.09583): covariates that move the median
    (``y``) and covariates that predict forecast uncertainty (``|y - y_hat|``)
    are often distinct (e.g. inter-NWP spread helps interval width/Winkler far
    more than point RMSE).
    """

    def __init__(
        self,
        *,
        k_mu: int = 8,
        k_sigma: int = 6,
        selector: Literal["mrmr", "hsic_lasso"] = "mrmr",
        redundancy_method: Literal["spearman", "chatterjee", "hybrid"] = "spearman",
        max_samples: int | None = None,
        alpha: float = 0.05,
        protected: Sequence[str] = (),
        seed: int = 42,
    ) -> None:
        if selector not in ("mrmr", "hsic_lasso"):
            raise ValueError(f"Unknown selector {selector!r}; expected 'mrmr' or 'hsic_lasso'.")
        self.k_mu = int(k_mu)
        self.k_sigma = int(k_sigma)
        self.selector = selector
        self.redundancy_method = redundancy_method
        self.max_samples = max_samples
        self.alpha = float(alpha)
        self.protected = tuple(protected)
        self.seed = int(seed)
        self.result_: DualSelectionResult | None = None

    def _build(self, k: int):
        if self.selector == "hsic_lasso":
            return HSICLassoSelector(
                k=k,
                alpha=self.alpha,
                max_samples=self.max_samples if self.max_samples is not None else 400,
                protected=self.protected,
            )
        return MRMRSelector(
            k=k,
            method="mid",
            task="regression",
            redundancy_method=self.redundancy_method,
            max_samples=self.max_samples if self.max_samples is not None else 5000,
            seed=self.seed,
            protected=self.protected,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        feature_names: Sequence[str] | None = None,
        baseline_pred: np.ndarray | None = None,
    ) -> DualTargetFeatureSelector:
        arr, names = _prepare_matrix(X, feature_names)
        yv = np.asarray(y, dtype=np.float64).ravel()
        valid = np.isfinite(yv)
        Xv = arr[valid].copy()
        yw = yv[valid]
        for j in range(Xv.shape[1]):
            fin = np.isfinite(Xv[:, j])
            Xv[~fin, j] = float(np.median(Xv[fin, j])) if fin.any() else 0.0

        if baseline_pred is not None:
            base = np.asarray(baseline_pred, dtype=np.float64).ravel()[valid]
        else:
            # Fast linear ridge baseline to isolate location residual for sigma screening.
            Xm = (Xv - np.mean(Xv, axis=0)) / np.maximum(np.std(Xv, axis=0), 1e-8)
            base = Ridge(alpha=10.0).fit(Xm, yw).predict(Xm)

        abs_resid = np.abs(yw - base)
        mu_sel = self._build(self.k_mu).fit(Xv, yw, feature_names=names)
        sig_sel = self._build(self.k_sigma).fit(Xv, abs_resid, feature_names=names)
        assert mu_sel.result_ is not None and sig_sel.result_ is not None

        combined = tuple(dict.fromkeys([*mu_sel.result_.selected, *sig_sel.result_.selected]))
        self.result_ = DualSelectionResult(
            mu_selected=mu_sel.result_.selected,
            sigma_selected=sig_sel.result_.selected,
            combined_selected=combined,
            mu_result=mu_sel.result_,
            sigma_result=sig_sel.result_,
        )
        return self

    def transform(
        self,
        X: np.ndarray,
        *,
        feature_names: Sequence[str] | None = None,
        target: Literal["combined", "mu", "sigma"] = "combined",
    ) -> tuple[np.ndarray, list[str]]:
        if self.result_ is None:
            raise RuntimeError("Call fit() before transform().")
        arr, names = _prepare_matrix(X, feature_names)
        chosen = {
            "combined": self.result_.combined_selected,
            "mu": self.result_.mu_selected,
            "sigma": self.result_.sigma_selected,
        }[target]
        idx_map = {n: i for i, n in enumerate(names)}
        idx = [idx_map[n] for n in chosen if n in idx_map]
        return arr[:, idx], [names[i] for i in idx]
