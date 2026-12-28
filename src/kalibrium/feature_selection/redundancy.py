"""Fast redundancy detection: Spearman, Chatterjee's xi, and hybrid clustering.

Addresses two classic blind spots of PPS and Pearson correlation:
- Pearson/Spearman miss non-monotonic functional dependencies (``x^2``, ``sin(x)``).
- Full PPS ``O(d^2)`` fits ``d * (d - 1)`` decision trees, which stalls past
  ~40 features. Chatterjee's xi (JASA 2021) runs in ``O(n log n)`` with exact
  tie handling and detects arbitrary functional dependence.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

from kalibrium.feature_selection.schemas import FeatureCluster, RedundancyReport

RedundancyMethod = Literal["spearman", "chatterjee", "hybrid"]

_NUMBA_KERNELS: tuple[Any, ...] | None = None
_NUMBA_CHECKED = False


def _get_numba_kernels() -> tuple[Any, ...] | None:
    """Lazily compile parallel Numba kernels for pairwise Chatterjee's xi."""
    global _NUMBA_KERNELS, _NUMBA_CHECKED
    if _NUMBA_CHECKED:
        return _NUMBA_KERNELS
    _NUMBA_CHECKED = True
    try:
        numba = importlib.import_module("numba")
    except ImportError:
        _NUMBA_KERNELS = None
        return None

    njit = numba.njit
    prange = numba.prange

    @njit(cache=True)
    def _xi_sorted_ranks(r_max: np.ndarray, l_min: np.ndarray, order: np.ndarray) -> float:
        n = order.size
        if n < 3:
            return 0.0
        denom = 0.0
        for i in range(n):
            lv = l_min[i]
            denom += lv * (n - lv)
        denom *= 2.0
        if denom <= 0.0:
            return 0.0
        num = 0.0
        prev = r_max[order[0]]
        for k in range(1, n):
            cur = r_max[order[k]]
            num += abs(cur - prev)
            prev = cur
        xi = 1.0 - (n * num) / denom
        if xi < 0.0:
            return 0.0
        if xi > 1.0:
            return 1.0
        return xi

    @njit(cache=True, parallel=True)
    def _pairwise_chatterjee_numba(
        orders: np.ndarray,
        r_max_mat: np.ndarray,
        l_min_mat: np.ndarray,
        base_sim: np.ndarray,
        use_hybrid: bool,
    ) -> np.ndarray:
        d = orders.shape[0]
        out = base_sim.copy()
        for i in prange(d):
            out[i, i] = 1.0
            ord_i = orders[i]
            r_i = r_max_mat[i]
            l_i = l_min_mat[i]
            for j in range(i + 1, d):
                xi_ij = _xi_sorted_ranks(r_max_mat[j], l_min_mat[j], ord_i)
                xi_ji = _xi_sorted_ranks(r_i, l_i, orders[j])
                val = xi_ij if xi_ij >= xi_ji else xi_ji
                if use_hybrid and base_sim[i, j] > val:
                    val = base_sim[i, j]
                out[i, j] = val
                out[j, i] = val
        return out

    _NUMBA_KERNELS = (_pairwise_chatterjee_numba,)
    return _NUMBA_KERNELS


def chatterjee_backend() -> str:
    """Return the active backend for pairwise Chatterjee's xi (``numba`` or ``numpy``)."""
    return "numba" if _get_numba_kernels() is not None else "numpy"


def chatterjee_xi(
    x: np.ndarray,
    y: np.ndarray,
    *,
    seed: int = 0,
) -> float:
    """Compute Chatterjee's rank correlation ``xi_n(x, y)`` (JASA 2021).

    Measures functional dependence of ``y`` on ``x`` (asymmetric, non-monotonic).
    Handles ties in ``y`` via the exact Chatterjee eq. (1.1) denominator and
    breaks ties in ``x`` reproducibly using ``seed``.
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    n = x_arr.size
    if n < 3:
        return 0.0
    if np.all(x_arr == x_arr[0]) or np.all(y_arr == y_arr[0]):
        return 0.0

    # Break ties in x randomly (reproducible) before sorting by x.
    if np.unique(x_arr).size < n:
        rng = np.random.default_rng(seed)
        order = np.lexsort((rng.random(n), x_arr))
    else:
        order = np.argsort(x_arr, kind="mergesort")
    y_sorted = y_arr[order]

    # r_i = max rank of y_i; l_i = count of y_j >= y_i (exact tie adjustment).
    r = rankdata(y_sorted, method="max")
    l_count = n - rankdata(y_sorted, method="min") + 1.0
    denom = 2.0 * float(np.sum(l_count * (n - l_count)))
    if denom <= 0.0:
        return 0.0
    num = n * float(np.sum(np.abs(np.diff(r))))
    xi = 1.0 - num / denom
    return float(np.clip(xi, 0.0, 1.0))


def _prepare_matrix(
    X: np.ndarray,
    feature_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {arr.shape}")
    n_features = arr.shape[1]
    if feature_names is None:
        names = [f"f{i}" for i in range(n_features)]
    else:
        names = list(feature_names)
        if len(names) != n_features:
            raise ValueError(
                f"feature_names length ({len(names)}) != X.shape[1] ({n_features})"
            )
    return arr, names


def _spearman_abs_matrix(arr: np.ndarray) -> np.ndarray:
    n_features = arr.shape[1]
    ranked = np.empty_like(arr, dtype=np.float64)
    for j in range(n_features):
        col = arr[:, j]
        finite = np.isfinite(col)
        fill = float(np.median(col[finite])) if finite.any() else 0.0
        clean = np.where(finite, col, fill)
        ranked[:, j] = rankdata(clean, method="average")
    corr = np.corrcoef(ranked, rowvar=False)
    if n_features == 1:
        return np.array([[1.0]], dtype=np.float64)
    corr = np.nan_to_num(corr, nan=0.0, posinf=1.0, neginf=-1.0)
    sim = np.clip(np.abs(corr), 0.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim


def redundancy_matrix(
    X: np.ndarray,
    *,
    method: RedundancyMethod = "hybrid",
    max_samples: int = 4000,
    seed: int = 42,
) -> np.ndarray:
    """Compute a symmetric ``(d, d)`` similarity matrix in ``[0, 1]``.

    Methods:
    - ``"spearman"``: ``|Spearman rho|`` (very fast, monotonic only).
    - ``"chatterjee"``: ``max(xi(i, j), xi(j, i))`` (catches non-monotonic).
    - ``"hybrid"``: ``max(|Spearman|, xi(i, j), xi(j, i))`` — catches both
      monotonic and non-monotonic redundancy. Subsamples chronologically spaced
      rows when ``n > max_samples`` so time-series regimes are preserved.
    """
    arr, _ = _prepare_matrix(X)
    n, d = arr.shape
    if d == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n > max_samples and max_samples >= 10:
        idx = np.linspace(0, n - 1, max_samples, dtype=int)
        arr = arr[idx]

    if method == "spearman":
        return _spearman_abs_matrix(arr)
    if method not in ("chatterjee", "hybrid"):
        raise ValueError(f"Unknown redundancy method: {method!r}")

    sim = _spearman_abs_matrix(arr) if method == "hybrid" else np.eye(d, dtype=np.float64)
    kernels = _get_numba_kernels()
    if kernels is not None and np.isfinite(arr).all() and n >= 3:
        pairwise_fn = kernels[0]
        rng = np.random.default_rng(seed)
        orders = np.empty((d, n), dtype=np.int64)
        r_max_mat = np.empty((d, n), dtype=np.float64)
        l_min_mat = np.empty((d, n), dtype=np.float64)
        for j in range(d):
            col = arr[:, j]
            if np.unique(col).size < n:
                orders[j] = np.lexsort((rng.random(n), col))
            else:
                orders[j] = np.argsort(col, kind="mergesort")
            r_max_mat[j] = rankdata(col, method="max")
            l_min_mat[j] = n - rankdata(col, method="min") + 1.0
        result = np.asarray(
            pairwise_fn(orders, r_max_mat, l_min_mat, sim, method == "hybrid"),
            dtype=np.float64,
        )
        np.fill_diagonal(result, 1.0)
        return result

    for i in range(d):
        for j in range(i + 1, d):
            xi_ij = chatterjee_xi(arr[:, i], arr[:, j], seed=seed + i * 31 + j)
            xi_ji = chatterjee_xi(arr[:, j], arr[:, i], seed=seed + j * 31 + i)
            val = max(xi_ij, xi_ji)
            if method == "hybrid":
                val = max(float(sim[i, j]), val)
            sim[i, j] = val
            sim[j, i] = val
    np.fill_diagonal(sim, 1.0)
    return sim


class RedundancyPruner:
    """Cluster redundant features and keep one deterministic representative each.

    Parameters
    ----------
    method:
        ``"spearman"`` (fast, monotonic), ``"chatterjee"`` (non-monotonic), or
        ``"hybrid"`` (default: union of both).
    threshold:
        Similarity threshold in ``(0, 1]`` above which features share a cluster.
    linkage_method:
        Hierarchical linkage passed to ``scipy.cluster.hierarchy.linkage``.
        ``"average"`` or ``"complete"`` avoids single-linkage chaining.
    max_samples:
        Maximum evenly spaced rows used to compute the similarity matrix.
    seed:
        Random seed used solely for reproducible tie-breaking in ``chatterjee_xi``.
    """

    def __init__(
        self,
        *,
        method: RedundancyMethod = "hybrid",
        threshold: float = 0.85,
        linkage_method: str = "complete",
        max_samples: int = 4000,
        seed: int = 42,
    ) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self.method: RedundancyMethod = method
        self.threshold = float(threshold)
        self.linkage_method = linkage_method
        self.max_samples = int(max_samples)
        self.seed = int(seed)
        self.similarity_: np.ndarray | None = None
        self.report_: RedundancyReport | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        *,
        feature_names: Sequence[str] | None = None,
        priority_scores: dict[str, float] | None = None,
    ) -> RedundancyPruner:
        arr, names = _prepare_matrix(X, feature_names)
        n, d = arr.shape
        active_idx: list[int] = []
        dropped_constant: list[str] = []
        for j in range(d):
            col = arr[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0 or float(np.nanstd(finite)) == 0.0:
                dropped_constant.append(names[j])
            else:
                active_idx.append(j)

        if not active_idx:
            self.similarity_ = np.zeros((0, 0), dtype=np.float64)
            self.report_ = RedundancyReport(
                method=self.method,
                threshold=self.threshold,
                input_features=tuple(names),
                kept_features=(),
                dropped_features=(),
                clusters=(),
                dropped_constant=tuple(dropped_constant),
            )
            return self

        sub = arr[:, active_idx]
        active_names = [names[j] for j in active_idx]
        sim = redundancy_matrix(
            sub,
            method=self.method,
            max_samples=self.max_samples,
            seed=self.seed,
        )
        self.similarity_ = sim

        # Score each feature to pick the best representative per cluster.
        rep_scores = self._representative_scores(sub, active_names, y, priority_scores)

        m = len(active_names)
        if m == 1:
            labels = np.array([1], dtype=int)
        else:
            dist = np.clip(1.0 - sim, 0.0, 1.0)
            np.fill_diagonal(dist, 0.0)
            condensed = squareform(dist, checks=False)
            tree = linkage(condensed, method=self.linkage_method)
            labels = fcluster(tree, t=1.0 - self.threshold, criterion="distance")

        grouped: dict[int, list[int]] = {}
        for idx, cid in enumerate(labels):
            grouped.setdefault(int(cid), []).append(idx)

        clusters: list[FeatureCluster] = []
        kept: list[str] = []
        dropped: list[str] = []
        for new_id, members_idx in enumerate(
            sorted(grouped.values(), key=lambda g: g[0]), start=1
        ):
            member_names = tuple(active_names[k] for k in members_idx)
            # Pick highest priority/relevance score; tie-break by fewest NaNs, then order.
            best_local = max(
                members_idx,
                key=lambda k: (
                    rep_scores[active_names[k]],
                    int(np.isfinite(sub[:, k]).sum()),
                    -k,
                ),
            )
            rep_name = active_names[best_local]
            rest = tuple(active_names[k] for k in members_idx if k != best_local)
            min_sim = (
                1.0
                if len(members_idx) == 1
                else float(
                    min(
                        sim[a, b]
                        for pos, a in enumerate(members_idx)
                        for b in members_idx[pos + 1 :]
                    )
                )
            )
            clusters.append(
                FeatureCluster(
                    cluster_id=new_id,
                    representative=rep_name,
                    members=member_names,
                    dropped=rest,
                    min_similarity=round(min_sim, 4),
                )
            )
            kept.append(rep_name)
            dropped.extend(rest)

        self.report_ = RedundancyReport(
            method=self.method,
            threshold=self.threshold,
            input_features=tuple(names),
            kept_features=tuple(kept),
            dropped_features=tuple(dropped),
            clusters=tuple(clusters),
            dropped_constant=tuple(dropped_constant),
        )
        return self

    def _representative_scores(
        self,
        sub: np.ndarray,
        names: list[str],
        y: np.ndarray | None,
        priority_scores: dict[str, float] | None,
    ) -> dict[str, float]:
        if priority_scores is not None:
            return {name: float(priority_scores.get(name, 0.0)) for name in names}
        if y is None:
            return {name: 0.0 for name in names}
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        scores: dict[str, float] = {}
        for j, name in enumerate(names):
            col = sub[:, j]
            if self.method == "spearman":
                finite = np.isfinite(col) & np.isfinite(y_arr)
                if finite.sum() < 3:
                    scores[name] = 0.0
                else:
                    r_x = rankdata(col[finite])
                    r_y = rankdata(y_arr[finite])
                    c = np.corrcoef(r_x, r_y)[0, 1]
                    scores[name] = float(abs(c)) if np.isfinite(c) else 0.0
            else:
                xi = chatterjee_xi(col, y_arr, seed=self.seed + j)
                finite = np.isfinite(col) & np.isfinite(y_arr)
                sp = 0.0
                if finite.sum() >= 3 and self.method == "hybrid":
                    c = np.corrcoef(rankdata(col[finite]), rankdata(y_arr[finite]))[0, 1]
                    sp = float(abs(c)) if np.isfinite(c) else 0.0
                scores[name] = max(xi, sp)
        return scores

    def transform(
        self,
        X: np.ndarray,
        *,
        feature_names: Sequence[str] | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        if self.report_ is None:
            raise RuntimeError("RedundancyPruner must be fitted before transform().")
        arr, names = _prepare_matrix(X, feature_names)
        idx_by_name = {name: i for i, name in enumerate(names)}
        keep_idx = [idx_by_name[name] for name in self.report_.kept_features]
        return arr[:, keep_idx], list(self.report_.kept_features)
