"""Pure-NumPy GP kernels, input/output warping, and NSGA-II fallbacks."""

from __future__ import annotations

from kalibrium.hpo._base import *  # noqa: F403
from kalibrium.hpo.kernels_numba import (
    _crowding_distance_nb,
    _erfcx_pos_nb,
    _fit_power_lambda_nb,
    _log_ei_nb,
    _log_ndtr_nb,
    _non_dominated_ranks_nb,
    _norm_cdf_nb,
)

# ---------------------------------------------------------------------------
# Pure-NumPy / SciPy fallbacks (when force_numpy=True or Numba is unavailable)
# ---------------------------------------------------------------------------


def _matern52_train_kernel_np(
    X: FloatArray,
    ell: FloatArray,
    sf2: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    diff = (X[:, None, :] - X[None, :, :]) / ell[None, None, :]
    sq_dist = np.sum(diff * diff, axis=-1)
    r = np.sqrt(np.maximum(sq_dist, 1e-12))
    s5r = math.sqrt(5.0) * r
    exp_term = np.exp(-s5r)
    K = sf2 * (1.0 + s5r + (5.0 / 3.0) * sq_dist) * exp_term
    base_d = sf2 * (5.0 / 3.0) * (1.0 + s5r) * exp_term
    np.fill_diagonal(base_d, 0.0)
    dK_dlog_ell = base_d[None, :, :] * (diff.transpose(2, 0, 1) ** 2)
    return K, base_d, dK_dlog_ell


def _matern52_cross_np(
    X1: FloatArray,
    X2: FloatArray,
    ell: FloatArray,
    sf2: float,
) -> FloatArray:
    diff = (X1[:, None, :] - X2[None, :, :]) / ell[None, None, :]
    sq_dist = np.sum(diff * diff, axis=-1)
    r = np.sqrt(np.maximum(sq_dist, 1e-12))
    s5r = math.sqrt(5.0) * r
    return sf2 * (1.0 + s5r + (5.0 / 3.0) * sq_dist) * np.exp(-s5r)


def _norm_cdf_vec(z: FloatArray, *, force_numpy: bool = False) -> FloatArray:
    """Vectorised standard normal CDF without Python-object boxing."""
    arr = np.asarray(z, dtype=np.float64)
    if HAS_NUMBA and not force_numpy:
        return _norm_cdf_nb(arr.reshape(-1)).reshape(arr.shape)
    if _scipy_special is not None:
        return np.asarray(_scipy_special.ndtr(arr), dtype=np.float64)
    return np.array(
        [0.5 * math.erfc(-float(v) / _SQRT2) for v in arr.flat], dtype=np.float64
    ).reshape(arr.shape)


def _erfcx_pos(x: FloatArray, *, force_numpy: bool = False) -> FloatArray:
    """Scaled complementary error function ``exp(x^2) * erfc(x)`` for ``x >= 0``."""
    arr = np.asarray(x, dtype=np.float64)
    if HAS_NUMBA and not force_numpy:
        return _erfcx_pos_nb(arr.reshape(-1)).reshape(arr.shape)
    if _scipy_special is not None:
        return np.asarray(_scipy_special.erfcx(arr), dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    small = arr < 6.0
    if np.any(small):
        xs = arr[small]
        out[small] = np.exp(xs * xs) * np.array(
            [math.erfc(float(v)) for v in xs], dtype=np.float64
        )
    if np.any(~small):
        xl = arr[~small]
        cf = np.zeros_like(xl)
        for k in range(12, 0, -1):
            cf = (0.5 * k) / (xl + cf)
        out[~small] = (1.0 / _SQRT_PI) / (xl + cf)
    return out


def _log_ndtr_vec(z: FloatArray, *, force_numpy: bool = False) -> FloatArray:
    """Numerically stable ``log(Phi(z))`` matching LeanHEBO MACE tail behaviour."""
    arr = np.asarray(z, dtype=np.float64)
    if HAS_NUMBA and not force_numpy:
        return _log_ndtr_nb(arr.reshape(-1)).reshape(arr.shape)
    if _scipy_special is not None:
        return np.asarray(_scipy_special.log_ndtr(arr), dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    upper = arr > -2.0
    if np.any(upper):
        out[upper] = np.log(
            np.clip(_norm_cdf_vec(arr[upper], force_numpy=True), 1e-300, 1.0)
        )
    if np.any(~upper):
        zl = arr[~upper]
        erfcx_val = _erfcx_pos(-zl / _SQRT2, force_numpy=True)
        out[~upper] = -0.5 * zl * zl + np.log(np.clip(0.5 * erfcx_val, 1e-300, 1.0))
    return out


def _log_expected_improvement(
    normalized: FloatArray,
    stddev: FloatArray,
    *,
    force_numpy: bool = False,
) -> FloatArray:
    """Tail-safe ``log(sigma * (phi(z) + z * Phi(z)))`` with 3-term asymptotic tail."""
    norm_arr = np.asarray(normalized, dtype=np.float64)
    std_arr = np.asarray(stddev, dtype=np.float64)
    if HAS_NUMBA and not force_numpy:
        return _log_ei_nb(norm_arr.reshape(-1), std_arr.reshape(-1)).reshape(
            norm_arr.shape
        )

    out = np.empty_like(norm_arr, dtype=np.float64)
    upper = norm_arr > -1.0
    mid = (norm_arr <= -1.0) & (norm_arr > -25.0)
    tail = norm_arr <= -25.0

    if np.any(upper):
        u = norm_arr[upper]
        val = np.exp(-0.5 * u * u - _HALF_LOG_2PI) + u * _norm_cdf_vec(
            u, force_numpy=True
        )
        out[upper] = np.log(np.clip(val, 1e-300, None))
    if np.any(mid):
        zm = norm_arr[mid]
        mag = -zm
        log_erfcx = np.log(_erfcx_pos(mag / _SQRT2, force_numpy=True))
        log_ratio = np.minimum(np.log(mag) + log_erfcx + _HALF_LOG_PI_2, -1e-16)
        out[mid] = -0.5 * zm * zm - _HALF_LOG_2PI + np.log(-np.expm1(log_ratio))
    if np.any(tail):
        zt = norm_arr[tail]
        inv_z2 = 1.0 / (zt * zt)
        series = 1.0 - 3.0 * inv_z2 + 15.0 * inv_z2 * inv_z2
        out[tail] = -0.5 * zt * zt - _HALF_LOG_2PI - 2.0 * np.log(-zt) + np.log(series)

    return np.log(np.maximum(std_arr, 1e-12)) + out


# ---------------------------------------------------------------------------
# Output warping (Magnitude-preserving Box-Cox / Yeo-Johnson + light rank blend)
# ---------------------------------------------------------------------------


def _norm_ppf_scalar(p: float) -> float:
    """Acklam rational inverse standard normal CDF (max error < 1.15e-9)."""
    if p <= 0.0:
        return -8.5
    if p >= 1.0:
        return 8.5
    a = (
        -39.69683028665376,
        220.9460984245205,
        -275.9285104469687,
        138.357751867269,
        -30.66479806614716,
        2.506628277459239,
    )
    b = (
        -54.47609879822406,
        161.5858368580409,
        -155.6989798598866,
        66.80131188771972,
        -13.28068155288572,
    )
    c = (
        -0.007784894002430293,
        -0.3223964580411365,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    )
    d = (
        0.007784695709041462,
        0.3224671290700398,
        2.445134137142996,
        3.754408661907416,
    )
    p_low = 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        return num / den
    if p <= 1.0 - p_low:
        q = p - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        return num / den
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
    den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    return -(num / den)


def _box_cox_vec(x: FloatArray, lmbda: float) -> FloatArray:
    log_x = np.log(x)
    if abs(lmbda) < 1e-8:
        return log_x
    return np.expm1(lmbda * log_x) / lmbda


def _yeo_johnson_vec(x: FloatArray, lmbda: float) -> FloatArray:
    """Vectorised Yeo-Johnson transform equivalent to LeanHEBO's ``OutputTransform``."""
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0.0
    if np.any(pos):
        xp = x[pos]
        log_p = np.log1p(xp)
        out[pos] = log_p if abs(lmbda) < 1e-8 else np.expm1(lmbda * log_p) / lmbda
    if np.any(~pos):
        xm = -x[~pos]
        log_m = np.log1p(xm)
        tml = 2.0 - lmbda
        out[~pos] = -log_m if abs(tml) < 1e-8 else -np.expm1(tml * log_m) / tml
    return out


def _fit_power_lambda_and_transform(
    values: FloatArray,
    *,
    method: Literal["box-cox", "yeo-johnson"],
) -> tuple[FloatArray, bool]:
    """Fit MLE power transform via coarse grid + golden section with std >= 0.5 check."""
    n = len(values)
    is_bc = method == "box-cox"
    if is_bc and np.any(values <= 0.0):
        return values, False
    xform_fn = _box_cox_vec if is_bc else _yeo_johnson_vec

    if HAS_NUMBA:
        best_lam = float(
            _fit_power_lambda_nb(np.ascontiguousarray(values, dtype=np.float64), is_bc)
        )
    else:
        if is_bc:
            jac_sum = float(np.sum(np.log(values)))
        else:
            jac_sum = float(
                np.sum(np.where(values >= 0.0, 1.0, -1.0) * np.log1p(np.abs(values)))
            )

        def profile_ll(lam: float) -> float:
            z = xform_fn(values, lam)
            var_z = float(np.var(z))
            if var_z <= 1e-18 or not np.isfinite(var_z):
                return -float("inf")
            return -0.5 * n * math.log(var_z) + (lam - 1.0) * jac_sum

        grid = np.linspace(-2.0, 2.0, 33)
        scores = [profile_ll(float(g)) for g in grid]
        best_idx = int(np.argmax(scores))
        if not math.isfinite(scores[best_idx]):
            return values, False

        left = float(grid[max(0, best_idx - 1)])
        right = float(grid[min(len(grid) - 1, best_idx + 1)])
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        c = right - gr * (right - left)
        d_pt = left + gr * (right - left)
        fc = profile_ll(c)
        fd = profile_ll(d_pt)
        for _ in range(16):
            if right - left <= 1e-4:
                break
            if fc > fd:
                right = d_pt
                d_pt = c
                fd = fc
                c = right - gr * (right - left)
                fc = profile_ll(c)
            else:
                left = c
                c = d_pt
                fc = fd
                d_pt = left + gr * (right - left)
                fd = profile_ll(d_pt)
        best_lam = 0.5 * (left + right)

    warped = xform_fn(values, best_lam)
    if not np.all(np.isfinite(warped)):
        return values, False
    w_mean = float(np.mean(warped))
    w_std = float(np.std(warped))
    # Guard against collapsed transforms (LeanHEBO transforms/power.py minimum_transformed_std=0.5).
    if w_std <= 1e-12:
        return values, False
    # Compare IQR/MAD-normalized dispersion after standardization to detect rank-collapse.
    standardized = (warped - w_mean) / w_std
    q75, q25 = np.percentile(standardized, [75.0, 25.0])
    robust_spread = float(q75 - q25) / 1.3489795
    if not np.isfinite(robust_spread) or (w_std < 0.5 and robust_spread < 0.5):
        return standardized, False
    return standardized, float(np.std(standardized)) >= 0.5


def _fit_yeo_johnson(y: FloatArray) -> FloatArray:
    """Fit MLE power transform (Box-Cox when positive, else Yeo-Johnson) with variance floor."""
    std = float(np.std(y))
    if std <= 1e-12:
        return np.zeros_like(y)
    yn_pos = y / std
    if float(np.min(yn_pos)) > 0.0:
        z_bc, ok_bc = _fit_power_lambda_and_transform(yn_pos, method="box-cox")
        if ok_bc:
            return z_bc
    yn = (y - float(np.mean(y))) / std
    z_yj, ok_yj = _fit_power_lambda_and_transform(yn, method="yeo-johnson")
    if ok_yj:
        return z_yj
    return yn


def rank_gaussian_warp(
    y: FloatArray,
    *,
    winsor_upper_quantile: float = 0.95,
    blend_rank: float = 0.15,
    rank_blend: float | None = None,
) -> FloatArray:
    """Winsorise upper outliers and apply magnitude-preserving power + light rank warping.

    Purpose: Preserve true metric improvements while compressing heavy-tailed crash outliers.
    Logic: Winsorises above ``winsor_upper_quantile``, fits Box-Cox / Yeo-Johnson MLE with
    a ``std >= 0.5`` collapse guard, and applies light rank stabilisation (``0.0`` when
    excess kurtosis is moderate, otherwise ``blend_rank=0.15``).

    Args:
        y: Raw observed objective values (lower is better).
        winsor_upper_quantile: Upper quantile cap for crash-outlier winsorisation.
        blend_rank: Weight of rank-Gaussian component when heavy-tailed (default ``0.15``).
        rank_blend: Optional legacy alias for ``blend_rank``.

    Returns:
        Standardised warped targets with mean ~0 and unit variance.
    """
    arr = np.asarray(y, dtype=np.float64).reshape(-1)
    n = len(arr)
    if n <= 1:
        return np.zeros_like(arr)

    hi_cap = float(np.quantile(arr, winsor_upper_quantile))
    clipped = np.minimum(arr, hi_cap)
    if float(np.std(clipped)) <= 1e-12:
        clipped = arr
    c_std = float(np.std(clipped))
    if c_std <= 1e-12:
        return np.zeros_like(arr)

    z_power = (
        _fit_yeo_johnson(clipped)
        if n >= 6
        else (clipped - float(np.mean(clipped))) / c_std
    )

    explicit_blend = rank_blend is not None
    eff_blend = float(rank_blend) if explicit_blend else float(blend_rank)
    if not explicit_blend and eff_blend == 0.15 and n >= 4:
        # Preserve exact metric ratios when transformed targets have moderate tails.
        excess_kurtosis = float(np.mean(z_power**4)) - 3.0
        if abs(excess_kurtosis) <= 1.5:
            eff_blend = 0.0

    if eff_blend <= 0.0:
        w_std = float(np.std(z_power))
        return (z_power - float(np.mean(z_power))) / max(w_std, 1e-12)

    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    unique_vals, inv, counts = np.unique(arr, return_inverse=True, return_counts=True)
    if len(unique_vals) < n:
        rank_sum = np.bincount(inv, weights=ranks)
        ranks = (rank_sum / counts)[inv]
    u = (ranks + 0.5) / (n + 1.0)
    z_rank = np.array([_norm_ppf_scalar(float(p)) for p in u], dtype=np.float64)
    r_std = float(np.std(z_rank))
    if r_std > 1e-12:
        z_rank = (z_rank - float(np.mean(z_rank))) / r_std

    warped = eff_blend * z_rank + (1.0 - eff_blend) * z_power
    w_std = float(np.std(warped))
    return (warped - float(np.mean(warped))) / max(w_std, 1e-12)


def _kumaraswamy_forward(
    U: FloatArray,
    ka: FloatArray,
    kb: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Invertible CDF input warping ``1 - (1 - u'^a)^b`` matching HEBO Sec. 3.1."""
    U_eps = 0.005 + 0.99 * np.clip(U, 0.0, 1.0)
    p = np.power(U_eps, ka[None, :])
    q = np.maximum(1.0 - p, 1e-12)
    W = 1.0 - np.power(q, kb[None, :])
    return W, U_eps, p


def _median_1d_lengthscales(U: FloatArray, *, max_samples: int = 200) -> FloatArray:
    """Initialise ARD lengthscales from median pairwise 1D input distances."""
    n, d = U.shape
    if n < 2:
        return np.full(d, 0.35, dtype=np.float64)
    sub = U[:max_samples] if n > max_samples else U
    idx_i, idx_j = np.triu_indices(len(sub), k=1)
    ell0 = np.empty(d, dtype=np.float64)
    for j in range(d):
        med = float(np.median(np.abs(sub[idx_i, j] - sub[idx_j, j])))
        ell0[j] = max(med, 0.02) if np.isfinite(med) and med > 1e-6 else 0.35
    return np.clip(ell0, 0.03, 5.0)


# ---------------------------------------------------------------------------
# NSGA-II public/fallback helpers
# ---------------------------------------------------------------------------


def _fast_non_dominated_fronts(
    objs: FloatArray, *, force_numpy: bool = False
) -> list[list[int]]:
    """NSGA-II non-dominated sorting over an ``(n, m)`` minimisation matrix."""
    n = objs.shape[0]
    if n == 0:
        return [[]]
    if HAS_NUMBA and not force_numpy:
        ranks = _non_dominated_ranks_nb(np.ascontiguousarray(objs, dtype=np.float64))
        max_rank = int(np.max(ranks))
        fronts: list[list[int]] = [[] for _ in range(max_rank + 1)]
        for i in range(n):
            fronts[int(ranks[i])].append(i)
        return fronts

    # Vectorised dominance matrix: ``dom_mat[i, j]`` is True when row ``i``
    # strictly dominates row ``j``. ``dom_count[j]`` counts rows beating ``j``.
    dom_mat = np.all(objs[:, None, :] <= objs[None, :, :], axis=2) & np.any(
        objs[:, None, :] < objs[None, :, :], axis=2
    )
    dom_count = np.sum(dom_mat, axis=0).astype(np.int64)

    active = np.ones(n, dtype=np.bool_)
    current = np.flatnonzero(dom_count == 0)
    fronts: list[list[int]] = []
    while current.size:
        fronts.append([int(i) for i in current])
        active[current] = False
        # Peeling a front only relaxes the rows that front dominates.
        dom_count -= np.sum(dom_mat[current], axis=0).astype(np.int64)
        dom_count[~active] = -1
        current = np.flatnonzero(active & (dom_count == 0))
    if not fronts:
        # Pathological input (NaN scores): treat every row as rank zero.
        fronts.append(list(range(n)))
    return fronts


def _crowding_distance(
    objs: FloatArray, front: list[int], *, force_numpy: bool = False
) -> FloatArray:
    k = len(front)
    if k <= 2:
        return np.full(k, float("inf"), dtype=np.float64)
    if HAS_NUMBA and not force_numpy:
        return _crowding_distance_nb(
            np.ascontiguousarray(objs, dtype=np.float64),
            np.asarray(front, dtype=np.int64),
        )
    dist = np.zeros(k, dtype=np.float64)
    sub = objs[np.asarray(front, dtype=np.int64)]
    for m in range(sub.shape[1]):
        col = sub[:, m]
        order = np.argsort(col)
        sorted_col = col[order]
        dist[order[0]] = float("inf")
        dist[order[k - 1]] = float("inf")
        span = float(sorted_col[k - 1] - sorted_col[0])
        if span <= 1e-12:
            continue
        dist[order[1:-1]] += (sorted_col[2:] - sorted_col[:-2]) / span
    return dist


def _binary_tournament_np(
    ranks: IntArray,
    crowding: FloatArray,
    n_select: int,
    rng: np.random.Generator,
) -> IntArray:
    """Vectorised NumPy fallback for crowded binary tournament selection."""
    cand = rng.integers(0, len(ranks), size=(n_select, 2))
    a, b = cand[:, 0], cand[:, 1]
    a_wins = (ranks[a] < ranks[b]) | (
        (ranks[a] == ranks[b]) & (crowding[a] > crowding[b])
    )
    tie = (ranks[a] == ranks[b]) & (crowding[a] == crowding[b])
    tie_a = rng.random(size=n_select) < 0.5
    return np.where(a_wins | (tie & tie_a), a, b)


def _sbx_and_poly_mutate_np(
    pop: FloatArray,
    p1_idx: IntArray,
    p2_idx: IntArray,
    rng: np.random.Generator,
    *,
    eta_c: float = 15.0,
    eta_m: float = 20.0,
    p_cross: float = 0.9,
    p_mut: float | None = None,
) -> FloatArray:
    """Vectorised NumPy fallback for SBX crossover + bounded polynomial mutation."""
    n_pairs, d = len(p1_idx), pop.shape[1]
    if p_mut is None:
        p_mut = 1.0 / d
    pa = pop[p1_idx]
    pb = pop[p2_idx]
    x_low = np.minimum(pa, pb)
    x_high = np.maximum(pa, pb)
    diff = x_high - x_low
    safe_diff = np.maximum(diff, 1e-12)
    pair_gate = rng.random(size=(n_pairs, 1)) < p_cross
    dim_gate = rng.random(size=(n_pairs, d)) < 0.5
    crossed = pair_gate & dim_gate & (diff > 1e-12)

    r = rng.random(size=(n_pairs, d))
    exp_c = 1.0 / (eta_c + 1.0)
    beta1 = 1.0 + 2.0 * x_low / safe_diff
    alpha1 = 2.0 - np.power(beta1, -(eta_c + 1.0))
    bq1 = np.where(
        r <= 1.0 / alpha1,
        np.power(np.maximum(r * alpha1, 0.0), exp_c),
        np.power(1.0 / np.maximum(2.0 - r * alpha1, 1e-12), exp_c),
    )
    beta2 = 1.0 + 2.0 * (1.0 - x_high) / safe_diff
    alpha2 = 2.0 - np.power(beta2, -(eta_c + 1.0))
    bq2 = np.where(
        r <= 1.0 / alpha2,
        np.power(np.maximum(r * alpha2, 0.0), exp_c),
        np.power(1.0 / np.maximum(2.0 - r * alpha2, 1e-12), exp_c),
    )
    cand1 = np.clip(0.5 * (x_low + x_high - bq1 * diff), 0.0, 1.0)
    cand2 = np.clip(0.5 * (x_low + x_high + bq2 * diff), 0.0, 1.0)
    swap = rng.random(size=(n_pairs, d)) < 0.5
    c1 = np.where(crossed, np.where(swap, cand2, cand1), pa)
    c2 = np.where(crossed, np.where(swap, cand1, cand2), pb)
    children = np.vstack((c1, c2))

    # Bounded polynomial mutation
    mut_mask = rng.random(size=children.shape) < p_mut
    rm = rng.random(size=children.shape)
    exp_m = 1.0 / (eta_m + 1.0)
    xc = np.clip(children, 0.0, 1.0)
    val_lo = 2.0 * rm + (1.0 - 2.0 * rm) * np.power(1.0 - xc, eta_m + 1.0)
    delta_lo = np.power(np.maximum(val_lo, 0.0), exp_m) - 1.0
    val_hi = 2.0 * (1.0 - rm) + 2.0 * (rm - 0.5) * np.power(xc, eta_m + 1.0)
    delta_hi = 1.0 - np.power(np.maximum(val_hi, 0.0), exp_m)
    delta = np.where(rm <= 0.5, delta_lo, delta_hi)
    return np.where(mut_mask, np.clip(xc + delta, 0.0, 1.0), children)
