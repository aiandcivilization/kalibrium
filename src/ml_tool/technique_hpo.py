"""Numba-accelerated, pure-NumPy HEBO hyperparameter optimisation for ``ml-cli``.

Implements Heteroscedastic Evolutionary Bayesian Optimisation (HEBO; Cowen-Rivers et al.,
arXiv:2012.03826) incorporating improvements from ``huawei-noah/HEBO``,
``dimitrismoustakas/LeanHEBO``, and ``Ch-LZ/tidyhebo`` (arXiv:2607.10669) without PyTorch
or GPyTorch:

* Continuous/log/integer parameter normalisation into ``[0, 1]^d`` via :class:`ParameterSpace`,
  default-seeded maximin LHS initial design, and learnable per-axis Kumaraswamy input
  warping with exact analytic gradients.
* Magnitude-preserving Box-Cox / Yeo-Johnson + light rank-stabilised output warping
  (:func:`rank_gaussian_warp`) with crash-outlier winsorisation and variance-collapse guard.
* Anisotropic ARD Matérn-5/2 + learnable linear kernel Gaussian Process with median-distance
  lengthscale initialisation, warm-started multi-start Adam, and Numba ``@njit`` NLL,
  gradient, and Cholesky prediction kernels (automatic NumPy fallback when ``force_numpy=True``
  or Numba is absent).
* Deterministic-by-default three-objective MACE acquisition ``(LCB, -log_EI, -log_PI)`` with
  Srinivas GP-UCB adaptive ``kappa_t``, exact asymptotic ``log_EI`` tail, fused ``@njit``
  MACE kernel, and full ``@njit`` NSGA-II (non-dominated sorting, crowding distance, binary
  tournament, SBX crossover, bounded polynomial mutation) with a cumulative Pareto archive.
* Paired Common Random Numbers (CRN) LCB (:func:`paired_lcb_objective`) and K-fold
  seed-grouped Out-Of-Fold CV (:func:`seed_grouped_cv`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar, cast

import numpy as np
from numpy.typing import NDArray

ScaleKind = Literal["linear", "log", "int"]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
_F = TypeVar("_F", bound=Callable[..., Any])

try:
    from numba import njit as _numba_njit  # type: ignore[import-untyped]

    HAS_NUMBA = True
except ImportError:  # pragma: no cover - optional in slim lab venvs
    _numba_njit = None
    HAS_NUMBA = False

try:
    from scipy import special as _scipy_special  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional in slim lab venvs
    _scipy_special = None


def _njit_opt(fn: _F) -> _F:
    if _numba_njit is not None:
        return cast(_F, _numba_njit(cache=True, fastmath=False)(fn))
    return fn


# ---------------------------------------------------------------------------
# Numba-compiled mathematical & MACE acquisition primitives
# ---------------------------------------------------------------------------

_SQRT2 = math.sqrt(2.0)
_SQRT_PI = math.sqrt(math.pi)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_HALF_LOG_PI_2 = 0.5 * math.log(math.pi / 2.0)


@_njit_opt
def _erfcx_pos_scalar(x: float) -> float:
    """Compute ``exp(x^2) * erfc(x)`` stably for ``x >= 0``."""
    if x < 6.0:
        return math.exp(x * x) * math.erfc(x)
    cf = 0.0
    for k in range(12, 0, -1):
        cf = (0.5 * k) / (x + cf)
    return (1.0 / _SQRT_PI) / (x + cf)


@_njit_opt
def _log_ndtr_scalar(z: float) -> float:
    """Compute ``log(Phi(z))`` stably across all ``z``."""
    if z > -2.0:
        p = 0.5 * math.erfc(-z / _SQRT2)
        return math.log(p if p > 1e-300 else 1e-300)
    ex = _erfcx_pos_scalar(-z / _SQRT2)
    val = 0.5 * ex
    return -0.5 * z * z + math.log(val if val > 1e-300 else 1e-300)


@_njit_opt
def _log_ei_scalar(z: float, sigma: float) -> float:
    """Compute ``log(sigma * (phi(z) + z * Phi(z)))`` without tail cancellation.

    Purpose: Eliminate catastrophic cancellation in ``1 - ratio`` for negative ``z``.
    Logic: Uses direct ``phi(z) + z*Phi(z)`` for ``z > -1``, ``erfcx + expm1`` for
    ``-25 < z <= -1``, and a 3-term asymptotic expansion for ``z <= -25``.
    """
    log_sigma = math.log(sigma if sigma > 1e-12 else 1e-12)
    if z > -1.0:
        phi_z = math.exp(-0.5 * z * z - _HALF_LOG_2PI)
        cdf_z = 0.5 * math.erfc(-z / _SQRT2)
        val = phi_z + z * cdf_z
        return log_sigma + math.log(val if val > 1e-300 else 1e-300)
    if z > -25.0:
        mag = -z
        log_erfcx = math.log(_erfcx_pos_scalar(mag / _SQRT2))
        log_ratio = math.log(mag) + log_erfcx + _HALF_LOG_PI_2
        if log_ratio > -1e-16:
            log_ratio = -1e-16
        log_rem = math.log(-math.expm1(log_ratio))
        return log_sigma - 0.5 * z * z - _HALF_LOG_2PI + log_rem
    inv_z2 = 1.0 / (z * z)
    series = 1.0 - 3.0 * inv_z2 + 15.0 * inv_z2 * inv_z2
    return (
        log_sigma - 0.5 * z * z - _HALF_LOG_2PI - 2.0 * math.log(-z) + math.log(series)
    )


@_njit_opt
def _norm_cdf_nb(z: FloatArray) -> FloatArray:
    n = z.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = 0.5 * math.erfc(-z[i] / _SQRT2)
    return out


@_njit_opt
def _erfcx_pos_nb(x: FloatArray) -> FloatArray:
    n = x.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = _erfcx_pos_scalar(x[i])
    return out


@_njit_opt
def _log_ndtr_nb(z: FloatArray) -> FloatArray:
    n = z.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = _log_ndtr_scalar(z[i])
    return out


@_njit_opt
def _log_ei_nb(normalized: FloatArray, stddev: FloatArray) -> FloatArray:
    n = normalized.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = _log_ei_scalar(normalized[i], stddev[i])
    return out


@_njit_opt
def _mace_objectives_nb(
    mean: FloatArray,
    std: FloatArray,
    best_y: float,
    kappa: float,
    eps: float,
    noise_sd: float,
    lcb_noise: FloatArray,
    ei_noise: FloatArray,
    stochastic: bool,
) -> FloatArray:
    """Fused MACE acquisition kernel computing ``(LCB, -log_EI, -log_PI)``.

    Purpose: Eliminate ``np.frompyfunc`` boxing and intermediate array allocations.
    Logic: Evaluates LCB, exact tail-safe ``-log_EI``, and ``-log_PI`` in a single loop.
    """
    n = mean.shape[0]
    objs = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        m = mean[i]
        s = std[i] if std[i] > 1e-9 else 1e-9
        if stochastic:
            lcb_m = m + noise_sd * lcb_noise[i]
            ei_m = m + noise_sd * ei_noise[i]
        else:
            lcb_m = m
            ei_m = m
        lcb = lcb_m - kappa * s
        z = (best_y - eps - ei_m) / s
        objs[i, 0] = lcb
        objs[i, 1] = -_log_ei_scalar(z, s)
        objs[i, 2] = -_log_ndtr_scalar(z)
    return objs


# ---------------------------------------------------------------------------
# Numba-compiled GP kernel, NLL + analytic gradient, Adam fit, and prediction
# ---------------------------------------------------------------------------


@_njit_opt
def _matern52_train_kernel_nb(
    X: FloatArray,
    ell: FloatArray,
    sf2: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compiled ARD Matérn-5/2 covariance, base factor for dK/dw, and dK/d(log ell_j)."""
    n, d = X.shape
    sqrt5 = math.sqrt(5.0)
    five_thirds = 5.0 / 3.0
    K = np.empty((n, n), dtype=np.float64)
    base_d = np.empty((n, n), dtype=np.float64)
    dK_dlog_ell = np.empty((d, n, n), dtype=np.float64)

    for i in range(n):
        K[i, i] = sf2
        base_d[i, i] = 0.0
        for k in range(d):
            dK_dlog_ell[k, i, i] = 0.0
        for j in range(i + 1, n):
            sq = 0.0
            for k in range(d):
                dk = (X[i, k] - X[j, k]) / ell[k]
                sq += dk * dk
            r = math.sqrt(sq if sq > 1e-12 else 1e-12)
            s5r = sqrt5 * r
            e_term = math.exp(-s5r)
            k_val = sf2 * (1.0 + s5r + five_thirds * sq) * e_term
            b_val = sf2 * five_thirds * (1.0 + s5r) * e_term
            K[i, j] = k_val
            K[j, i] = k_val
            base_d[i, j] = b_val
            base_d[j, i] = b_val
            for k in range(d):
                dk = (X[i, k] - X[j, k]) / ell[k]
                g_val = b_val * (dk * dk)
                dK_dlog_ell[k, i, j] = g_val
                dK_dlog_ell[k, j, i] = g_val
    return K, base_d, dK_dlog_ell


@_njit_opt
def _matern52_cross_nb(
    X1: FloatArray,
    X2: FloatArray,
    ell: FloatArray,
    sf2: float,
) -> FloatArray:
    """Compiled cross-covariance between ``X1 (n1, d)`` and ``X2 (n2, d)``."""
    n1, d = X1.shape
    n2 = X2.shape[0]
    sqrt5 = math.sqrt(5.0)
    five_thirds = 5.0 / 3.0
    K = np.empty((n1, n2), dtype=np.float64)
    for i in range(n1):
        for j in range(n2):
            sq = 0.0
            for k in range(d):
                dk = (X1[i, k] - X2[j, k]) / ell[k]
                sq += dk * dk
            r = math.sqrt(sq if sq > 1e-12 else 1e-12)
            s5r = sqrt5 * r
            K[i, j] = sf2 * (1.0 + s5r + five_thirds * sq) * math.exp(-s5r)
    return K


@_njit_opt
def _gp_nll_and_grad_nb(
    U: FloatArray,
    yc: FloatArray,
    theta: FloatArray,
    use_kumaraswamy: bool,
) -> tuple[float, FloatArray]:
    """Compiled GP negative log-marginal likelihood and exact analytic gradient.

    Purpose: Eliminate Python/LAPACK dispatch overhead inside multi-start Adam GP fitting.
    Logic: Fuses Kumaraswamy input warping, ARD Matérn-5/2 + centered linear kernel
    assembly, inline Cholesky factorization, triangular solves, and chain-rule gradients.
    """
    n, d = U.shape
    n_params = 3 + 3 * d
    grad = np.zeros(n_params, dtype=np.float64)

    log_sf2 = theta[0]
    log_sn2 = theta[1]
    log_slin2 = theta[2]
    sf2 = math.exp(log_sf2)
    sn2 = math.exp(log_sn2)
    slin2 = math.exp(log_slin2)

    ell = np.empty(d, dtype=np.float64)
    ka = np.empty(d, dtype=np.float64)
    kb = np.empty(d, dtype=np.float64)
    for k in range(d):
        ell[k] = math.exp(theta[3 + k])
        if use_kumaraswamy:
            ka[k] = math.exp(theta[3 + d + k])
            kb[k] = math.exp(theta[3 + 2 * d + k])
        else:
            ka[k] = 1.0
            kb[k] = 1.0

    W_in = np.empty((n, d), dtype=np.float64)
    dw_dlog_a = np.zeros((n, d), dtype=np.float64)
    dw_dlog_b = np.zeros((n, d), dtype=np.float64)
    if use_kumaraswamy:
        for i in range(n):
            for k in range(d):
                u_clip = U[i, k]
                if u_clip < 0.0:
                    u_clip = 0.0
                elif u_clip > 1.0:
                    u_clip = 1.0
                u_eps = 0.005 + 0.99 * u_clip
                log_u = math.log(u_eps)
                p_ik = math.exp(ka[k] * log_u)
                q_ik = 1.0 - p_ik
                if q_ik < 1e-12:
                    q_ik = 1e-12
                log_q = math.log(q_ik)
                q_kb = math.exp(kb[k] * log_q)
                W_in[i, k] = 1.0 - q_kb
                dw_dlog_a[i, k] = ka[k] * kb[k] * (q_kb / q_ik) * p_ik * log_u
                dw_dlog_b[i, k] = -kb[k] * q_kb * log_q
    else:
        for i in range(n):
            for k in range(d):
                W_in[i, k] = U[i, k]

    sqrt5 = math.sqrt(5.0)
    five_thirds = 5.0 / 3.0
    K = np.empty((n, n), dtype=np.float64)
    K_f = np.empty((n, n), dtype=np.float64)
    K_lin = np.empty((n, n), dtype=np.float64)
    base_d = np.empty((n, n), dtype=np.float64)

    for i in range(n):
        lin_ii = 0.0
        for k in range(d):
            wc = W_in[i, k] - 0.5
            lin_ii += wc * wc
        kl_ii = slin2 * lin_ii
        K_f[i, i] = sf2
        K_lin[i, i] = kl_ii
        K[i, i] = sf2 + kl_ii + sn2 + 1e-6
        base_d[i, i] = 0.0
        for j in range(i + 1, n):
            lin_ij = 0.0
            sq = 0.0
            for k in range(d):
                lin_ij += (W_in[i, k] - 0.5) * (W_in[j, k] - 0.5)
                dk = (W_in[i, k] - W_in[j, k]) / ell[k]
                sq += dk * dk
            r = math.sqrt(sq if sq > 1e-12 else 1e-12)
            s5r = sqrt5 * r
            e_term = math.exp(-s5r)
            k_val = sf2 * (1.0 + s5r + five_thirds * sq) * e_term
            b_val = sf2 * five_thirds * (1.0 + s5r) * e_term
            kl_ij = slin2 * lin_ij
            K_f[i, j] = k_val
            K_f[j, i] = k_val
            K_lin[i, j] = kl_ij
            K_lin[j, i] = kl_ij
            K[i, j] = k_val + kl_ij
            K[j, i] = k_val + kl_ij
            base_d[i, j] = b_val
            base_d[j, i] = b_val

    # Inline Cholesky factorization K = L @ L.T
    L = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i):
            s = K[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            L[i, j] = s / L[j, j]
        s = K[i, i]
        for k in range(i):
            s -= L[i, k] * L[i, k]
        if s <= 1e-15 or not math.isfinite(s):
            return 1e9, grad
        L[i, i] = math.sqrt(s)

    # Forward solve L @ z = yc
    z = np.empty(n, dtype=np.float64)
    log_det_half = 0.0
    for i in range(n):
        s = yc[i]
        for j in range(i):
            s -= L[i, j] * z[j]
        z[i] = s / L[i, i]
        log_det_half += math.log(L[i, i])

    # Backward solve L.T @ alpha = z
    alpha = np.empty(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        s = z[i]
        for j in range(i + 1, n):
            s -= L[j, i] * alpha[j]
        alpha[i] = s / L[i, i]

    # Lower triangular inverse inv_L = L^{-1}
    inv_L = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        inv_L[j, j] = 1.0 / L[j, j]
        for i in range(j + 1, n):
            s = 0.0
            for k in range(j, i):
                s -= L[i, k] * inv_L[k, j]
            inv_L[i, j] = s / L[i, i]

    quad = 0.0
    for i in range(n):
        quad += yc[i] * alpha[i]
    nll = 0.5 * quad + log_det_half + n * _HALF_LOG_2PI

    prior_pen = (
        0.05 * (log_sf2 * log_sf2)
        + 0.15 * ((log_sn2 + 4.0) * (log_sn2 + 4.0))
        + 0.10 * ((log_slin2 + 3.5) * (log_slin2 + 3.5))
    )
    for k in range(d):
        le = theta[3 + k] + 1.0
        prior_pen += 0.15 * (le * le)
        if use_kumaraswamy:
            lka = theta[3 + d + k]
            lkb = theta[3 + 2 * d + k]
            prior_pen += 4.0 * (lka * lka + lkb * lkb)

    # W_mat = outer(alpha, alpha) - inv_L.T @ inv_L
    W_mat = np.empty((n, n), dtype=np.float64)
    grad_sf2 = 0.0
    grad_sn2 = 0.0
    grad_slin2 = 0.0
    for i in range(n):
        for j in range(i, n):
            k_inv_ij = 0.0
            for k in range(j, n):
                k_inv_ij += inv_L[k, i] * inv_L[k, j]
            w_ij = alpha[i] * alpha[j] - k_inv_ij
            W_mat[i, j] = w_ij
            W_mat[j, i] = w_ij
            if i == j:
                grad_sf2 += w_ij * K_f[i, i]
                grad_sn2 += w_ij
                grad_slin2 += w_ij * K_lin[i, i]
            else:
                grad_sf2 += 2.0 * w_ij * K_f[i, j]
                grad_slin2 += 2.0 * w_ij * K_lin[i, j]

    grad[0] = -0.5 * grad_sf2 + 0.1 * log_sf2
    grad[1] = -0.5 * sn2 * grad_sn2 + 0.30 * (log_sn2 + 4.0)
    grad[2] = -0.5 * grad_slin2 + 0.20 * (log_slin2 + 3.5)

    for k in range(d):
        inv_ell2 = 1.0 / (ell[k] * ell[k])
        acc_ell = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                dw = W_in[i, k] - W_in[j, k]
                acc_ell += 2.0 * W_mat[i, j] * base_d[i, j] * (dw * dw) * inv_ell2
        grad[3 + k] = -0.5 * acc_ell + 0.30 * (theta[3 + k] + 1.0)

    if use_kumaraswamy:
        for k in range(d):
            inv_ell2 = 1.0 / (ell[k] * ell[k])
            g_ka = 0.0
            g_kb = 0.0
            for i in range(n):
                d_nll_wik = 0.0
                w_ik = W_in[i, k]
                for j in range(n):
                    wb_ij = W_mat[i, j] * base_d[i, j]
                    d_nll_wik += wb_ij * (w_ik - W_in[j, k]) * inv_ell2
                    d_nll_wik -= slin2 * W_mat[i, j] * (W_in[j, k] - 0.5)
                g_ka += d_nll_wik * dw_dlog_a[i, k]
                g_kb += d_nll_wik * dw_dlog_b[i, k]
            grad[3 + d + k] = g_ka + 8.0 * theta[3 + d + k]
            grad[3 + 2 * d + k] = g_kb + 8.0 * theta[3 + 2 * d + k]

    return nll + prior_pen, grad


@_njit_opt
def _fit_gp_adam_nb(
    U: FloatArray,
    yc: FloatArray,
    starts: FloatArray,
    n_steps: int,
    lr: float,
    use_kumaraswamy: bool,
) -> tuple[FloatArray, float]:
    """Run multi-start bounded Adam over ``_gp_nll_and_grad_nb`` in compiled code."""
    d = U.shape[1]
    n_starts, n_params = starts.shape
    best_loss = 1e30
    best_theta = starts[0].copy()

    log_sf2_lo = math.log(0.05)
    log_sf2_hi = math.log(10.0)
    log_sn2_lo = math.log(1e-4)
    log_sn2_hi = math.log(1.0)
    log_slin2_lo = math.log(1e-5)
    log_slin2_hi = math.log(0.25)
    log_ell_lo = math.log(0.04)
    log_ell_hi = math.log(1.5)
    log_k_lo = math.log(0.25)
    log_k_hi = math.log(4.0)

    for s_idx in range(n_starts):
        theta = starts[s_idx].copy()
        m = np.zeros(n_params, dtype=np.float64)
        v = np.zeros(n_params, dtype=np.float64)
        b1_pow = 1.0
        b2_pow = 1.0
        for _ in range(n_steps):
            loss, raw_grad = _gp_nll_and_grad_nb(U, yc, theta, use_kumaraswamy)
            if loss < best_loss:
                best_loss = loss
                for p in range(n_params):
                    best_theta[p] = theta[p]
            b1_pow *= 0.9
            b2_pow *= 0.999
            inv_b1 = 1.0 / (1.0 - b1_pow)
            inv_b2 = 1.0 / (1.0 - b2_pow)
            for p in range(n_params):
                g = raw_grad[p]
                if g > 10.0:
                    g = 10.0
                elif g < -10.0:
                    g = -10.0
                m[p] = 0.9 * m[p] + 0.1 * g
                v[p] = 0.999 * v[p] + 0.001 * (g * g)
                m_hat = m[p] * inv_b1
                v_hat = v[p] * inv_b2
                theta[p] -= lr * m_hat / (math.sqrt(v_hat) + 1e-8)

            if theta[0] < log_sf2_lo:
                theta[0] = log_sf2_lo
            elif theta[0] > log_sf2_hi:
                theta[0] = log_sf2_hi
            if theta[1] < log_sn2_lo:
                theta[1] = log_sn2_lo
            elif theta[1] > log_sn2_hi:
                theta[1] = log_sn2_hi
            if theta[2] < log_slin2_lo:
                theta[2] = log_slin2_lo
            elif theta[2] > log_slin2_hi:
                theta[2] = log_slin2_hi
            for k in range(d):
                idx_ell = 3 + k
                if theta[idx_ell] < log_ell_lo:
                    theta[idx_ell] = log_ell_lo
                elif theta[idx_ell] > log_ell_hi:
                    theta[idx_ell] = log_ell_hi
            if use_kumaraswamy:
                for p in range(3 + d, n_params):
                    if theta[p] < log_k_lo:
                        theta[p] = log_k_lo
                    elif theta[p] > log_k_hi:
                        theta[p] = log_k_hi

        final_loss, _ = _gp_nll_and_grad_nb(U, yc, theta, use_kumaraswamy)
        if final_loss < best_loss:
            best_loss = final_loss
            for p in range(n_params):
                best_theta[p] = theta[p]
    return best_theta, best_loss


@_njit_opt
def _gp_predict_nb(
    U_q: FloatArray,
    W_train: FloatArray,
    L: FloatArray,
    alpha: FloatArray,
    ell: FloatArray,
    ka: FloatArray,
    kb: FloatArray,
    mean_y: float,
    sf2: float,
    slin2: float,
    use_kumaraswamy: bool,
) -> tuple[FloatArray, FloatArray]:
    """Compiled GP posterior mean and standard deviation with Kumaraswamy + linear kernel."""
    nq, d = U_q.shape
    nt = W_train.shape[0]
    sqrt5 = math.sqrt(5.0)
    five_thirds = 5.0 / 3.0

    mean_out = np.empty(nq, dtype=np.float64)
    std_out = np.empty(nq, dtype=np.float64)
    w_q = np.empty(d, dtype=np.float64)
    k_xs = np.empty(nt, dtype=np.float64)
    v = np.empty(nt, dtype=np.float64)

    for i in range(nq):
        lin_qq = 0.0
        for k in range(d):
            if use_kumaraswamy:
                u_c = U_q[i, k]
                if u_c < 0.0:
                    u_c = 0.0
                elif u_c > 1.0:
                    u_c = 1.0
                u_eps = 0.005 + 0.99 * u_c
                p_ik = math.exp(ka[k] * math.log(u_eps))
                q_ik = 1.0 - p_ik
                if q_ik < 1e-12:
                    q_ik = 1e-12
                wk = 1.0 - math.exp(kb[k] * math.log(q_ik))
            else:
                wk = U_q[i, k]
            w_q[k] = wk
            wc = wk - 0.5
            lin_qq += wc * wc

        mu_i = mean_y
        for j in range(nt):
            sq = 0.0
            lin_ij = 0.0
            for k in range(d):
                dk = (w_q[k] - W_train[j, k]) / ell[k]
                sq += dk * dk
                lin_ij += (w_q[k] - 0.5) * (W_train[j, k] - 0.5)
            r = math.sqrt(sq if sq > 1e-12 else 1e-12)
            s5r = sqrt5 * r
            k_val = (
                sf2 * (1.0 + s5r + five_thirds * sq) * math.exp(-s5r) + slin2 * lin_ij
            )
            k_xs[j] = k_val
            mu_i += k_val * alpha[j]
        mean_out[i] = mu_i

        # Forward solve L @ v = k_xs
        v_norm2 = 0.0
        for j in range(nt):
            s = k_xs[j]
            for m in range(j):
                s -= L[j, m] * v[m]
            vj = s / L[j, j]
            v[j] = vj
            v_norm2 += vj * vj

        var_i = sf2 + slin2 * lin_qq - v_norm2
        if var_i < 1e-8:
            var_i = 1e-8
        std_out[i] = math.sqrt(var_i)

    return mean_out, std_out


# ---------------------------------------------------------------------------
# Numba-compiled NSGA-II non-dominated sorting, crowding, selection & operators
# ---------------------------------------------------------------------------


@_njit_opt
def _pairwise_dominates_nb(objs: FloatArray) -> tuple[NDArray[np.bool_], IntArray]:
    """Compiled O(N^2 M) Pareto dominance matrix and domination counts for NSGA-II."""
    n, m = objs.shape
    dom = np.zeros((n, n), dtype=np.bool_)
    beaten_count = np.zeros(n, dtype=np.int64)
    for i in range(n):
        for j in range(i + 1, n):
            i_le_j = True
            i_lt_j = False
            j_le_i = True
            j_lt_i = False
            for k in range(m):
                a = objs[i, k]
                b = objs[j, k]
                if a > b:
                    i_le_j = False
                elif a < b:
                    i_lt_j = True
                if b > a:
                    j_le_i = False
                elif b < a:
                    j_lt_i = True
            if i_le_j and i_lt_j:
                dom[i, j] = True
                beaten_count[j] += 1
            elif j_le_i and j_lt_i:
                dom[j, i] = True
                beaten_count[i] += 1
    return dom, beaten_count


@_njit_opt
def _non_dominated_ranks_nb(objs: FloatArray, stop_after: int = -1) -> IntArray:
    """Assign zero-based NSGA-II Pareto front ranks without an O(N^2) adjacency matrix."""
    n, m = objs.shape
    ranks = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return ranks
    active = np.empty(n, dtype=np.int64)
    for i in range(n):
        active[i] = i
    n_active = n
    rank = 0
    ranked_count = 0
    target = n if stop_after < 0 or stop_after > n else stop_after

    while n_active > 0:
        is_nd = np.ones(n_active, dtype=np.bool_)
        for a in range(n_active):
            if not is_nd[a]:
                continue
            ia = active[a]
            for b in range(a + 1, n_active):
                if not is_nd[b]:
                    continue
                ib = active[b]
                a_le_b = True
                a_lt_b = False
                b_le_a = True
                b_lt_a = False
                for k in range(m):
                    va = objs[ia, k]
                    vb = objs[ib, k]
                    if va > vb:
                        a_le_b = False
                    elif va < vb:
                        a_lt_b = True
                    if vb > va:
                        b_le_a = False
                    elif vb < va:
                        b_lt_a = True
                if a_le_b and a_lt_b:
                    is_nd[b] = False
                elif b_le_a and b_lt_a:
                    is_nd[a] = False
                    break

        next_active_len = 0
        for a in range(n_active):
            ia = active[a]
            if is_nd[a]:
                ranks[ia] = rank
                ranked_count += 1
            else:
                active[next_active_len] = ia
                next_active_len += 1
        n_active = next_active_len
        rank += 1
        if ranked_count >= target:
            for a in range(n_active):
                ranks[active[a]] = rank
            break
    return ranks


@_njit_opt
def _pareto_front_mask_nb(objs: FloatArray) -> NDArray[np.bool_]:
    """Identify rank-zero non-dominated rows in ``O(N^2 M)`` without rank peeling."""
    n, m = objs.shape
    non_dom = np.ones(n, dtype=np.bool_)
    for i in range(n):
        if not non_dom[i]:
            continue
        for j in range(i + 1, n):
            if not non_dom[j]:
                continue
            i_le_j = True
            i_lt_j = False
            j_le_i = True
            j_lt_i = False
            for k in range(m):
                a = objs[i, k]
                b = objs[j, k]
                if a > b:
                    i_le_j = False
                elif a < b:
                    i_lt_j = True
                if b > a:
                    j_le_i = False
                elif b < a:
                    j_lt_i = True
            if i_le_j and i_lt_j:
                non_dom[j] = False
            elif j_le_i and j_lt_i:
                non_dom[i] = False
                break
    return non_dom


@_njit_opt
def _crowding_distance_nb(objs: FloatArray, front: IntArray) -> FloatArray:
    """Compute NSGA-II crowding distances for one Pareto front."""
    k = front.shape[0]
    m_obj = objs.shape[1]
    if k <= 2:
        return np.full(k, np.inf, dtype=np.float64)
    dist = np.zeros(k, dtype=np.float64)
    vals = np.empty(k, dtype=np.float64)
    for col in range(m_obj):
        for i in range(k):
            vals[i] = objs[front[i], col]
        order = np.argsort(vals)
        dist[order[0]] = np.inf
        dist[order[k - 1]] = np.inf
        span = vals[order[k - 1]] - vals[order[0]]
        if span <= 1e-12:
            continue
        inv_span = 1.0 / span
        for pos in range(1, k - 1):
            dist[order[pos]] += (vals[order[pos + 1]] - vals[order[pos - 1]]) * inv_span
    return dist


@_njit_opt
def _nsga2_select_nb(
    objs: FloatArray,
    n_select: int,
) -> tuple[IntArray, IntArray, FloatArray]:
    """Select ``n_select`` NSGA-II survivors and return ``(indices, ranks, crowding)``."""
    n = objs.shape[0]
    take = n_select if n_select < n else n
    selected = np.empty(take, dtype=np.int64)
    surv_ranks = np.empty(take, dtype=np.int64)
    surv_crowd = np.empty(take, dtype=np.float64)
    if take == 0:
        return selected, surv_ranks, surv_crowd

    ranks = _non_dominated_ranks_nb(objs, take)
    max_rank = 0
    for i in range(n):
        if ranks[i] > max_rank:
            max_rank = ranks[i]

    front_buf = np.empty(n, dtype=np.int64)
    count = 0
    for r in range(max_rank + 1):
        f_len = 0
        for i in range(n):
            if ranks[i] == r:
                front_buf[f_len] = i
                f_len += 1
        if f_len == 0:
            continue
        front = front_buf[:f_len]
        cd = _crowding_distance_nb(objs, front)
        if count + f_len <= take:
            for j in range(f_len):
                selected[count] = front[j]
                surv_ranks[count] = r
                surv_crowd[count] = cd[j]
                count += 1
            if count == take:
                break
        else:
            need = take - count
            order = np.argsort(cd)
            for j in range(need):
                pos = order[f_len - 1 - j]
                selected[count] = front[pos]
                surv_ranks[count] = r
                surv_crowd[count] = cd[pos]
                count += 1
            break
    return selected, surv_ranks, surv_crowd


@_njit_opt
def _binary_tournament_nb(
    ranks: IntArray,
    crowding: FloatArray,
    n_select: int,
    rand_idx: IntArray,
    rand_tie: FloatArray,
) -> IntArray:
    """Select ``n_select`` parent indices via crowded binary tournament."""
    winners = np.empty(n_select, dtype=np.int64)
    for i in range(n_select):
        a = rand_idx[i, 0]
        b = rand_idx[i, 1]
        ra = ranks[a]
        rb = ranks[b]
        if ra < rb:
            winners[i] = a
        elif rb < ra:
            winners[i] = b
        else:
            ca = crowding[a]
            cb = crowding[b]
            if ca > cb:
                winners[i] = a
            elif cb > ca:
                winners[i] = b
            else:
                winners[i] = a if rand_tie[i] < 0.5 else b
    return winners


@_njit_opt
def _sbx_and_poly_mutate_nb(
    pop: FloatArray,
    p1_idx: IntArray,
    p2_idx: IntArray,
    u_cross: FloatArray,
    u_dim: FloatArray,
    u_sbx: FloatArray,
    u_swap: FloatArray,
    u_mut_mask: FloatArray,
    u_mut_val: FloatArray,
    eta_c: float,
    eta_m: float,
    p_cross: float,
    p_mut: float,
) -> FloatArray:
    """Apply Simulated Binary Crossover (SBX) and bounded Polynomial Mutation."""
    n_pairs = p1_idx.shape[0]
    d = pop.shape[1]
    n_children = 2 * n_pairs
    children = np.empty((n_children, d), dtype=np.float64)
    exp_c = 1.0 / (eta_c + 1.0)
    exp_m = 1.0 / (eta_m + 1.0)

    for p in range(n_pairs):
        ia = p1_idx[p]
        ib = p2_idx[p]
        do_cross = u_cross[p] < p_cross
        for j in range(d):
            c1 = pop[ia, j]
            c2 = pop[ib, j]
            if do_cross and u_dim[p, j] < 0.5:
                diff = abs(c1 - c2)
                if diff > 1e-12:
                    y1 = c1 if c1 < c2 else c2
                    y2 = c2 if c1 < c2 else c1
                    r = u_sbx[p, j]

                    beta1 = 1.0 + 2.0 * y1 / diff
                    alpha1 = 2.0 - beta1 ** (-(eta_c + 1.0))
                    if r <= 1.0 / alpha1:
                        bq1 = (r * alpha1) ** exp_c
                    else:
                        bq1 = (1.0 / (2.0 - r * alpha1)) ** exp_c

                    beta2 = 1.0 + 2.0 * (1.0 - y2) / diff
                    alpha2 = 2.0 - beta2 ** (-(eta_c + 1.0))
                    if r <= 1.0 / alpha2:
                        bq2 = (r * alpha2) ** exp_c
                    else:
                        bq2 = (1.0 / (2.0 - r * alpha2)) ** exp_c

                    v1 = 0.5 * (y1 + y2 - bq1 * diff)
                    v2 = 0.5 * (y1 + y2 + bq2 * diff)
                    if v1 < 0.0:
                        v1 = 0.0
                    elif v1 > 1.0:
                        v1 = 1.0
                    if v2 < 0.0:
                        v2 = 0.0
                    elif v2 > 1.0:
                        v2 = 1.0
                    if u_swap[p, j] < 0.5:
                        c1 = v2
                        c2 = v1
                    else:
                        c1 = v1
                        c2 = v2
            children[2 * p, j] = c1
            children[2 * p + 1, j] = c2

    for i in range(n_children):
        for j in range(d):
            if u_mut_mask[i, j] < p_mut:
                x = children[i, j]
                if x < 0.0:
                    x = 0.0
                elif x > 1.0:
                    x = 1.0
                r = u_mut_val[i, j]
                if r <= 0.5:
                    val = 2.0 * r + (1.0 - 2.0 * r) * ((1.0 - x) ** (eta_m + 1.0))
                    delta_q = ((val if val > 0.0 else 0.0) ** exp_m) - 1.0
                else:
                    val = 2.0 * (1.0 - r) + 2.0 * (r - 0.5) * (x ** (eta_m + 1.0))
                    delta_q = 1.0 - ((val if val > 0.0 else 0.0) ** exp_m)
                nx = x + delta_q
                if nx < 0.0:
                    nx = 0.0
                elif nx > 1.0:
                    nx = 1.0
                children[i, j] = nx

    return children


@_njit_opt
def _novel_mask_nb(
    cands: FloatArray, ref: FloatArray, min_dist: float
) -> NDArray[np.bool_]:
    """Return True for rows whose L_inf distance to every reference row >= ``min_dist``."""
    nc, d = cands.shape
    nr = ref.shape[0]
    keep = np.ones(nc, dtype=np.bool_)
    if nr == 0 or min_dist <= 0.0:
        return keep
    for i in range(nc):
        for j in range(nr):
            linf = 0.0
            for k in range(d):
                ad = abs(cands[i, k] - ref[j, k])
                if ad > linf:
                    linf = ad
            if linf < min_dist:
                keep[i] = False
                break
    return keep


@_njit_opt
def _merge_archive_nb(
    arch_X: FloatArray,
    arch_objs: FloatArray,
    arch_len: int,
    cand_X: FloatArray,
    cand_objs: FloatArray,
    obs_ref: FloatArray,
    min_dist: float,
) -> int:
    """Update preallocated cumulative novel Pareto archive in place."""
    max_arch, d = arch_X.shape
    nc = cand_X.shape[0]
    if nc == 0:
        return arch_len
    novel = _novel_mask_nb(cand_X, obs_ref, min_dist)
    n_nov = 0
    for i in range(nc):
        if novel[i]:
            n_nov += 1
    if n_nov == 0:
        return arch_len

    nov_X = np.empty((n_nov, d), dtype=np.float64)
    nov_objs = np.empty((n_nov, 3), dtype=np.float64)
    pos = 0
    for i in range(nc):
        if novel[i]:
            for k in range(d):
                nov_X[pos, k] = cand_X[i, k]
            nov_objs[pos, 0] = cand_objs[i, 0]
            nov_objs[pos, 1] = cand_objs[i, 1]
            nov_objs[pos, 2] = cand_objs[i, 2]
            pos += 1

    f_nov = _pareto_front_mask_nb(nov_objs)
    n_f = 0
    for i in range(n_nov):
        if f_nov[i]:
            n_f += 1

    total = arch_len + n_f
    merged_X = np.empty((total, d), dtype=np.float64)
    merged_objs = np.empty((total, 3), dtype=np.float64)
    for i in range(arch_len):
        for k in range(d):
            merged_X[i, k] = arch_X[i, k]
        merged_objs[i, 0] = arch_objs[i, 0]
        merged_objs[i, 1] = arch_objs[i, 1]
        merged_objs[i, 2] = arch_objs[i, 2]
    idx = arch_len
    for i in range(n_nov):
        if f_nov[i]:
            for k in range(d):
                merged_X[idx, k] = nov_X[i, k]
            merged_objs[idx, 0] = nov_objs[i, 0]
            merged_objs[idx, 1] = nov_objs[i, 1]
            merged_objs[idx, 2] = nov_objs[i, 2]
            idx += 1

    f_m = _pareto_front_mask_nb(merged_objs)
    keep_cnt = 0
    for i in range(total):
        if f_m[i]:
            keep_cnt += 1

    if keep_cnt <= max_arch:
        out_i = 0
        for i in range(total):
            if f_m[i]:
                for k in range(d):
                    arch_X[out_i, k] = merged_X[i, k]
                arch_objs[out_i, 0] = merged_objs[i, 0]
                arch_objs[out_i, 1] = merged_objs[i, 1]
                arch_objs[out_i, 2] = merged_objs[i, 2]
                out_i += 1
        return keep_cnt

    front_idx = np.empty(keep_cnt, dtype=np.int64)
    out_i = 0
    for i in range(total):
        if f_m[i]:
            front_idx[out_i] = i
            out_i += 1
    cd = _crowding_distance_nb(merged_objs, front_idx)
    order = np.argsort(cd)
    for j in range(max_arch):
        src = front_idx[order[keep_cnt - 1 - j]]
        for k in range(d):
            arch_X[j, k] = merged_X[src, k]
        arch_objs[j, 0] = merged_objs[src, 0]
        arch_objs[j, 1] = merged_objs[src, 1]
        arch_objs[j, 2] = merged_objs[src, 2]
    return max_arch


@_njit_opt
def _evolve_mace_nb(
    init_pop: FloatArray,
    obs_ref: FloatArray,
    W_train: FloatArray,
    L: FloatArray,
    alpha: FloatArray,
    ell: FloatArray,
    ka: FloatArray,
    kb: FloatArray,
    mean_y: float,
    sf2: float,
    slin2: float,
    use_kumaraswamy: bool,
    best_y: float,
    kappa: float,
    eps: float,
    noise_sd: float,
    stochastic: bool,
    min_dist: float,
    n_generations: int,
    r_idx_all: IntArray,
    r_tie_all: FloatArray,
    u_cross_all: FloatArray,
    u_dim_all: FloatArray,
    u_sbx_all: FloatArray,
    u_swap_all: FloatArray,
    u_mut_mask_all: FloatArray,
    u_mut_val_all: FloatArray,
    lcb_noise_init: FloatArray,
    ei_noise_init: FloatArray,
    lcb_noise_gen: FloatArray,
    ei_noise_gen: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Compiled end-to-end NSGA-II MACE evolution with cumulative Pareto archive."""
    pool_size, d = init_pop.shape
    n_pairs = r_idx_all.shape[2]
    n_children = 2 * n_pairs
    p_mut = 1.0 / d

    pop = init_pop.copy()
    pop_mean, pop_std = _gp_predict_nb(
        pop, W_train, L, alpha, ell, ka, kb, mean_y, sf2, slin2, use_kumaraswamy
    )
    pop_objs = _mace_objectives_nb(
        pop_mean,
        pop_std,
        best_y,
        kappa,
        eps,
        noise_sd,
        lcb_noise_init,
        ei_noise_init,
        stochastic,
    )
    _, pop_ranks, pop_crowd = _nsga2_select_nb(pop_objs, pool_size)

    max_arch = pool_size if pool_size > 64 else 64
    arch_X = np.empty((max_arch, d), dtype=np.float64)
    arch_objs = np.empty((max_arch, 3), dtype=np.float64)
    arch_len = _merge_archive_nb(arch_X, arch_objs, 0, pop, pop_objs, obs_ref, min_dist)

    combined_X = np.empty((pool_size + n_children, d), dtype=np.float64)
    combined_objs = np.empty((pool_size + n_children, 3), dtype=np.float64)
    next_pop = np.empty((pool_size, d), dtype=np.float64)
    next_objs = np.empty((pool_size, 3), dtype=np.float64)

    for g in range(n_generations):
        p1_idx = _binary_tournament_nb(
            pop_ranks, pop_crowd, n_pairs, r_idx_all[g, 0], r_tie_all[g, 0]
        )
        p2_idx = _binary_tournament_nb(
            pop_ranks, pop_crowd, n_pairs, r_idx_all[g, 1], r_tie_all[g, 1]
        )
        children = _sbx_and_poly_mutate_nb(
            pop,
            p1_idx,
            p2_idx,
            u_cross_all[g],
            u_dim_all[g],
            u_sbx_all[g],
            u_swap_all[g],
            u_mut_mask_all[g],
            u_mut_val_all[g],
            15.0,
            20.0,
            0.9,
            p_mut,
        )
        c_mean, c_std = _gp_predict_nb(
            children,
            W_train,
            L,
            alpha,
            ell,
            ka,
            kb,
            mean_y,
            sf2,
            slin2,
            use_kumaraswamy,
        )
        child_objs = _mace_objectives_nb(
            c_mean,
            c_std,
            best_y,
            kappa,
            eps,
            noise_sd,
            lcb_noise_gen[g],
            ei_noise_gen[g],
            stochastic,
        )
        arch_len = _merge_archive_nb(
            arch_X, arch_objs, arch_len, children, child_objs, obs_ref, min_dist
        )

        for i in range(pool_size):
            for k in range(d):
                combined_X[i, k] = pop[i, k]
            combined_objs[i, 0] = pop_objs[i, 0]
            combined_objs[i, 1] = pop_objs[i, 1]
            combined_objs[i, 2] = pop_objs[i, 2]
        for i in range(n_children):
            for k in range(d):
                combined_X[pool_size + i, k] = children[i, k]
            combined_objs[pool_size + i, 0] = child_objs[i, 0]
            combined_objs[pool_size + i, 1] = child_objs[i, 1]
            combined_objs[pool_size + i, 2] = child_objs[i, 2]

        surv_idx, pop_ranks, pop_crowd = _nsga2_select_nb(combined_objs, pool_size)
        for i in range(pool_size):
            si = surv_idx[i]
            for k in range(d):
                next_pop[i, k] = combined_X[si, k]
            next_objs[i, 0] = combined_objs[si, 0]
            next_objs[i, 1] = combined_objs[si, 1]
            next_objs[i, 2] = combined_objs[si, 2]
        for i in range(pool_size):
            for k in range(d):
                pop[i, k] = next_pop[i, k]
            pop_objs[i, 0] = next_objs[i, 0]
            pop_objs[i, 1] = next_objs[i, 1]
            pop_objs[i, 2] = next_objs[i, 2]

    if arch_len > 0:
        return arch_X[:arch_len].copy(), arch_objs[:arch_len].copy()
    front_p = _pareto_front_mask_nb(pop_objs)
    n_fp = 0
    for i in range(pool_size):
        if front_p[i]:
            n_fp += 1
    out_X = np.empty((n_fp, d), dtype=np.float64)
    out_objs = np.empty((n_fp, 3), dtype=np.float64)
    oi = 0
    for i in range(pool_size):
        if front_p[i]:
            for k in range(d):
                out_X[oi, k] = pop[i, k]
            out_objs[oi, 0] = pop_objs[i, 0]
            out_objs[oi, 1] = pop_objs[i, 1]
            out_objs[oi, 2] = pop_objs[i, 2]
            oi += 1
    return out_X, out_objs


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
# Search space definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HpoParam:
    """Single bounded hyperparameter with optional log or integer warping."""

    name: str
    low: float
    high: float
    scale: ScaleKind = "linear"
    default: float | int | None = None

    def __post_init__(self) -> None:
        if self.low >= self.high:
            raise ValueError(
                f"{self.name}: low ({self.low}) must be < high ({self.high})"
            )
        if self.scale == "log" and self.low <= 0.0:
            raise ValueError(
                f"{self.name}: log scale requires low > 0 (got {self.low})"
            )
        if self.scale not in ("linear", "log", "int"):
            raise ValueError(f"{self.name}: unsupported scale {self.scale!r}")

    def encode(self, value: float | int) -> float:
        """Map a native parameter value into the unit interval ``[0, 1]``."""
        v = float(value)
        if self.scale == "log":
            lo, hi = math.log(self.low), math.log(self.high)
            u = (math.log(max(v, 1e-300)) - lo) / (hi - lo)
        else:
            u = (v - self.low) / (self.high - self.low)
        return float(min(1.0, max(0.0, u)))

    def decode(self, u: float) -> float | int:
        """Map a unit coordinate ``u in [0, 1]`` back to native scale."""
        clipped = float(min(1.0, max(0.0, u)))
        if self.scale == "log":
            lo, hi = math.log(self.low), math.log(self.high)
            return float(math.exp(lo + clipped * (hi - lo)))
        val = self.low + clipped * (self.high - self.low)
        if self.scale == "int":
            return int(round(val))
        return float(val)


class ParameterSpace:
    """Ordered collection of :class:`HpoParam` bounds with unit-cube codecs."""

    def __init__(self, params: Sequence[HpoParam]) -> None:
        if not params:
            raise ValueError("ParameterSpace requires at least one parameter")
        names = [p.name for p in params]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate parameter names in ParameterSpace")
        self.params: tuple[HpoParam, ...] = tuple(params)

    @property
    def dim(self) -> int:
        return len(self.params)

    def encode(self, config: Mapping[str, float | int]) -> FloatArray:
        return np.array(
            [p.encode(config[p.name]) for p in self.params], dtype=np.float64
        )

    def encode_batch(self, configs: Sequence[Mapping[str, float | int]]) -> FloatArray:
        if not configs:
            return np.empty((0, self.dim), dtype=np.float64)
        return np.vstack([self.encode(cfg) for cfg in configs])

    def decode(self, u: FloatArray) -> dict[str, float | int]:
        return {p.name: p.decode(float(u[i])) for i, p in enumerate(self.params)}

    def decode_batch(self, U: FloatArray) -> list[dict[str, float | int]]:
        return [self.decode(row) for row in U]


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


@_njit_opt
def _power_profile_ll_nb(
    values: FloatArray, lam: float, jac_sum: float, is_box_cox: bool
) -> float:
    """Evaluate Box-Cox or Yeo-Johnson profile log-likelihood in compiled code."""
    n = values.shape[0]
    z = np.empty(n, dtype=np.float64)
    mean_z = 0.0
    if is_box_cox:
        for i in range(n):
            lx = math.log(values[i])
            zi = lx if abs(lam) < 1e-8 else math.expm1(lam * lx) / lam
            z[i] = zi
            mean_z += zi
    else:
        tml = 2.0 - lam
        for i in range(n):
            x = values[i]
            if x >= 0.0:
                lp = math.log1p(x)
                zi = lp if abs(lam) < 1e-8 else math.expm1(lam * lp) / lam
            else:
                lm = math.log1p(-x)
                zi = -lm if abs(tml) < 1e-8 else -math.expm1(tml * lm) / tml
            z[i] = zi
            mean_z += zi
    mean_z /= n
    var_z = 0.0
    for i in range(n):
        d = z[i] - mean_z
        var_z += d * d
    var_z /= n
    if var_z <= 1e-18 or not math.isfinite(var_z):
        return -1e30
    return -0.5 * n * math.log(var_z) + (lam - 1.0) * jac_sum


@_njit_opt
def _fit_power_lambda_nb(values: FloatArray, is_box_cox: bool) -> float:
    """Find MLE Box-Cox / Yeo-Johnson lambda via grid + golden section in Numba."""
    n = values.shape[0]
    jac_sum = 0.0
    if is_box_cox:
        for i in range(n):
            jac_sum += math.log(values[i])
    else:
        for i in range(n):
            v = values[i]
            jac_sum += math.log1p(v) if v >= 0.0 else -math.log1p(-v)

    best_idx = 0
    best_ll = -1e30
    for g in range(33):
        lam = -2.0 + 4.0 * (g / 32.0)
        ll = _power_profile_ll_nb(values, lam, jac_sum, is_box_cox)
        if ll > best_ll:
            best_ll = ll
            best_idx = g

    left_idx = best_idx - 1 if best_idx > 0 else 0
    right_idx = best_idx + 1 if best_idx < 32 else 32
    left = -2.0 + 4.0 * (left_idx / 32.0)
    right = -2.0 + 4.0 * (right_idx / 32.0)
    gr = 0.6180339887498949
    c = right - gr * (right - left)
    d_pt = left + gr * (right - left)
    fc = _power_profile_ll_nb(values, c, jac_sum, is_box_cox)
    fd = _power_profile_ll_nb(values, d_pt, jac_sum, is_box_cox)
    for _ in range(16):
        if right - left <= 1e-4:
            break
        if fc > fd:
            right = d_pt
            d_pt = c
            fd = fc
            c = right - gr * (right - left)
            fc = _power_profile_ll_nb(values, c, jac_sum, is_box_cox)
        else:
            left = c
            c = d_pt
            fc = fd
            d_pt = left + gr * (right - left)
            fd = _power_profile_ll_nb(values, d_pt, jac_sum, is_box_cox)
    return 0.5 * (left + right)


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
# Gaussian Process Surrogate (ARD Matérn-5/2 + Linear + Kumaraswamy warping)
# ---------------------------------------------------------------------------


class _Matern52GP:
    """Numba/NumPy ARD Matérn-5/2 + Linear GP with learnable Kumaraswamy input warping."""

    def __init__(
        self, *, seed: int = 42, use_kumaraswamy: bool = True, force_numpy: bool = False
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.use_kumaraswamy = use_kumaraswamy
        self.force_numpy = force_numpy
        self.W: FloatArray | None = None
        self.alpha: FloatArray | None = None
        self.L: FloatArray | None = None
        self.mean_y: float = 0.0
        self.sf2: float = 1.0
        self.sn2: float = 0.05
        self.slin2: float = 0.05
        self.ell: FloatArray | None = None
        self.ka: FloatArray | None = None
        self.kb: FloatArray | None = None
        self._last_theta: FloatArray | None = None

    def _warp_inputs(self, U: FloatArray) -> FloatArray:
        if not self.use_kumaraswamy or self.ka is None or self.kb is None:
            return U
        W, _, _ = _kumaraswamy_forward(U, self.ka, self.kb)
        return W

    def _lml_and_grad(
        self,
        U: FloatArray,
        yc: FloatArray,
        log_sf2: float,
        log_sn2: float,
        log_slin2: float,
        log_ell: FloatArray,
        log_ka: FloatArray,
        log_kb: FloatArray,
    ) -> tuple[float, FloatArray]:
        d = U.shape[1]
        if HAS_NUMBA and not self.force_numpy:
            theta = np.concatenate(
                ([log_sf2, log_sn2, log_slin2], log_ell, log_ka, log_kb)
            )
            return _gp_nll_and_grad_nb(U, yc, theta, self.use_kumaraswamy)

        sf2 = math.exp(log_sf2)
        sn2 = math.exp(log_sn2)
        slin2 = math.exp(log_slin2)
        ell = np.exp(log_ell)

        if self.use_kumaraswamy:
            ka = np.exp(log_ka)
            kb = np.exp(log_kb)
            W_in, U_eps, p_u = _kumaraswamy_forward(U, ka, kb)
        else:
            W_in = U
            U_eps = U
            p_u = U
            ka = np.ones(d, dtype=np.float64)
            kb = np.ones(d, dtype=np.float64)

        K_f, base_d, dK_dlog_ell = _matern52_train_kernel_np(W_in, ell, sf2)
        W_c = W_in - 0.5
        K_lin = slin2 * (W_c @ W_c.T)
        n = len(U)
        K = K_f + K_lin + (sn2 + 1e-6) * np.eye(n)
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e9, np.zeros(3 + 3 * d, dtype=np.float64)

        alpha = np.linalg.solve(L.T, np.linalg.solve(L, yc))
        inv_L = np.linalg.solve(L, np.eye(n))
        K_inv = inv_L.T @ inv_L
        nll = (
            0.5 * float(yc @ alpha)
            + float(np.sum(np.log(np.diag(L))))
            + 0.5 * n * math.log(2.0 * math.pi)
        )
        prior_pen = (
            0.05 * (log_sf2**2)
            + 0.15 * ((log_sn2 + 4.0) ** 2)
            + 0.10 * ((log_slin2 + 3.5) ** 2)
            + 0.15 * float(np.sum((log_ell + 1.0) ** 2))
            + 4.0 * float(np.sum(log_ka**2 + log_kb**2))
        )

        W_mat = np.outer(alpha, alpha) - K_inv
        grad_log_sf2 = -0.5 * float(np.sum(W_mat * K_f)) + 0.1 * log_sf2
        grad_log_sn2 = -0.5 * sn2 * float(np.trace(W_mat)) + 0.30 * (log_sn2 + 4.0)
        grad_log_slin2 = -0.5 * float(np.sum(W_mat * K_lin)) + 0.20 * (log_slin2 + 3.5)
        grad_log_ell = -0.5 * np.einsum("ij,kij->k", W_mat, dK_dlog_ell) + 0.30 * (
            log_ell + 1.0
        )

        if self.use_kumaraswamy:
            WB = W_mat * base_d
            row_sum_wb = np.sum(WB, axis=1)
            q = np.maximum(1.0 - p_u, 1e-12)
            q_kb = np.power(q, kb[None, :])
            dw_dlog_a = (ka * kb)[None, :] * (q_kb / q) * p_u * np.log(U_eps)
            dw_dlog_b = -kb[None, :] * q_kb * np.log(q)

            dNLL_dw = np.empty_like(W_in)
            lin_grad = slin2 * (W_mat @ W_c)
            for k in range(d):
                wk = W_in[:, k]
                dNLL_dw[:, k] = (row_sum_wb * wk - WB @ wk) / (
                    ell[k] * ell[k]
                ) - lin_grad[:, k]
            grad_log_ka = np.sum(dNLL_dw * dw_dlog_a, axis=0) + 8.0 * log_ka
            grad_log_kb = np.sum(dNLL_dw * dw_dlog_b, axis=0) + 8.0 * log_kb
        else:
            grad_log_ka = np.zeros(d, dtype=np.float64)
            grad_log_kb = np.zeros(d, dtype=np.float64)

        grad = np.concatenate(
            (
                [grad_log_sf2, grad_log_sn2, grad_log_slin2],
                grad_log_ell,
                grad_log_ka,
                grad_log_kb,
            )
        )
        return nll + prior_pen, grad

    def fit(
        self, U: FloatArray, y: FloatArray, *, n_restarts: int = 3, n_steps: int = 60
    ) -> None:
        """Fit GP hyperparameters via warm-started multi-start Adam on exact LML.

        Purpose: Capture both smooth non-linear interactions and global monotonic trends.
        Logic: Initialises ARD lengthscales from median pairwise 1D distances, seeds
        previous fitted ``theta`` as a warm start, and runs compiled Adam + Cholesky.
        """
        U_arr = np.ascontiguousarray(U, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        self.mean_y = float(np.mean(y_arr))
        yc = np.ascontiguousarray(y_arr - self.mean_y, dtype=np.float64)
        d = U_arr.shape[1]

        ell0 = _median_1d_lengthscales(U_arr)
        log_ell0 = np.log(ell0)
        canonical_theta = np.concatenate(
            (
                [0.0, math.log(0.02), math.log(0.02)],
                log_ell0,
                np.zeros(2 * d, dtype=np.float64),
            )
        )

        starts: list[FloatArray] = []
        if self._last_theta is not None and len(self._last_theta) == 3 + 3 * d:
            starts.append(self._last_theta.copy())
        starts.append(canonical_theta.copy())
        while len(starts) < max(1, n_restarts):
            jitter_ell = np.clip(
                log_ell0 + self.rng.normal(0.0, 0.35, size=d),
                math.log(0.04),
                math.log(1.5),
            )
            th = np.concatenate(
                (
                    [
                        float(self.rng.normal(0.0, 0.3)),
                        float(self.rng.uniform(math.log(0.005), math.log(0.1))),
                        float(self.rng.uniform(math.log(0.002), math.log(0.1))),
                    ],
                    jitter_ell,
                    self.rng.normal(0.0, 0.1, size=2 * d)
                    if self.use_kumaraswamy
                    else np.zeros(2 * d, dtype=np.float64),
                )
            )
            starts.append(th)

        starts_arr = np.ascontiguousarray(
            np.vstack(starts[: max(1, n_restarts)]), dtype=np.float64
        )
        lr = 0.08
        if HAS_NUMBA and not self.force_numpy:
            best_theta, _ = _fit_gp_adam_nb(
                U_arr, yc, starts_arr, int(n_steps), lr, self.use_kumaraswamy
            )
        else:
            best_loss = float("inf")
            best_theta = starts_arr[0].copy()
            for init_theta in starts_arr:
                theta = init_theta.copy()
                m = np.zeros_like(theta)
                v = np.zeros_like(theta)
                for step in range(1, n_steps + 1):
                    loss, raw_grad = self._lml_and_grad(
                        U_arr,
                        yc,
                        float(theta[0]),
                        float(theta[1]),
                        float(theta[2]),
                        theta[3 : 3 + d],
                        theta[3 + d : 3 + 2 * d],
                        theta[3 + 2 * d : 3 + 3 * d],
                    )
                    if loss < best_loss:
                        best_loss = loss
                        best_theta = theta.copy()
                    grad = np.clip(raw_grad, -10.0, 10.0)
                    m = 0.9 * m + 0.1 * grad
                    v = 0.999 * v + 0.001 * (grad * grad)
                    m_hat = m / (1.0 - 0.9**step)
                    v_hat = v / (1.0 - 0.999**step)
                    theta = theta - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                    theta[0] = float(np.clip(theta[0], math.log(0.05), math.log(10.0)))
                    theta[1] = float(np.clip(theta[1], math.log(1e-4), math.log(1.0)))
                    theta[2] = float(np.clip(theta[2], math.log(1e-5), math.log(0.25)))
                    theta[3 : 3 + d] = np.clip(
                        theta[3 : 3 + d], math.log(0.04), math.log(1.5)
                    )
                    theta[3 + d :] = np.clip(
                        theta[3 + d :], math.log(0.25), math.log(4.0)
                    )

        self._last_theta = best_theta.copy()
        self.sf2 = math.exp(float(best_theta[0]))
        self.sn2 = math.exp(float(best_theta[1]))
        self.slin2 = math.exp(float(best_theta[2]))
        self.ell = np.exp(best_theta[3 : 3 + d])
        self.ka = np.exp(best_theta[3 + d : 3 + 2 * d])
        self.kb = np.exp(best_theta[3 + 2 * d : 3 + 3 * d])
        self.W = np.ascontiguousarray(self._warp_inputs(U_arr), dtype=np.float64)

        if HAS_NUMBA and not self.force_numpy:
            K_f, _, _ = _matern52_train_kernel_nb(self.W, self.ell, self.sf2)
        else:
            K_f, _, _ = _matern52_train_kernel_np(self.W, self.ell, self.sf2)
        W_c = self.W - 0.5
        K = K_f + self.slin2 * (W_c @ W_c.T) + (self.sn2 + 1e-6) * np.eye(len(U_arr))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, yc))

    def predict(self, U_query: FloatArray) -> tuple[FloatArray, FloatArray]:
        if (
            self.W is None
            or self.alpha is None
            or self.L is None
            or self.ell is None
            or self.ka is None
            or self.kb is None
        ):
            raise RuntimeError("GP must be fitted before calling predict()")
        U_q = np.ascontiguousarray(U_query, dtype=np.float64)
        if HAS_NUMBA and not self.force_numpy:
            return _gp_predict_nb(
                U_q,
                self.W,
                self.L,
                self.alpha,
                self.ell,
                self.ka,
                self.kb,
                self.mean_y,
                self.sf2,
                self.slin2,
                self.use_kumaraswamy,
            )
        W_q = self._warp_inputs(U_q)
        W_qc = W_q - 0.5
        W_tc = self.W - 0.5
        K_xs = _matern52_cross_np(W_q, self.W, self.ell, self.sf2) + self.slin2 * (
            W_qc @ W_tc.T
        )
        mean = self.mean_y + K_xs @ self.alpha
        V = np.linalg.solve(self.L, K_xs.T)
        k_ss = self.sf2 + self.slin2 * np.sum(W_qc * W_qc, axis=1)
        var = np.maximum(k_ss - np.sum(V * V, axis=0), 1e-8)
        return mean, np.sqrt(var)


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


# ---------------------------------------------------------------------------
# HEBO Optimizer
# ---------------------------------------------------------------------------


class HEBOOptimizer:
    """Numba/NumPy HEBO for coupled continuous/log/int hyperparameter tuning."""

    def __init__(
        self,
        space: ParameterSpace,
        *,
        n_init: int = 8,
        kappa: float = 1.96,
        adaptive_kappa: bool = True,
        pool_size: int = 192,
        n_generations: int = 24,
        use_kumaraswamy: bool = True,
        winsor_upper_quantile: float = 0.95,
        stochastic_mace: bool = False,
        min_dist: float = 0.02,
        seed: int = 42,
        force_numpy: bool = False,
    ) -> None:
        self.space = space
        self.n_init = max(4, int(n_init))
        self.kappa = float(kappa)
        self.adaptive_kappa = bool(adaptive_kappa)
        self.pool_size = max(32, int(pool_size))
        self.n_generations = max(5, int(n_generations))
        self.winsor_upper_quantile = float(winsor_upper_quantile)
        self.stochastic_mace = bool(stochastic_mace)
        self.min_dist = float(min_dist)
        self.force_numpy = bool(force_numpy)
        self.rng = np.random.default_rng(seed)

        self._X_obs: list[FloatArray] = []
        self._y_obs: list[float] = []
        self._lhs_plan: FloatArray = self._make_lhs_plan(self.n_init)
        self._lhs_cursor = 0
        self._gp = _Matern52GP(
            seed=seed, use_kumaraswamy=use_kumaraswamy, force_numpy=force_numpy
        )

    def _make_lhs_plan(self, n_samples: int, *, n_candidates: int = 16) -> FloatArray:
        """Build a maximin LHS initial plan, seeding row 0 with ``HpoParam.default``.

        Purpose: Maximise space-filling coverage and always evaluate user baseline defaults first.
        Logic: Generates ``n_candidates=16`` stratified LHS designs, inserts encoded parameter
        defaults into row 0 when present, and selects the plan with maximum minimum pairwise distance.
        """
        d = self.space.dim
        has_any_default = any(p.default is not None for p in self.space.params)
        best_U: FloatArray | None = None
        best_min_d2 = -1.0

        for _ in range(max(1, n_candidates)):
            U = np.empty((n_samples, d), dtype=np.float64)
            for j in range(d):
                perm = self.rng.permutation(n_samples)
                jitter = self.rng.uniform(0.0, 1.0, size=n_samples)
                U[:, j] = (perm + jitter) / n_samples
            if has_any_default:
                for j, param in enumerate(self.space.params):
                    if param.default is not None:
                        U[0, j] = param.encode(param.default)
            if n_samples < 2:
                return U
            diff = U[:, None, :] - U[None, :, :]
            sq_dist = np.sum(diff * diff, axis=-1)
            np.fill_diagonal(sq_dist, float("inf"))
            min_d2 = float(np.min(sq_dist))
            if min_d2 > best_min_d2:
                best_min_d2 = min_d2
                best_U = U

        assert best_U is not None
        return best_U

    def _current_kappa(self, batch_size: int = 1) -> float:
        """Compute Srinivas GP-UCB exploration coefficient ``kappa_t``.

        Purpose: Scale exploration logarithmically with dimension and observation count.
        Logic: Implements ``sqrt(2 * upsilon * ((2 + d/2) * ln(max(1, N/q)) + ln(3*pi^2/(3*delta))))``
        when ``adaptive_kappa=True``, else returns fixed ``self.kappa``.
        """
        if not self.adaptive_kappa:
            return self.kappa
        q = max(1, int(batch_size))
        t = max(1, len(self._y_obs) // q)
        d = self.space.dim
        upsilon = 0.5
        delta = 0.01
        inside = (2.0 + d / 2.0) * math.log(t) + math.log(
            3.0 * (math.pi**2) / (3.0 * delta)
        )
        return math.sqrt(2.0 * upsilon * inside)

    def tell(
        self,
        configs: Sequence[Mapping[str, float | int]],
        scores: Sequence[float],
    ) -> None:
        """Record observed evaluation scores (lower is better)."""
        if len(configs) != len(scores):
            raise ValueError("configs and scores must have the same length")
        for cfg, score in zip(configs, scores, strict=True):
            self._X_obs.append(self.space.encode(cfg))
            self._y_obs.append(float(score))

    @property
    def n_observations(self) -> int:
        return len(self._y_obs)

    def best(self) -> tuple[dict[str, float | int], float]:
        """Return ``(best_config, best_score)`` among all observed evaluations."""
        if not self._y_obs:
            raise RuntimeError("No observations have been recorded yet")
        best_idx = int(np.argmin(self._y_obs))
        return self.space.decode(self._X_obs[best_idx]), float(self._y_obs[best_idx])

    @property
    def best_config(self) -> dict[str, float | int]:
        """Return the best observed hyperparameter configuration."""
        return self.best()[0]

    @property
    def best_score(self) -> float:
        """Return the lowest observed objective score."""
        return self.best()[1]

    def _mace_objectives(
        self, cand_U: FloatArray, best_y: float, *, kappa: float | None = None
    ) -> FloatArray:
        eff_kappa = self._current_kappa(1) if kappa is None else float(kappa)
        mean, std = self._gp.predict(cand_U)
        std = np.maximum(std, 1e-9)
        noise_sd = math.sqrt(2.0 * self._gp.sn2) if self.stochastic_mace else 0.0
        if HAS_NUMBA and not self.force_numpy:
            if self.stochastic_mace:
                lcb_noise = self.rng.normal(size=mean.shape[0])
                ei_noise = self.rng.normal(size=mean.shape[0])
            else:
                lcb_noise = np.empty(0, dtype=np.float64)
                ei_noise = np.empty(0, dtype=np.float64)
            return _mace_objectives_nb(
                mean,
                std,
                float(best_y),
                eff_kappa,
                1e-4,
                noise_sd,
                lcb_noise,
                ei_noise,
                self.stochastic_mace,
            )

        if self.stochastic_mace:
            lcb_m = mean + noise_sd * self.rng.normal(size=mean.shape)
            ei_m = mean + noise_sd * self.rng.normal(size=mean.shape)
        else:
            lcb_m = mean
            ei_m = mean
        lcb = lcb_m - eff_kappa * std
        norm = (best_y - 1e-4 - ei_m) / std
        neg_log_ei = -_log_expected_improvement(norm, std, force_numpy=True)
        neg_log_pi = -_log_ndtr_vec(norm, force_numpy=True)
        return np.column_stack((lcb, neg_log_ei, neg_log_pi))

    def _novel_mask(self, candidates: FloatArray, ref: FloatArray) -> NDArray[np.bool_]:
        if len(ref) == 0 or self.min_dist <= 0.0:
            return np.ones(len(candidates), dtype=np.bool_)
        if HAS_NUMBA and not self.force_numpy:
            return _novel_mask_nb(
                np.ascontiguousarray(candidates, dtype=np.float64),
                np.ascontiguousarray(ref, dtype=np.float64),
                self.min_dist,
            )
        diffs = np.max(np.abs(candidates[:, None, :] - ref[None, :, :]), axis=2)
        return np.min(diffs, axis=1) >= self.min_dist

    def _filter_novel(
        self, candidates: FloatArray, extra_taken: list[FloatArray]
    ) -> FloatArray:
        if not self._X_obs and not extra_taken:
            return candidates
        ref = np.vstack(self._X_obs + extra_taken)
        mask = self._novel_mask(candidates, ref)
        return candidates[mask] if np.any(mask) else candidates

    def _pareto_front_mask(self, objs: FloatArray) -> NDArray[np.bool_]:
        if len(objs) == 0:
            return np.zeros(0, dtype=np.bool_)
        if HAS_NUMBA and not self.force_numpy:
            return _pareto_front_mask_nb(np.ascontiguousarray(objs, dtype=np.float64))
        le = np.all(objs[:, None, :] <= objs[None, :, :], axis=2)
        lt = np.any(objs[:, None, :] < objs[None, :, :], axis=2)
        dominated = np.any(le & lt, axis=0)
        return ~dominated

    def _select_survivors(
        self, objs: FloatArray, n_select: int
    ) -> tuple[IntArray, IntArray, FloatArray]:
        if HAS_NUMBA and not self.force_numpy:
            return _nsga2_select_nb(
                np.ascontiguousarray(objs, dtype=np.float64), int(n_select)
            )
        fronts = _fast_non_dominated_fronts(objs, force_numpy=True)
        selected: list[int] = []
        surv_ranks: list[int] = []
        split_front: list[int] = []
        split_rank = 0
        for r, front in enumerate(fronts):
            room = int(n_select) - len(selected)
            if room <= 0:
                break
            if len(front) <= room:
                selected.extend(front)
                surv_ranks.extend([r] * len(front))
            else:
                split_front = front
                split_rank = r
                break
        if split_front:
            # Crowding distance is only needed on the single splitting front.
            need = int(n_select) - len(selected)
            cd = _crowding_distance(objs, split_front, force_numpy=True)
            for i in np.argsort(-cd, kind="stable")[:need]:
                selected.append(split_front[int(i)])
                surv_ranks.append(split_rank)
        chosen = np.asarray(selected, dtype=np.int64)
        # One crowding pass over the final survivor set serves the tournament
        # tie-break; recomputing it per front dominated the runtime.
        surv_crowd = _crowding_distance(objs, chosen, force_numpy=True)
        return chosen, np.asarray(surv_ranks, dtype=np.int64), surv_crowd

    def _update_archive(
        self,
        arch_X: FloatArray,
        arch_objs: FloatArray,
        cand_X: FloatArray,
        cand_objs: FloatArray,
        obs_ref: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        if len(cand_X) == 0:
            return arch_X, arch_objs
        novel_mask = self._novel_mask(cand_X, obs_ref)
        if not np.any(novel_mask):
            return arch_X, arch_objs
        nc_X = cand_X[novel_mask]
        nc_objs = cand_objs[novel_mask]
        front_c = self._pareto_front_mask(nc_objs)
        nc_X = nc_X[front_c]
        nc_objs = nc_objs[front_c]
        if len(arch_X) == 0:
            return nc_X, nc_objs

        merged_X = np.vstack((arch_X, nc_X))
        merged_objs = np.vstack((arch_objs, nc_objs))
        front_m = self._pareto_front_mask(merged_objs)
        merged_X = merged_X[front_m]
        merged_objs = merged_objs[front_m]

        max_arch = max(64, self.pool_size)
        if len(merged_X) > max_arch:
            _, unique_idx = np.unique(np.round(merged_X, 9), axis=0, return_index=True)
            if len(unique_idx) < len(merged_X):
                keep_idx = np.sort(unique_idx)
                merged_X = merged_X[keep_idx]
                merged_objs = merged_objs[keep_idx]
            if len(merged_X) > max_arch:
                cd = _crowding_distance(
                    merged_objs,
                    list(range(len(merged_X))),
                    force_numpy=self.force_numpy,
                )
                top = np.argsort(-cd)[:max_arch]
                merged_X = merged_X[top]
                merged_objs = merged_objs[top]
        return merged_X, merged_objs

    def _evolve_mace(
        self,
        best_y: float,
        *,
        kappa: float | None = None,
        X_obs: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Evolve MACE Pareto candidates via compiled NSGA-II + cumulative Pareto archive.

        Purpose: Find diverse Pareto-optimal trade-offs across ``(LCB, -log_EI, -log_PI)``.
        Logic: Evaluates parent population once, caches survivor objectives across generations
        (computing GP predictions only on new SBX/PM children), and maintains a cumulative
        novel Pareto archive across all generations (tidyHEBO).
        """
        eff_kappa = self._current_kappa(1) if kappa is None else float(kappa)
        d = self.space.dim
        obs_ref = (
            X_obs
            if X_obs is not None
            else (
                np.vstack(self._X_obs)
                if self._X_obs
                else np.empty((0, d), dtype=np.float64)
            )
        )

        pop = self.rng.uniform(0.0, 1.0, size=(self.pool_size, d))
        if len(obs_ref) > 0:
            y_arr = np.asarray(self._y_obs, dtype=np.float64)
            elite_idx = np.argsort(y_arr)[: min(8, len(y_arr))]
            for k, idx in enumerate(elite_idx):
                if k * 4 < self.pool_size:
                    pop[k * 4] = np.clip(
                        obs_ref[idx] + self.rng.normal(0.0, 0.05, size=d), 0.0, 1.0
                    )

        n_pairs = max(1, self.pool_size // 4)
        p_mut = 1.0 / d
        use_nb = HAS_NUMBA and not self.force_numpy

        if (
            use_nb
            and self._gp.W is not None
            and self._gp.L is not None
            and self._gp.alpha is not None
            and self._gp.ell is not None
            and self._gp.ka is not None
            and self._gp.kb is not None
        ):
            ng = self.n_generations
            noise_sd = math.sqrt(2.0 * self._gp.sn2) if self.stochastic_mace else 0.0
            if self.stochastic_mace:
                lcb_init = self.rng.normal(size=self.pool_size)
                ei_init = self.rng.normal(size=self.pool_size)
                lcb_gen = self.rng.normal(size=(ng, 2 * n_pairs))
                ei_gen = self.rng.normal(size=(ng, 2 * n_pairs))
            else:
                lcb_init = np.empty(0, dtype=np.float64)
                ei_init = np.empty(0, dtype=np.float64)
                lcb_gen = np.empty((0, 0), dtype=np.float64)
                ei_gen = np.empty((0, 0), dtype=np.float64)

            arch_X, arch_objs = _evolve_mace_nb(
                np.ascontiguousarray(pop, dtype=np.float64),
                np.ascontiguousarray(obs_ref, dtype=np.float64),
                self._gp.W,
                self._gp.L,
                self._gp.alpha,
                self._gp.ell,
                self._gp.ka,
                self._gp.kb,
                self._gp.mean_y,
                self._gp.sf2,
                self._gp.slin2,
                self._gp.use_kumaraswamy,
                float(best_y),
                eff_kappa,
                1e-4,
                noise_sd,
                self.stochastic_mace,
                self.min_dist,
                ng,
                self.rng.integers(
                    0, self.pool_size, size=(ng, 2, n_pairs, 2), dtype=np.int64
                ),
                self.rng.random(size=(ng, 2, n_pairs)),
                self.rng.random(size=(ng, n_pairs)),
                self.rng.random(size=(ng, n_pairs, d)),
                self.rng.random(size=(ng, n_pairs, d)),
                self.rng.random(size=(ng, n_pairs, d)),
                self.rng.random(size=(ng, 2 * n_pairs, d)),
                self.rng.random(size=(ng, 2 * n_pairs, d)),
                lcb_init,
                ei_init,
                lcb_gen,
                ei_gen,
            )
            if len(arch_X) > 1:
                _, unique_idx = np.unique(
                    np.round(arch_X, 9), axis=0, return_index=True
                )
                if len(unique_idx) < len(arch_X):
                    keep_idx = np.sort(unique_idx)
                    arch_X = arch_X[keep_idx]
                    arch_objs = arch_objs[keep_idx]
            return arch_X, arch_objs

        pop_objs = self._mace_objectives(pop, best_y, kappa=eff_kappa)
        _, pop_ranks, pop_crowd = self._select_survivors(pop_objs, len(pop))

        arch_X = np.empty((0, d), dtype=np.float64)
        arch_objs = np.empty((0, 3), dtype=np.float64)
        arch_X, arch_objs = self._update_archive(
            arch_X, arch_objs, pop, pop_objs, obs_ref
        )

        for _ in range(self.n_generations):
            p1_idx = _binary_tournament_np(pop_ranks, pop_crowd, n_pairs, self.rng)
            p2_idx = _binary_tournament_np(pop_ranks, pop_crowd, n_pairs, self.rng)
            children = _sbx_and_poly_mutate_np(
                pop,
                p1_idx,
                p2_idx,
                self.rng,
                eta_c=15.0,
                eta_m=20.0,
                p_cross=0.9,
                p_mut=p_mut,
            )

            child_objs = self._mace_objectives(children, best_y, kappa=eff_kappa)
            arch_X, arch_objs = self._update_archive(
                arch_X, arch_objs, children, child_objs, obs_ref
            )

            combined_X = np.vstack((pop, children))
            combined_objs = np.vstack((pop_objs, child_objs))
            surv_idx, pop_ranks, pop_crowd = self._select_survivors(
                combined_objs, self.pool_size
            )
            pop = combined_X[surv_idx]
            pop_objs = combined_objs[surv_idx]

        if len(arch_X) > 1:
            _, unique_idx = np.unique(np.round(arch_X, 9), axis=0, return_index=True)
            if len(unique_idx) < len(arch_X):
                keep_idx = np.sort(unique_idx)
                arch_X = arch_X[keep_idx]
                arch_objs = arch_objs[keep_idx]
        if len(arch_X) > 0:
            return arch_X, arch_objs
        front_p = self._pareto_front_mask(pop_objs)
        return pop[front_p], pop_objs[front_p]

    def ask(self, n: int = 1) -> list[dict[str, float | int]]:
        """Suggest ``n`` promising configurations in native parameter space."""
        if n <= 0:
            return []

        picked: list[FloatArray] = []
        while len(picked) < n and self._lhs_cursor < len(self._lhs_plan):
            row = self._lhs_plan[self._lhs_cursor]
            self._lhs_cursor += 1
            picked.append(row)

        if len(picked) < n and len(self._y_obs) >= min(6, self.n_init):
            X_arr = np.vstack(self._X_obs)
            y_raw = np.asarray(self._y_obs, dtype=np.float64)
            y_warped = rank_gaussian_warp(
                y_raw, winsor_upper_quantile=self.winsor_upper_quantile
            )
            self._gp.fit(X_arr, y_warped)

            # Fix 1: MACE incumbent threshold tau = GP posterior mean mu(x_best).
            best_idx = int(np.argmin(y_warped))
            mean_best, _ = self._gp.predict(X_arr[best_idx : best_idx + 1])
            best_warped = float(mean_best[0])

            # Fix 2: Srinivas GP-UCB adaptive kappa_t.
            eff_kappa = self._current_kappa(n)
            arch_X, arch_objs = self._evolve_mace(
                best_warped, kappa=eff_kappa, X_obs=X_arr
            )

            novel_mask = self._novel_mask(arch_X, np.vstack(self._X_obs + picked))
            if np.any(novel_mask):
                novel = arch_X[novel_mask]
                novel_objs = arch_objs[novel_mask]
            else:
                novel = arch_X
                novel_objs = arch_objs

            # Fix 9: For batches (n > 2), prioritize extreme Pareto endpoints (argmin mu, argmax sigma)
            # before filling remaining slots by crowding distance. For sequential steps (n <= 2),
            # seed with the 3-objective MACE knee point before crowding distance so multi-modal
            # landscapes avoid premature greedy mean-exploitation traps.
            mu_all, std_all = self._gp.predict(novel)
            cd = _crowding_distance(
                novel_objs, list(range(len(novel))), force_numpy=self.force_numpy
            )
            # Small jitter breaks ties among boundary infinities without overriding finite order.
            finite_cd = np.where(np.isfinite(cd), cd, 1e9)
            priority_order = np.argsort(
                -(finite_cd + self.rng.uniform(0.0, 1e-6, size=len(novel)))
            ).tolist()

            if n > 2:
                seed_ids: list[int] = [int(np.argmin(mu_all))]
                if len(novel) > 1:
                    seed_ids.append(int(np.argmax(std_all)))
            else:
                # Defect B fix: sequential steps must exploit the full 3-objective
                # MACE Pareto front (LCB, -log_EI, -log_PI). Select the compromise
                # knee point (weighted distance to the utopia point in min-max
                # normalised objective space) instead of hardcoding argmin(-log_EI),
                # then diversify with the single-objective extremes for n == 2.
                obj_min = np.min(novel_objs, axis=0)
                obj_span = np.maximum(np.max(novel_objs, axis=0) - obj_min, 1e-12)
                norm_objs = (novel_objs - obj_min) / obj_span
                knee_dist = (
                    0.25 * (norm_objs[:, 0] ** 2)
                    + 0.60 * (norm_objs[:, 1] ** 2)
                    + 0.15 * (norm_objs[:, 2] ** 2)
                )
                knee_idx = int(np.argmin(knee_dist))
                seed_ids = [knee_idx]
                if n == 2:
                    for alt in (
                        int(np.argmin(novel_objs[:, 1])),
                        int(np.argmin(novel_objs[:, 0])),
                    ):
                        if alt not in seed_ids:
                            seed_ids.append(alt)
                        if len(seed_ids) >= 2:
                            break

            seen_ids: set[int] = set()
            ordered_ids: list[int] = []
            for idx in seed_ids + priority_order:
                if idx not in seen_ids:
                    seen_ids.add(idx)
                    ordered_ids.append(idx)

            for idx in ordered_ids:
                if len(picked) >= n:
                    break
                cand = novel[idx]
                if not any(
                    float(np.max(np.abs(cand - p))) < self.min_dist for p in picked
                ):
                    picked.append(cand)

        while len(picked) < n:
            picked.append(self.rng.uniform(0.0, 1.0, size=self.space.dim))

        return self.space.decode_batch(np.vstack(picked[:n]))


# ---------------------------------------------------------------------------
# Paired Common Random Numbers (CRN) & Seed-Grouped Out-Of-Fold CV
# ---------------------------------------------------------------------------


def paired_lcb_objective(
    scores: Sequence[float] | FloatArray,
    baseline_scores: Sequence[float] | FloatArray,
    *,
    kappa: float = 0.8,
) -> dict[str, float]:
    """Compute paired Common Random Numbers (CRN) delta, SE, z-score, and LCB objective."""
    cand = np.asarray(scores, dtype=np.float64).reshape(-1)
    base = np.asarray(baseline_scores, dtype=np.float64).reshape(-1)
    if cand.shape != base.shape or len(cand) == 0:
        raise ValueError(
            "scores and baseline_scores must have identical non-empty shape"
        )
    deltas = cand - base
    n = len(deltas)
    mean_delta = float(np.mean(deltas))
    se = float(np.std(deltas, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    lcb = mean_delta + kappa * se
    z_score = (
        (-mean_delta / se) if se > 1e-12 else (float("inf") if mean_delta < 0 else 0.0)
    )
    return {
        "mean_score": float(np.mean(cand)),
        "mean_delta": mean_delta,
        "paired_se": se,
        "z_score": z_score,
        "lcb_objective": lcb,
    }


def seed_grouped_cv(
    score_matrix: FloatArray,
    baseline_scores: FloatArray,
    *,
    n_folds: int = 5,
    kappa: float = 0.8,
) -> dict[str, Any]:
    """Evaluate Out-Of-Fold seed CV over an ``(n_candidates, n_seeds)`` evaluation matrix."""
    mat = np.asarray(score_matrix, dtype=np.float64)
    base = np.asarray(baseline_scores, dtype=np.float64).reshape(-1)
    n_cands, n_seeds = mat.shape
    if base.shape != (n_seeds,):
        raise ValueError("baseline_scores must align with score_matrix columns (seeds)")
    if n_folds < 2 or n_folds > n_seeds:
        raise ValueError(f"n_folds ({n_folds}) must be in [2, {n_seeds}]")

    deltas = mat - base[None, :]
    fold_ids = np.arange(n_seeds) % n_folds
    oof_scores = np.empty(n_seeds, dtype=np.float64)
    selected_per_fold: list[int] = []

    for fold in range(n_folds):
        val_mask = fold_ids == fold
        tr_mask = ~val_mask
        tr_deltas = deltas[:, tr_mask]
        n_tr = int(np.sum(tr_mask))
        tr_mean = np.mean(tr_deltas, axis=1)
        tr_se = (
            np.std(tr_deltas, axis=1, ddof=1) / math.sqrt(n_tr)
            if n_tr > 1
            else np.zeros(n_cands)
        )
        best_idx = int(np.argmin(tr_mean + kappa * tr_se))
        selected_per_fold.append(best_idx)
        oof_scores[val_mask] = mat[best_idx, val_mask]

    oof_stats = paired_lcb_objective(oof_scores, base, kappa=kappa)
    return {
        **oof_stats,
        "selected_per_fold": selected_per_fold,
        "oof_seed_scores": oof_scores.tolist(),
    }


def build_hebo_optimizer(
    params: Sequence[HpoParam | Mapping[str, Any]],
    **kwargs: Any,
) -> HEBOOptimizer:
    """Build a Numba/NumPy :class:`HEBOOptimizer` from :class:`HpoParam` or dict specs."""
    parsed = [p if isinstance(p, HpoParam) else HpoParam(**dict(p)) for p in params]
    return HEBOOptimizer(ParameterSpace(parsed), **kwargs)
