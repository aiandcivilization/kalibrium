"""Numba-accelerated math, GP kernel, and NSGA-II MACE primitives."""

from __future__ import annotations

from kalibrium.hpo._base import *  # noqa: F403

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
