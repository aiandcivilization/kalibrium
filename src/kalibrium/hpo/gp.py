"""Anisotropic ARD Matern-5/2 + linear kernel Gaussian Process surrogate."""

from __future__ import annotations

from kalibrium.hpo._base import *  # noqa: F403
from kalibrium.hpo.kernels_numba import (
    _fit_gp_adam_nb,
    _gp_nll_and_grad_nb,
    _gp_predict_nb,
    _matern52_train_kernel_nb,
)
from kalibrium.hpo.math_utils import (
    _kumaraswamy_forward,
    _matern52_cross_np,
    _matern52_train_kernel_np,
    _median_1d_lengthscales,
)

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
        K_base = K_f + self.slin2 * (W_c @ W_c.T) + self.sn2 * np.eye(len(U_arr))
        eye_n = np.eye(len(U_arr))
        L = None
        for jitter in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
            try:
                L = np.linalg.cholesky(K_base + jitter * eye_n)
                break
            except np.linalg.LinAlgError:
                continue
        if L is None:
            # Diagonal fallback keeps optimization alive on degenerate duplicate inputs.
            diag = np.maximum(np.diag(K_base), 1e-3)
            L = np.diag(np.sqrt(diag))
        self.L = L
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
