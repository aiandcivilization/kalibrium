"""HEBO optimizer, paired CRN LCB objective, and seed-grouped CV."""

from __future__ import annotations

from kalibrium.hpo._base import *  # noqa: F403
from kalibrium.hpo.gp import _Matern52GP
from kalibrium.hpo.kernels_numba import (
    _evolve_mace_nb,
    _mace_objectives_nb,
    _novel_mask_nb,
    _nsga2_select_nb,
    _pareto_front_mask_nb,
)
from kalibrium.hpo.math_utils import (
    _binary_tournament_np,
    _crowding_distance,
    _fast_non_dominated_fronts,
    _log_expected_improvement,
    _log_ndtr_vec,
    _sbx_and_poly_mutate_np,
    rank_gaussian_warp,
)
from kalibrium.hpo.space import HpoParam, ParameterSpace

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
        """Record observed evaluation scores (lower is better).

        Non-finite scores (``NaN`` / ``±inf`` from crashed trials) are kept as
        ``NaN`` internally and replaced by a worst-finite penalty during GP
        fitting so a single failed trial never poisons the surrogate or ``best()``.
        """
        if len(configs) != len(scores):
            raise ValueError("configs and scores must have the same length")
        for cfg, score in zip(configs, scores, strict=True):
            val = float(score)
            self._X_obs.append(self.space.encode(cfg))
            self._y_obs.append(val if math.isfinite(val) else float("nan"))

    def _finite_y_array(self) -> FloatArray:
        """Return observed scores with non-finite entries mapped to a penalty."""
        y_raw = np.asarray(self._y_obs, dtype=np.float64)
        finite_mask = np.isfinite(y_raw)
        if not np.any(finite_mask):
            return np.zeros_like(y_raw)
        if np.all(finite_mask):
            return y_raw
        f_vals = y_raw[finite_mask]
        span = float(np.max(f_vals) - np.min(f_vals))
        penalty = float(np.max(f_vals) + (span if span > 0.0 else 1.0))
        return np.where(finite_mask, y_raw, penalty)

    def _config_key(self, u: FloatArray) -> tuple[float | int, ...]:
        """Hashable key in native decoded space (prevents integer-rounding dupes)."""
        cfg = self.space.decode(u)
        return tuple(
            int(cfg[p.name]) if p.scale == "int" else round(float(cfg[p.name]), 9)
            for p in self.space.params
        )

    @property
    def n_observations(self) -> int:
        return len(self._y_obs)

    def best(self) -> tuple[dict[str, float | int], float]:
        """Return ``(best_config, best_score)`` among finite observed evaluations."""
        if not self._y_obs:
            raise RuntimeError("No observations have been recorded yet")
        y_raw = np.asarray(self._y_obs, dtype=np.float64)
        finite_idx = np.flatnonzero(np.isfinite(y_raw))
        if finite_idx.size == 0:
            raise RuntimeError("All recorded observations are non-finite")
        best_idx = int(finite_idx[int(np.argmin(y_raw[finite_idx]))])
        return self.space.decode(self._X_obs[best_idx]), float(y_raw[best_idx])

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
            y_arr = self._finite_y_array()
            elite_idx = np.argsort(y_arr)[: min(8, len(y_arr))]
            for k, idx in enumerate(elite_idx):
                if k * 4 < self.pool_size and int(idx) < len(obs_ref):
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
            y_raw = self._finite_y_array()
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

            seen_native = {self._config_key(x) for x in self._X_obs + picked}
            for idx in ordered_ids:
                if len(picked) >= n:
                    break
                cand = novel[idx]
                key = self._config_key(cand)
                if key in seen_native:
                    continue
                if not any(
                    float(np.max(np.abs(cand - p))) < self.min_dist for p in picked
                ):
                    picked.append(cand)
                    seen_native.add(key)

        fallback_tries = 0
        seen_native = {self._config_key(x) for x in self._X_obs + picked}
        while len(picked) < n:
            cand = self.rng.uniform(0.0, 1.0, size=self.space.dim)
            key = self._config_key(cand)
            if key not in seen_native or fallback_tries >= 32:
                picked.append(cand)
                seen_native.add(key)
                fallback_tries = 0
            else:
                fallback_tries += 1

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
