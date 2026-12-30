"""Unit tests for EnsembleDecomposer, HSICLassoSelector, and DualTargetFeatureSelector."""

from __future__ import annotations

import numpy as np

from kalibrium.feature_selection import (
    DualTargetFeatureSelector,
    EnsembleDecomposer,
    HSICLassoSelector,
)


class TestEnsembleDecomposer:
    def test_identifies_accurate_member_and_spread_uncertainty(self) -> None:
        rng = np.random.default_rng(7)
        n = 1200
        truth = rng.normal(0.0, 10.0, size=n)
        # Member A (ecmwf) is very accurate; Member B (gfs) is biased & noisy;
        # Member C tracks uncertainty magnitude (heteroscedastic spread).
        m_a = truth + rng.normal(0.0, 1.0, size=n)
        m_b = truth + rng.normal(0.0, 5.0, size=n)
        shock = rng.uniform(0.5, 4.0, size=n)
        y = truth + rng.normal(0.0, shock, size=n)
        m_c = truth + rng.normal(0.0, 2.5 * shock, size=n)

        dec = EnsembleDecomposer(mu_threshold=0.04, sigma_threshold=0.08, include_anomalies=True)
        feats = dec.fit_transform({"ecmwf": m_a, "gfs": m_b, "spread_member": m_c}, y, prefix="nwp")

        assert dec.report_ is not None
        assert dec.report_.base_r2_mean_only > 0.70
        assert dec.weights_["ecmwf"] > dec.weights_["gfs"]
        assert dec.report_.spread_sigma_corr > 0.15
        assert "ecmwf" in dec.report_.keep_for_mu
        assert "nwp_mean" in feats and "nwp_weighted_mean" in feats
        assert "nwp_std" in feats and "nwp_iqr" in feats and "nwp_skew" in feats
        assert feats["nwp_weighted_mean"].shape == (n,)
        assert np.isclose(sum(dec.weights_.values()), 1.0, atol=1e-4)

    def test_transform_drops_redundant_deviations(self) -> None:
        rng = np.random.default_rng(0)
        n = 300
        base = rng.normal(size=n)
        y = base + rng.normal(0.0, 0.2, size=n)
        members = {"m1": base + rng.normal(0.0, 0.01, size=n), "m2": base + rng.normal(0.0, 0.01, size=n)}
        dec = EnsembleDecomposer(mu_threshold=0.5, sigma_threshold=0.5)
        feats = dec.fit_transform(members, y, prefix="ens", only_kept_deviations=True)
        assert "ens_dev_m1" not in feats
        assert "ens_dev_m2" not in feats
        assert "ens_mean" in feats


class TestHSICLassoSelector:
    def test_captures_nonlinear_signals_and_ignores_noise(self) -> None:
        rng = np.random.default_rng(11)
        n = 350
        x_quad = rng.uniform(-2.5, 2.5, size=n)
        x_sin = rng.uniform(-3.0, 3.0, size=n)
        x_twin = x_quad + rng.normal(0.0, 0.02, size=n)
        x_noise1 = rng.normal(size=n)
        x_noise2 = rng.normal(size=n)
        y = (x_quad**2) + 2.0 * np.sin(2.0 * x_sin) + 0.05 * rng.normal(size=n)

        X = np.column_stack([x_quad, x_sin, x_twin, x_noise1, x_noise2])
        names = ["quad", "sine", "twin", "noise1", "noise2"]

        sel = HSICLassoSelector(k=2, alpha=0.05, max_samples=300)
        X_out, kept = sel.fit(X, y, feature_names=names).transform(X, feature_names=names)

        assert X_out.shape == (n, 2)
        assert "sine" in kept
        assert ("quad" in kept) or ("twin" in kept)
        assert "noise1" not in kept and "noise2" not in kept


class TestDualTargetFeatureSelector:
    def test_separates_location_and_dispersion_features_mrmr_and_hsic(self) -> None:
        rng = np.random.default_rng(23)
        n = 800
        x_mu = rng.normal(size=n)
        x_sig = rng.uniform(0.5, 4.0, size=n)
        x_noise = rng.normal(size=n)
        # x_mu drives the mean; x_sig drives ONLY the variance (heteroscedastic spread).
        y = 5.0 * x_mu + rng.normal(0.0, x_sig, size=n)
        X = np.column_stack([x_mu, x_sig, x_noise])
        names = ["loc_driver", "spread_driver", "noise"]

        for kind in ("mrmr", "hsic_lasso"):
            sel = DualTargetFeatureSelector(
                k_mu=1, k_sigma=1, selector=kind, alpha=0.001, max_samples=350
            )
            sel.fit(X, y, feature_names=names)
            assert sel.result_ is not None
            assert sel.result_.mu_selected == ("loc_driver",)
            assert sel.result_.sigma_selected == ("spread_driver",)
            assert set(sel.result_.combined_selected) == {"loc_driver", "spread_driver"}
            X_comb, comb_names = sel.transform(X, feature_names=names, target="combined")
            assert X_comb.shape == (n, 2)
            assert comb_names == list(sel.result_.combined_selected)
