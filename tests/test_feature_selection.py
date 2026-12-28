"""Tests for kalibrium.feature_selection and its blind-spot fixes."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from sklearn.ensemble import RandomForestRegressor

from kalibrium.feature_selection import (
    FeatureAuditPipeline,
    GroupedPermutationImportance,
    MRMRSelector,
    RedundancyPruner,
    SageImportanceAdapter,
    TigramiteCausalSelector,
    chatterjee_backend,
    chatterjee_xi,
    load_sample_matrix,
    redundancy_matrix,
)
from kalibrium.feature_selection import redundancy as red_mod


class TestChatterjeeAndRedundancy:
    def test_chatterjee_catches_non_monotonic_quadratic_and_sine(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.uniform(-3.0, 3.0, size=600)
        y_quad = x**2
        y_sine = np.sin(2.0 * x)
        y_noise = rng.normal(size=600)

        # Spearman misses symmetric non-monotonic y = x^2, Chatterjee xi catches it.
        assert chatterjee_xi(x, y_quad) > 0.85
        assert chatterjee_xi(x, y_sine) > 0.80
        assert chatterjee_xi(x, y_noise) < 0.12

    def test_chatterjee_handles_ties_and_constants(self) -> None:
        x = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0])
        y = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
        assert 0.0 <= chatterjee_xi(x, y) <= 1.0
        assert chatterjee_xi(np.ones(8), y) == 0.0
        assert chatterjee_xi(x, np.ones(8)) == 0.0

    def test_hybrid_pruner_collapses_linear_and_nonlinear_twins(self) -> None:
        rng = np.random.default_rng(0)
        n = 500
        a = rng.uniform(-3.0, 3.0, size=n)
        a_lin = 2.0 * a + 0.05 * rng.normal(size=n)
        a_quad = a**2
        b = rng.normal(size=n)
        const = np.full(n, 7.0)
        y = 3.0 * a + 2.0 * b + 0.1 * rng.normal(size=n)
        X = np.column_stack([a, a_lin, a_quad, b, const])
        names = ["a", "a_lin", "a_quad", "b", "const"]

        pruner = RedundancyPruner(method="hybrid", threshold=0.80)
        pruner.fit(X, y, feature_names=names)
        assert pruner.report_ is not None
        assert pruner.report_.dropped_constant == ("const",)
        assert "b" in pruner.report_.kept_features
        # Linear twin and quadratic twin must be collapsed into a's cluster.
        assert len(pruner.report_.kept_features) == 2
        assert "a_lin" in pruner.report_.dropped_features
        assert "a_quad" in pruner.report_.dropped_features

        X_out, kept_names = pruner.transform(X, feature_names=names)
        assert X_out.shape == (n, 2)
        assert kept_names == list(pruner.report_.kept_features)

    def test_redundancy_matrix_shape_and_symmetry(self) -> None:
        rng = np.random.default_rng(1)
        X = rng.normal(size=(120, 4))
        mat = redundancy_matrix(X, method="hybrid")
        assert mat.shape == (4, 4)
        assert np.allclose(mat, mat.T)
        assert np.allclose(np.diag(mat), 1.0)

    def test_numba_matches_numpy_reference(self) -> None:
        if chatterjee_backend() != "numba":
            pytest.skip("numba not installed")
        rng = np.random.default_rng(42)
        a = rng.uniform(-3.0, 3.0, size=300)
        X = np.column_stack([a, a**2, np.sin(a), rng.normal(size=300)])
        mat_numba = redundancy_matrix(X, method="chatterjee", seed=7)
        saved = red_mod._NUMBA_KERNELS
        try:
            red_mod._NUMBA_KERNELS = None
            mat_numpy = redundancy_matrix(X, method="chatterjee", seed=7)
        finally:
            red_mod._NUMBA_KERNELS = saved
        assert np.allclose(mat_numba, mat_numpy, atol=1e-12)

    def test_load_sample_matrix_polars_lazy_pushdown(self) -> None:
        df = pl.DataFrame(
            {
                "x1": [float(i) for i in range(100)],
                "x2": [float(i * 2) for i in range(100)],
                "flag": [i % 2 == 0 for i in range(100)],
                "y": [None if i == 0 else float(i) for i in range(100)],
            }
        )
        X_e, y_e, cols_e = load_sample_matrix(
            df, ["x1", "x2"], "y", max_samples=20, where=pl.col("flag")
        )
        X_l, y_l, cols_l = load_sample_matrix(
            df.lazy(), ["x1", "x2"], "y", max_samples=20, where=pl.col("flag")
        )
        assert cols_e == ["x1", "x2"] == cols_l
        assert X_e.shape == (20, 2)
        assert y_e is not None and y_l is not None
        assert np.allclose(X_e, X_l)
        assert np.allclose(y_e, y_l)
        assert np.isfinite(y_e).all()


class TestMRMRSelector:
    def test_mrmr_prefers_non_redundant_signal_regression(self) -> None:
        rng = np.random.default_rng(12)
        n = 500
        x1 = rng.normal(size=n)
        x1_dup = x1 + 0.01 * rng.normal(size=n)
        x2 = rng.normal(size=n)
        noise = rng.normal(size=n)
        y = 2.0 * x1 - 1.5 * x2 + 0.1 * rng.normal(size=n)
        X = np.column_stack([x1, x1_dup, x2, noise])
        names = ["x1", "x1_dup", "x2", "noise"]

        sel = MRMRSelector(k=2, method="mid", task="regression", seed=12)
        sel.fit(X, y, feature_names=names)
        assert sel.result_ is not None
        assert "x2" in sel.result_.selected
        assert not ({"x1", "x1_dup"} <= set(sel.result_.selected))
        assert "noise" in sel.result_.dropped

    def test_mrmr_classification_and_protected(self) -> None:
        rng = np.random.default_rng(3)
        n = 400
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        noise = rng.normal(size=n)
        y = (x1 + x2 > 0).astype(int)
        X = np.column_stack([x1, x2, noise])
        names = ["x1", "x2", "noise"]

        sel = MRMRSelector(
            k=2, method="miq", task="classification", protected=("noise",)
        )
        sel.fit(X, y, feature_names=names)
        assert sel.result_ is not None
        assert "noise" in sel.result_.selected


class TestGroupedPermutationAndSynergy:
    def test_grouped_permutation_fixes_correlated_twin_dilution(self) -> None:
        rng = np.random.default_rng(5)
        n = 400
        base = rng.normal(size=n)
        twin = base + 1e-4 * rng.normal(size=n)
        noise = rng.normal(size=n)
        y = 5.0 * base + 0.05 * rng.normal(size=n)
        X = np.column_stack([base, twin, noise])
        names = ["base", "twin", "noise"]

        # Exact split predictor uses BOTH twins equally: permuting either alone only
        # hits half its signal; permuting the cluster hits the full signal.
        def _split_predict(m: np.ndarray) -> np.ndarray:
            return 2.5 * m[:, 0] + 2.5 * m[:, 1]

        def _mae(yt: np.ndarray, yp: np.ndarray) -> float:
            return float(np.mean(np.abs(yt - yp)))

        imp = GroupedPermutationImportance(
            _split_predict,
            _mae,
            greater_is_better=False,
            n_repeats=8,
            block_size=16,
            seed=5,
        )
        imp.fit(
            X,
            y,
            feature_names=names,
            groups={"signal_cluster": ("base", "twin"), "noise": ("noise",)},
        )
        by_name = {r.name: r for r in imp.rows_}
        assert by_name["signal_cluster"].is_signal is True
        assert by_name["signal_cluster"].mean_delta > 4.0
        assert by_name["noise"].is_signal is False
        assert abs(by_name["noise"].mean_delta) < 1e-6

    def test_pipeline_warns_when_mrmr_drops_synergistic_xor_feature(self) -> None:
        rng = np.random.default_rng(9)
        n = 600
        a = rng.integers(0, 2, size=n).astype(np.float64)
        b = rng.integers(0, 2, size=n).astype(np.float64)
        weak = rng.normal(size=n)
        y = np.logical_xor(a > 0.5, b > 0.5).astype(np.float64) + 0.02 * rng.normal(
            size=n
        )
        X = np.column_stack([a, b, weak])
        names = ["a", "b", "weak"]

        rf = RandomForestRegressor(n_estimators=40, max_depth=4, random_state=9)
        rf.fit(X[:400], y[:400])

        pipe = FeatureAuditPipeline(
            pruner=RedundancyPruner(method="hybrid", threshold=0.9),
            selector=MRMRSelector(k=1, method="mid", task="regression", seed=9),
            importance=GroupedPermutationImportance(
                rf.predict,
                lambda yt, yp: float(np.mean((yt - yp) ** 2)),
                greater_is_better=False,
                n_repeats=6,
                seed=9,
            ),
        )
        report = pipe.run(
            X[:400],
            y[:400],
            feature_names=names,
            X_eval=X[400:],
            y_eval=y[400:],
        )
        assert report.selection is not None
        assert len(report.selection.selected) == 1
        # The dropped XOR partner still carries massive model importance -> warning!
        assert any("SYNERGY_WARNING" in w for w in report.warnings)


class TestOptionalAdapters:
    def test_sage_adapter_fails_cleanly_when_extra_missing(self) -> None:
        pytest.importorskip("numpy")
        adapter = SageImportanceAdapter(model=lambda x: np.zeros(len(x)))
        try:
            adapter._import_sage()
        except ImportError as exc:
            assert "feature-selection" in str(exc)

    def test_tigramite_guards_max_vars_and_missing_extra(self) -> None:
        sel = TigramiteCausalSelector(target_col="y", min_lag=2, max_lag=6, max_vars=3)
        X = np.zeros((50, 4))
        with pytest.raises(ValueError, match="max_vars=3"):
            sel.fit(X, feature_names=["a", "b", "c", "y"])

        try:
            sel._import_tigramite()
        except ImportError as exc:
            assert "causal" in str(exc)
