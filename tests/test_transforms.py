"""Tests for kalibrium.transforms: round-trips, Polars support, causality, and NoRIN JSU."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy.stats import kurtosis

from kalibrium.transforms import (
    ArcsinhScaler,
    CausalWindowNormalizer,
    JohnsonSUScaler,
    Log1pScaler,
    MinMaxScaler,
    PowerScaler,
    RobustScaler,
    SignedLog1pScaler,
    StandardScaler,
    TransformPipeline,
    fit_jsu_shape_slifker_shapiro,
    transform_backend,
)
from kalibrium.transforms.causal import _causal_col_numpy


def _sample_matrix(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    heavy = rng.standard_t(df=2.5, size=400) * 15.0 + 3.0
    pos = rng.lognormal(mean=1.2, sigma=0.8, size=400)
    const = np.full(400, 7.0)
    mat = np.column_stack([heavy, pos, const])
    mat[10, 0] = np.nan
    mat[25, 1] = np.nan
    return mat


@pytest.mark.parametrize(
    "scaler",
    [
        StandardScaler(),
        RobustScaler(strategy="mad"),
        RobustScaler(strategy="iqr"),
        MinMaxScaler(feature_range=(-1.0, 1.0)),
        SignedLog1pScaler(scale=5.0),
        ArcsinhScaler(center="median", scale="mad"),
        PowerScaler(method="yeo-johnson", standardize=True),
        JohnsonSUScaler(robust=True),
        JohnsonSUScaler(shape_override=(1.5, -0.3)),
    ],
)
def test_round_trip_ndarray_with_nans_and_constant(scaler) -> None:
    X = _sample_matrix()
    Z = scaler.fit_transform(X)
    assert Z.shape == X.shape
    assert np.isnan(Z[10, 0]) and np.isnan(Z[25, 1])
    assert np.all(np.isfinite(Z[~np.isnan(X)]))
    X_rec = scaler.inverse_transform(Z)
    mask = np.isfinite(X)
    np.testing.assert_allclose(X_rec[mask], X[mask], rtol=1e-5, atol=1e-5)


def test_log1p_and_boxcox_positive_round_trip() -> None:
    rng = np.random.default_rng(7)
    x = rng.lognormal(mean=0.5, sigma=0.9, size=(200, 2))
    for scaler in (Log1pScaler(), PowerScaler(method="box-cox")):
        z = scaler.fit_transform(x)
        rec = scaler.inverse_transform(z)
        np.testing.assert_allclose(rec, x, rtol=1e-5, atol=1e-5)


def test_polars_dataframe_round_trip_preserves_schema() -> None:
    df = pl.DataFrame(
        {
            "ts": [1, 2, 3, 4, 5, 6],
            "tag": ["a", "a", "b", "b", "c", "c"],
            "price": [-20.0, 0.0, 12.0, 80.0, 500.0, -5.0],
            "wind": [1.0, 3.0, 5.0, 12.0, 20.0, 7.0],
        }
    )
    pipe = TransformPipeline(
        [
            ("jsu", JohnsonSUScaler(robust=True)),
            ("std", StandardScaler()),
        ]
    )
    z_df = pipe.fit_transform(df, columns=["price", "wind"])
    assert isinstance(z_df, pl.DataFrame)
    assert z_df.columns == df.columns
    assert z_df["tag"].to_list() == df["tag"].to_list()
    assert z_df["ts"].to_list() == df["ts"].to_list()

    rec_df = pipe.inverse_transform(z_df, columns=["price", "wind"])
    np.testing.assert_allclose(
        rec_df["price"].to_numpy(), df["price"].to_numpy(), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        rec_df["wind"].to_numpy(), df["wind"].to_numpy(), rtol=1e-5, atol=1e-5
    )


def test_causal_normalizer_has_zero_future_leakage() -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(loc=10.0, scale=4.0, size=300)
    x_perturbed = x.copy()
    cutoff = 180
    x_perturbed[cutoff + 1 :] = 1e6  # massive future shock

    for robust in (False, True):
        for window in (None, 48):
            norm = CausalWindowNormalizer(
                mode="causal",
                window=window,
                min_periods=16,
                robust=robust,
                apply_arcsinh=True,
            )
            z1 = norm.fit_transform(x)
            state1 = norm.last_state_
            assert state1 is not None
            z2 = norm.transform(x_perturbed)
            np.testing.assert_allclose(
                z1[: cutoff + 1], z2[: cutoff + 1], rtol=0.0, atol=0.0, equal_nan=True
            )
            rec = norm.inverse_with_state(z1, state1)
            valid = np.isfinite(z1)
            np.testing.assert_allclose(rec[valid], x[valid], rtol=1e-6, atol=1e-6)


def test_causal_prefix_mode_round_trip() -> None:
    rng = np.random.default_rng(99)
    x = rng.normal(size=(200, 2)) * 5.0 + 20.0
    norm = CausalWindowNormalizer(mode="prefix", prefix_len=50, apply_arcsinh=True)
    z = norm.fit_transform(x)
    rec = norm.inverse_transform(z)
    np.testing.assert_allclose(rec, x, rtol=1e-6, atol=1e-6)


def test_causal_numba_matches_numpy_when_installed() -> None:
    rng = np.random.default_rng(5)
    col = rng.standard_t(df=3.0, size=150) * 10.0
    col[40] = np.nan
    norm = CausalWindowNormalizer(
        mode="causal", window=32, min_periods=10, robust=True, apply_arcsinh=True
    )
    z_active = norm.fit_transform(col)
    z_np, _, _ = _causal_col_numpy(
        col, window=32, min_periods=10, robust=True, eps=1e-8, apply_arcsinh=True
    )
    np.testing.assert_allclose(z_active, z_np, rtol=1e-10, atol=1e-10, equal_nan=True)
    assert transform_backend() in ("numba", "numpy")


def test_jsu_reduces_excess_kurtosis_on_heavy_tails() -> None:
    rng = np.random.default_rng(42)
    heavy = rng.standard_t(df=2.2, size=5000)
    delta, _eps = fit_jsu_shape_slifker_shapiro(heavy)
    assert delta < 10.0
    scaler = JohnsonSUScaler(robust=True)
    z = scaler.fit_transform(heavy)
    assert kurtosis(z) < kurtosis(heavy) * 0.25
