"""Parity and regression tests for shared optional Numba kernels."""

from __future__ import annotations

import numpy as np
import pytest

from kalibrium import _numba_kernels as nk
from kalibrium.bootstrap_stats import metrics_from_confusion
from kalibrium.calibration import _bin_stats
from kalibrium.metrics import pinball_loss, winkler_score


def _require_numba() -> dict:
    kernels = nk.get_kernels()
    if kernels is None:
        pytest.skip("numba not installed")
    return kernels


def test_pinball_and_winkler_parity() -> None:
    kernels = _require_numba()
    rng = np.random.default_rng(7)
    y = rng.normal(50.0, 20.0, size=5000)
    lo = y - np.abs(rng.normal(10.0, 5.0, size=5000))
    hi = y + np.abs(rng.normal(10.0, 5.0, size=5000))
    alpha = 0.2
    q = 0.9

    # Pinball parity
    nb_pb = float(kernels["pinball_loss_nb"](y, hi, q))
    np_pb = float(np.mean(np.maximum(q * (y - hi), (q - 1.0) * (y - hi))))
    assert nb_pb == pytest.approx(np_pb, abs=1e-12)
    assert pinball_loss(y, hi, q) == pytest.approx(np_pb, abs=1e-12)

    # Winkler parity
    nb_wk = float(kernels["winkler_score_nb"](y, lo, hi, alpha))
    np_wk = float(
        np.mean(
            (hi - lo)
            + (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
        )
    )
    assert nb_wk == pytest.approx(np_wk, abs=1e-12)
    assert winkler_score(y, lo, hi, alpha) == pytest.approx(np_wk, abs=1e-12)


def test_confusion_bootstrap_all_metrics_parity() -> None:
    kernels = _require_numba()
    rng = np.random.default_rng(11)
    mats = rng.integers(0, 40, size=(30, 4, 4)).astype(np.float64)
    # Include an edge case with an empty row/col.
    mats[0, 3, :] = 0.0
    mats[0, :, 3] = 0.0
    labels = ["a", "b", "c", "d"]

    for metric, code in nk.METRIC_CODES.items():
        nb_vals = kernels["confusion_metric_batch_nb"](mats, code)
        np_vals = np.array([metrics_from_confusion(m, labels)[metric] for m in mats])
        assert np.allclose(nb_vals, np_vals, atol=1e-12), f"mismatch on {metric}"


def test_bin_stats_parity_including_empty_and_boundary() -> None:
    kernels = _require_numba()
    rng = np.random.default_rng(3)
    scores = np.concatenate([[0.0, 0.5, 1.0], rng.uniform(0.0, 1.0, size=2000)])
    correct = rng.integers(0, 2, size=scores.size).astype(np.float64)
    edges = np.linspace(0.0, 1.0, 11)

    c_nb, a_nb, f_nb = kernels["bin_stats_nb"](scores, correct, edges)
    saved = nk._CACHE
    try:
        nk._CACHE = None
        c_np, a_np, f_np = _bin_stats(scores, correct, edges)
    finally:
        nk._CACHE = saved
    assert np.allclose(c_nb, c_np, atol=1e-12)
    assert np.allclose(a_nb, a_np, atol=1e-12, equal_nan=True)
    assert np.allclose(f_nb, f_np, atol=1e-12, equal_nan=True)


def test_rolling_conformal_cqr_causal_and_night_zero() -> None:
    kernels = _require_numba()
    n = 300
    day_mask = np.array(
        [(i % 24) >= 8 and (i % 24) <= 18 for i in range(n)], dtype=np.bool_
    )
    rng = np.random.default_rng(1)
    y = np.where(day_mask, 100.0 + rng.normal(0.0, 15.0, size=n), 0.0)
    lo = np.where(day_mask, 95.0, 0.0)
    hi = np.where(day_mask, 105.0, 0.0)

    out_lo, out_hi = kernels["rolling_conformal_cqr_nb"](y, lo, hi, day_mask, 96, 0.2)
    assert np.all(out_lo[~day_mask] == 0.0)
    assert np.all(out_hi[~day_mask] == 0.0)
    assert np.all(out_lo <= out_hi)
    # Perturbing future target must NOT change earlier calibrated bands (strict causality).
    y_mod = y.copy()
    y_mod[200:] += 9999.0
    out_lo2, out_hi2 = kernels["rolling_conformal_cqr_nb"](
        y_mod, lo, hi, day_mask, 96, 0.2
    )
    assert np.allclose(out_lo[:200], out_lo2[:200])
    assert np.allclose(out_hi[:200], out_hi2[:200])
