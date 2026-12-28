"""Tests for kalibrium.eval.significance (paired tests, DM-HAC, Holm/BH)."""

from __future__ import annotations

import numpy as np
import pytest

from kalibrium.eval import significance
from kalibrium.significance import MultipleTestingAdjuster, PairedSignificanceTester


def test_namespace_export() -> None:
    assert hasattr(significance, "PairedSignificanceTester")
    assert hasattr(significance, "MultipleTestingAdjuster")


def test_paired_improvement_detected_for_loss() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(10.0, 1.0, size=200)
    b = a - 0.8 + rng.normal(0.0, 0.4, size=200)
    tester = PairedSignificanceTester(level=0.95, seed=7, higher_is_better=False)
    res_all = tester.compare_all(a, b, horizon=1, n_resamples=500, name="model_b_vs_a")
    assert set(res_all) >= {
        "paired_t",
        "wilcoxon",
        "paired_permutation",
        "paired_bootstrap",
        "diebold_mariano",
    }
    for res in res_all.values():
        assert res.delta < 0.0
        assert res.significant is True
        assert res.verdict == "b_better"
        assert res.p_value < 0.05


def test_diebold_mariano_hac_widens_se_on_autocorrelated_diff() -> None:
    rng = np.random.default_rng(42)
    n = 300
    eps = rng.normal(0.0, 1.0, size=n)
    d = np.empty(n)
    d[0] = eps[0]
    for t in range(1, n):
        d[t] = 0.8 * d[t - 1] + eps[t]
    a = np.zeros(n)
    b = d
    tester = PairedSignificanceTester(higher_is_better=False)
    naive = tester.paired_t(a, b)
    dm = tester.diebold_mariano(a, b, horizon=6, small_sample=True)
    # HAC standard error must exceed naive i.i.d. SE under strong positive autocorrelation.
    assert dm.se > naive.se * 1.5


def test_zero_difference_is_inconclusive() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    tester = PairedSignificanceTester(higher_is_better=False)
    for res in tester.compare_all(a, a, n_resamples=200).values():
        assert res.delta == 0.0
        assert res.significant is False
        assert res.verdict == "inconclusive"


def test_cluster_bootstrap_and_permutation() -> None:
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(10), 20)
    group_shifts = rng.normal(-0.5, 0.2, size=10)
    a = rng.normal(5.0, 1.0, size=200)
    b = a + np.repeat(group_shifts, 20)
    tester = PairedSignificanceTester(seed=1, higher_is_better=False)
    boot = tester.bootstrap(a, b, groups=groups, n_boot=500)
    perm = tester.permutation(a, b, groups=groups, n_perm=500)
    assert boot.n_units == 10
    assert perm.n_units == 10
    assert boot.significant is True
    assert perm.p_value < 0.05


def test_holm_and_bh_exact_adjusted_p_values() -> None:
    pvals = [0.01, 0.04, 0.03, 0.20]
    holm = MultipleTestingAdjuster("holm", alpha=0.05).adjust_p_values(pvals)
    bh = MultipleTestingAdjuster("bh", alpha=0.05).adjust_p_values(pvals)
    # Holm: sorted [0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.09(monotone), 0.20*1=0.20]
    assert np.allclose(holm, [0.04, 0.09, 0.09, 0.20])
    # BH: sorted [0.01*4/1=0.04, 0.03*4/2=0.06->min(0.0533)=0.0533, 0.04*4/3=0.0533, 0.20]
    assert np.allclose(bh, [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.20])


def test_adjust_comparisons_filters_false_positives() -> None:
    tester = PairedSignificanceTester(higher_is_better=False)
    rng = np.random.default_rng(11)
    a = rng.normal(0.0, 1.0, size=100)
    c1 = tester.paired_t(a, a - 0.8, name="real")
    c2 = tester.paired_t(a, a + rng.normal(0.0, 1.0, size=100), name="noise")
    out = MultipleTestingAdjuster("holm", alpha=0.05).adjust([c1, c2])
    assert out.rejected == (True, False)
    assert out.to_dict()["n_rejected"] == 1


def test_invalid_inputs_raise() -> None:
    tester = PairedSignificanceTester()
    with pytest.raises(ValueError):
        tester.paired_t([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        tester.diebold_mariano([1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        MultipleTestingAdjuster("holm").adjust_p_values([1.5])
