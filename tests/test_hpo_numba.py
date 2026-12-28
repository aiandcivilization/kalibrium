"""Regression tests for kalibrium.hpo (Numba path, NaN safety, native dedupe, Cholesky jitter)."""

from __future__ import annotations

import numpy as np

from kalibrium.hpo import HEBOOptimizer, HpoParam, ParameterSpace
from kalibrium.hpo._base import HAS_NUMBA
from kalibrium.hpo.gp import _Matern52GP


def _gbdt_space() -> ParameterSpace:
    return ParameterSpace(
        [
            HpoParam("learning_rate", 0.01, 0.2, scale="log", default=0.05),
            HpoParam("num_leaves", 15, 127, scale="int", default=47),
            HpoParam("min_child_samples", 10, 200, scale="int", default=60),
            HpoParam("reg_lambda", 0.1, 30.0, scale="log", default=5.0),
            HpoParam("colsample_bytree", 0.4, 1.0, scale="linear", default=0.75),
            HpoParam("subsample", 0.5, 1.0, scale="linear", default=0.85),
            HpoParam("n_estimators", 150, 1000, scale="int", default=450),
        ]
    )


def _toy(cfg: dict[str, float | int]) -> float:
    return (
        (np.log(float(cfg["learning_rate"])) - np.log(0.03)) ** 2
        + ((float(cfg["num_leaves"]) - 31.0) / 40.0) ** 2
        + ((float(cfg["min_child_samples"]) - 80.0) / 80.0) ** 2
        + 0.1 * float(cfg["reg_lambda"]) / 30.0
    )


def test_hebo_numba_and_numpy_paths_run_cleanly() -> None:
    space = _gbdt_space()
    for force_np in (False, True):
        opt = HEBOOptimizer(space, n_init=6, seed=42, force_numpy=force_np)
        init = opt.ask(6)
        opt.tell(init, [_toy(c) for c in init])
        for _ in range(4):
            nxt = opt.ask(1)[0]
            opt.tell([nxt], [_toy(nxt)])
        assert opt.n_observations == 10
        assert np.isfinite(opt.best_score)


def test_hebo_handles_nan_and_inf_scores() -> None:
    space = ParameterSpace(
        [
            HpoParam("x", 0.0, 1.0, scale="linear"),
            HpoParam("y", 1, 10, scale="int"),
        ]
    )
    opt = HEBOOptimizer(space, n_init=6, seed=7, force_numpy=not HAS_NUMBA)
    cfgs = opt.ask(6)
    opt.tell(cfgs, [1.5, float("nan"), 0.4, float("inf"), 1.2, float("-inf")])
    best_cfg, best_score = opt.best()
    assert best_score == 0.4
    assert best_cfg == cfgs[2]
    nxt = opt.ask(2)
    assert len(nxt) == 2


def test_hebo_deduplicates_in_native_int_space() -> None:
    space = ParameterSpace([HpoParam("depth", 1, 5, scale="int")])
    opt = HEBOOptimizer(space, n_init=4, seed=1, force_numpy=True)
    cfgs = opt.ask(4)
    seen = {c["depth"] for c in cfgs}
    # All 4 init points should map to distinct integers in [1, 5] when feasible.
    assert len(seen) >= 3
    opt.tell(cfgs, [float(c["depth"]) for c in cfgs])
    nxt = opt.ask(1)[0]
    if len(seen) < 5:
        assert nxt["depth"] not in seen


def test_gp_cholesky_handles_duplicate_rows() -> None:
    gp = _Matern52GP(seed=0, force_numpy=True)
    U = np.tile(np.array([[0.25, 0.5, 0.75]]), (6, 1))
    y = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    gp.fit(U, y, n_restarts=1, n_steps=5)
    mean, std = gp.predict(U[:2])
    assert np.all(np.isfinite(mean))
    assert np.all(np.isfinite(std))
