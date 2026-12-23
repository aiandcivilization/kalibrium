"""Framework-free early stopping following Lightning's evaluation order.

One call to :meth:`EarlyStopping.update` evaluates the criteria in this order and
stops at the first match:

1. the monitored value is not finite (``check_finite``; when disabled the value
   counts as a non-improvement);
2. ``stopping_threshold`` is reached in the improving direction;
3. ``divergence_threshold`` is crossed in the worsening direction;
4. the value improves the best score by more than ``min_delta`` (else wait);
5. ``wait_count`` reaches ``patience``.

The object is a plain Python class: it can drive a PyTorch loop, a scikit-learn
partial-fit loop, or only record a GBDT ``best_iteration``. ``state_dict()`` and
``load_state_dict()`` make a resumed run continue the same counter.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

MODES = ("min", "max")
_PATIENCE_KEYS = (
    "patience",
    "patience_epochs",
    "early_stopping_rounds",
    "n_iter_no_change",
)
_MONITOR_KEYS = ("monitor", "metric", "eval_metric")
_MIN_DELTA_KEYS = ("min_delta", "min_delta_ratio")


class StopReason(StrEnum):
    """Why the training loop stopped."""

    NON_FINITE = "non_finite"
    STOPPING_THRESHOLD = "stopping_threshold"
    DIVERGENCE_THRESHOLD = "divergence_threshold"
    PATIENCE = "patience"


@dataclass(frozen=True)
class StopDecision:
    """Outcome of one :meth:`EarlyStopping.update` call."""

    stop: bool
    improved: bool
    reason: StopReason | None = None

    def __str__(self) -> str:
        return f"stop={self.stop} improved={self.improved} reason={self.reason}"


class EarlyStopping:
    """Track a monitored metric and decide when to stop training.

    Args:
        monitor: Metric name, informational only (also used by the GBDT helpers).
        mode: ``"min"`` for a loss, ``"max"`` for a score.
        patience: Number of consecutive non-improving evaluations tolerated.
        min_delta: Strict margin by which a value must beat the best score.
        check_finite: Stop on NaN or infinity.
        stopping_threshold: Stop as soon as the metric is at least this good.
        divergence_threshold: Stop as soon as the metric is this bad.
    """

    def __init__(
        self,
        monitor: str,
        mode: str = "min",
        patience: int = 10,
        min_delta: float = 0.0,
        check_finite: bool = True,
        stopping_threshold: float | None = None,
        divergence_threshold: float | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if patience < 0:
            raise ValueError(f"patience must be >= 0, got {patience}")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}")
        self.monitor = monitor
        self.mode = mode
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.check_finite = bool(check_finite)
        self.stopping_threshold = _optional_float(stopping_threshold)
        self.divergence_threshold = _optional_float(divergence_threshold)
        self.best_score: float | None = None
        self.best_step: int | None = None
        self.wait_count = 0
        self.stopped = False
        self.stop_reason: StopReason | None = None

    # -- update ------------------------------------------------------------
    def update(self, value: float, step: int) -> StopDecision:
        """Evaluate one value and return the stop decision."""
        current = float(value)
        position = int(step)
        if self.stopped:
            return StopDecision(True, False, self.stop_reason)
        if not math.isfinite(current):
            if self.check_finite:
                return self._stop(StopReason.NON_FINITE, improved=False)
            return self._wait_for_patience()
        if self._reached_stopping_threshold(current):
            improved = self._is_better(current, self.best_score)
            if improved:
                self.best_score = current
                self.best_step = position
            self.wait_count = 0
            return self._stop(StopReason.STOPPING_THRESHOLD, improved=improved)
        if self._crossed_divergence_threshold(current):
            return self._stop(StopReason.DIVERGENCE_THRESHOLD, improved=False)
        if self._is_better(current, self.best_score):
            self.best_score = current
            self.best_step = position
            self.wait_count = 0
            return StopDecision(False, True, None)
        return self._wait_for_patience()

    def _wait_for_patience(self) -> StopDecision:
        """Count one non-improving (or unusable) evaluation."""
        self.wait_count += 1
        if self.wait_count >= self.patience:
            return self._stop(StopReason.PATIENCE, improved=False)
        return StopDecision(False, False, None)

    def _stop(self, reason: StopReason, improved: bool) -> StopDecision:
        """Record and return a stopping decision."""
        self.stopped = True
        self.stop_reason = reason
        return StopDecision(True, improved, reason)

    # -- criteria ----------------------------------------------------------
    def _is_better(self, current: float, reference: float | None) -> bool:
        """Strict improvement, with ``min_delta`` as the significance margin."""
        if reference is None:
            return True
        if self.mode == "min":
            return current < reference - self.min_delta
        return current > reference + self.min_delta

    def _reached_stopping_threshold(self, current: float) -> bool:
        """True when the metric crossed ``stopping_threshold`` in the good direction."""
        if self.stopping_threshold is None:
            return False
        if self.mode == "min":
            return current < self.stopping_threshold
        return current > self.stopping_threshold

    def _crossed_divergence_threshold(self, current: float) -> bool:
        """True when the metric crossed ``divergence_threshold`` in the bad direction."""
        if self.divergence_threshold is None:
            return False
        if self.mode == "min":
            return current > self.divergence_threshold
        return current < self.divergence_threshold

    # -- persistence -------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Everything needed to resume the counter in another process."""
        return {
            "monitor": self.monitor,
            "mode": self.mode,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "check_finite": self.check_finite,
            "stopping_threshold": self.stopping_threshold,
            "divergence_threshold": self.divergence_threshold,
            "best_score": self.best_score,
            "best_step": self.best_step,
            "wait_count": self.wait_count,
            "stopped": self.stopped,
            "stop_reason": None if self.stop_reason is None else str(self.stop_reason),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a dict produced by :meth:`state_dict`."""
        required = ("monitor", "mode", "patience", "min_delta")
        missing = [key for key in required if key not in state]
        if missing:
            raise ValueError(f"state_dict is missing {missing}")
        self.__init__(
            monitor=str(state["monitor"]),
            mode=str(state["mode"]),
            patience=int(state["patience"]),
            min_delta=float(state["min_delta"]),
            check_finite=bool(state.get("check_finite", True)),
            stopping_threshold=_optional_float(state.get("stopping_threshold")),
            divergence_threshold=_optional_float(state.get("divergence_threshold")),
        )
        self.best_score = _optional_float(state.get("best_score"))
        self.best_step = (
            None if state.get("best_step") is None else int(state["best_step"])
        )
        self.wait_count = int(state.get("wait_count", 0))
        self.stopped = bool(state.get("stopped", False))
        reason = state.get("stop_reason")
        self.stop_reason = None if reason is None else StopReason(str(reason))


# ---------------------------------------------------------------------------
# GBDT wiring
# ---------------------------------------------------------------------------
def early_stopping_from_config(cfg: Mapping[str, Any]) -> EarlyStopping:
    """Build an :class:`EarlyStopping` from a ``training.early_stopping`` block."""
    block = _early_stopping_block(cfg)
    return EarlyStopping(
        monitor=str(_setting(block, _MONITOR_KEYS) or "metric"),
        mode=str(_setting(block, ("mode",)) or "min"),
        patience=_int_setting(block, _PATIENCE_KEYS, 10),
        min_delta=_float_setting(block, _MIN_DELTA_KEYS, 0.0),
        check_finite=bool(_setting(block, ("check_finite",)) is not False),
        stopping_threshold=_optional_float(_setting(block, ("stopping_threshold",))),
        divergence_threshold=_optional_float(
            _setting(block, ("divergence_threshold",))
        ),
    )


def catboost_early_stopping_params(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Map the config block to CatBoost model params.

    ``od_type`` is ``"IncToDec"`` when a ``divergence_threshold`` is configured
    and ``"Iter"`` otherwise; ``od_wait`` is the patience and the best iteration
    is always restored. ``eval_metric`` is added when a monitor is configured.
    """
    block = _early_stopping_block(cfg)
    params: dict[str, Any] = {
        "od_type": "IncToDec"
        if _setting(block, ("divergence_threshold",)) is not None
        else "Iter",
        "od_wait": _int_setting(block, _PATIENCE_KEYS, 10),
        "use_best_model": True,
    }
    monitor = _setting(block, _MONITOR_KEYS)
    if monitor is not None:
        params["eval_metric"] = str(monitor)
    return params


def lightgbm_early_stopping_params(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Map the config block to LightGBM ``fit``/``train`` kwargs."""
    block = _early_stopping_block(cfg)
    params: dict[str, Any] = {
        "early_stopping_rounds": _int_setting(block, _PATIENCE_KEYS, 10),
        "min_delta": _float_setting(block, _MIN_DELTA_KEYS, 0.0),
    }
    monitor = _setting(block, _MONITOR_KEYS)
    if monitor is not None:
        params["metric"] = str(monitor)
    return params


def xgboost_early_stopping_params(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Map the config block to XGBoost ``fit`` kwargs.

    XGBoost has no ``min_delta``: a configured margin is silently dropped.
    """
    block = _early_stopping_block(cfg)
    params: dict[str, Any] = {
        "early_stopping_rounds": _int_setting(block, _PATIENCE_KEYS, 10)
    }
    monitor = _setting(block, _MONITOR_KEYS)
    if monitor is not None:
        params["eval_metric"] = str(monitor)
    return params


# ---------------------------------------------------------------------------
# config helpers
# ---------------------------------------------------------------------------
def _early_stopping_block(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    """Accept either the whole training config or the ``early_stopping`` sub-block."""
    block = cfg.get("early_stopping", cfg) if isinstance(cfg, Mapping) else None
    return block if isinstance(block, Mapping) else {}


def _setting(block: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    """First configured value among ``keys``."""
    for key in keys:
        if key in block and block[key] is not None:
            return block[key]
    return None


def _int_setting(block: Mapping[str, Any], keys: tuple[str, ...], default: int) -> int:
    """Integer setting with alias lookup and validation."""
    value = _setting(block, keys)
    if value is None:
        return default
    patience = int(value)
    if patience < 0:
        raise ValueError(f"{keys[0]} must be >= 0, got {patience}")
    return patience


def _float_setting(
    block: Mapping[str, Any], keys: tuple[str, ...], default: float
) -> float:
    """Float setting with alias lookup."""
    value = _setting(block, keys)
    return default if value is None else float(value)


def _optional_float(value: Any) -> float | None:
    """``None`` stays ``None``, anything else becomes a float."""
    return None if value is None else float(value)
