"""Hyperparameter specification and normalised search space."""

from __future__ import annotations

from kalibrium.hpo._base import *  # noqa: F403


# ---------------------------------------------------------------------------
# Search space definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HpoParam:
    """Single bounded hyperparameter with optional log or integer warping."""

    name: str
    low: float
    high: float
    scale: ScaleKind = "linear"
    default: float | int | None = None

    def __post_init__(self) -> None:
        if self.low >= self.high:
            raise ValueError(
                f"{self.name}: low ({self.low}) must be < high ({self.high})"
            )
        if self.scale == "log" and self.low <= 0.0:
            raise ValueError(
                f"{self.name}: log scale requires low > 0 (got {self.low})"
            )
        if self.scale not in ("linear", "log", "int"):
            raise ValueError(f"{self.name}: unsupported scale {self.scale!r}")

    def encode(self, value: float | int) -> float:
        """Map a native parameter value into the unit interval ``[0, 1]``."""
        v = float(value)
        if self.scale == "log":
            lo, hi = math.log(self.low), math.log(self.high)
            u = (math.log(max(v, 1e-300)) - lo) / (hi - lo)
        else:
            u = (v - self.low) / (self.high - self.low)
        return float(min(1.0, max(0.0, u)))

    def decode(self, u: float) -> float | int:
        """Map a unit coordinate ``u in [0, 1]`` back to native scale."""
        clipped = float(min(1.0, max(0.0, u)))
        if self.scale == "log":
            lo, hi = math.log(self.low), math.log(self.high)
            return float(math.exp(lo + clipped * (hi - lo)))
        val = self.low + clipped * (self.high - self.low)
        if self.scale == "int":
            return int(round(val))
        return float(val)


class ParameterSpace:
    """Ordered collection of :class:`HpoParam` bounds with unit-cube codecs."""

    def __init__(self, params: Sequence[HpoParam]) -> None:
        if not params:
            raise ValueError("ParameterSpace requires at least one parameter")
        names = [p.name for p in params]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate parameter names in ParameterSpace")
        self.params: tuple[HpoParam, ...] = tuple(params)

    @property
    def dim(self) -> int:
        return len(self.params)

    def encode(self, config: Mapping[str, float | int]) -> FloatArray:
        return np.array(
            [p.encode(config[p.name]) for p in self.params], dtype=np.float64
        )

    def encode_batch(self, configs: Sequence[Mapping[str, float | int]]) -> FloatArray:
        if not configs:
            return np.empty((0, self.dim), dtype=np.float64)
        return np.vstack([self.encode(cfg) for cfg in configs])

    def decode(self, u: FloatArray) -> dict[str, float | int]:
        return {p.name: p.decode(float(u[i])) for i, p in enumerate(self.params)}

    def decode_batch(self, U: FloatArray) -> list[dict[str, float | int]]:
        return [self.decode(row) for row in U]
