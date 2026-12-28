"""Base protocol, NumPy/Polars conversion helpers, and optional Numba kernels."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Self, overload

import numpy as np
import polars as pl

from kalibrium.transforms._kernels import get_transform_kernels

MAD_SCALE_NORMAL = 1.482602218505602  # 1 / Phi^{-1}(0.75)


def transform_backend() -> Literal["numba", "numpy"]:
    """Return ``'numba'`` when compiled transform kernels are active, else ``'numpy'``."""
    return "numba" if get_transform_kernels() is not None else "numpy"


@dataclass(frozen=True, slots=True)
class MatrixEnvelope:
    """Metadata describing the caller's original container for round-tripping."""

    kind: Literal["ndarray_1d", "ndarray_2d", "polars"]
    col_names: tuple[str, ...]
    original_frame: pl.DataFrame | None = None


def to_matrix(
    data: np.ndarray | pl.DataFrame,
    columns: Sequence[str] | None = None,
) -> tuple[np.ndarray, MatrixEnvelope]:
    """Convert a NumPy array or Polars DataFrame into a float64 2D matrix."""
    if isinstance(data, pl.DataFrame):
        if columns is None:
            selected = tuple(
                name for name, dtype in data.schema.items() if dtype.is_numeric()
            )
        else:
            selected = tuple(columns)
            missing = [c for c in selected if c not in data.columns]
            if missing:
                raise ValueError(f"Missing column(s) in DataFrame: {missing}")
        if not selected:
            raise ValueError("No numeric columns selected for transformation.")
        mat = data.select(list(selected)).to_numpy().astype(np.float64, copy=True)
        return mat, MatrixEnvelope(kind="polars", col_names=selected, original_frame=data)

    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        names = tuple(columns) if columns is not None else ("x0",)
        return arr[:, None], MatrixEnvelope(kind="ndarray_1d", col_names=names)
    if arr.ndim == 2:
        names = (
            tuple(columns)
            if columns is not None
            else tuple(f"x{i}" for i in range(arr.shape[1]))
        )
        if len(names) != arr.shape[1]:
            raise ValueError(
                f"Expected {arr.shape[1]} column names, got {len(names)}."
            )
        return arr, MatrixEnvelope(kind="ndarray_2d", col_names=names)
    raise ValueError(f"Expected 1D or 2D array or Polars DataFrame, got shape {arr.shape}.")


def from_matrix(
    mat: np.ndarray,
    envelope: MatrixEnvelope,
) -> np.ndarray | pl.DataFrame:
    """Restore a transformed float64 matrix back into the caller's container type."""
    if envelope.kind == "ndarray_1d":
        return mat[:, 0]
    if envelope.kind == "ndarray_2d":
        return mat
    assert envelope.original_frame is not None
    updates = [
        pl.Series(name=name, values=mat[:, j], dtype=pl.Float64)
        for j, name in enumerate(envelope.col_names)
    ]
    return envelope.original_frame.with_columns(updates)


def safe_scale(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Replace zero or non-finite scale estimates with ``1.0`` to avoid NaN/inf."""
    arr = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(arr) & (np.abs(arr) > eps), arr, 1.0)


def check_fitted(is_fitted: bool, cls_name: str) -> None:
    """Raise ``RuntimeError`` when transforming before ``fit()``."""
    if not is_fitted:
        raise RuntimeError(f"{cls_name} must be fitted before calling transform/inverse_transform.")


class BaseScaler(ABC):
    """Abstract leak-free scaler supporting NumPy arrays and Polars DataFrames."""

    def __init__(self) -> None:
        self.feature_names_: tuple[str, ...] = ()
        self._is_fitted = False

    def _require_fitted(self) -> None:
        check_fitted(self._is_fitted, type(self).__name__)

    @abstractmethod
    def _fit_matrix(self, mat: np.ndarray) -> None:
        """Fit internal parameters strictly on the training matrix."""

    @abstractmethod
    def _transform_matrix(self, mat: np.ndarray) -> np.ndarray:
        """Apply fitted forward transform to a 2D float64 matrix."""

    @abstractmethod
    def _inverse_matrix(self, mat: np.ndarray) -> np.ndarray:
        """Apply fitted inverse transform to a 2D float64 matrix."""

    def fit(
        self,
        X: np.ndarray | pl.DataFrame,
        *,
        columns: Sequence[str] | None = None,
    ) -> Self:
        mat, env = to_matrix(X, columns)
        self.feature_names_ = env.col_names
        self._fit_matrix(mat)
        self._is_fitted = True
        return self

    @overload
    def transform(
        self, X: pl.DataFrame, *, columns: Sequence[str] | None = None
    ) -> pl.DataFrame: ...

    @overload
    def transform(
        self, X: np.ndarray, *, columns: Sequence[str] | None = None
    ) -> np.ndarray: ...

    def transform(
        self,
        X: np.ndarray | pl.DataFrame,
        *,
        columns: Sequence[str] | None = None,
    ) -> np.ndarray | pl.DataFrame:
        self._require_fitted()
        use_cols = columns if columns is not None else (
            self.feature_names_ if isinstance(X, pl.DataFrame) else None
        )
        mat, env = to_matrix(X, use_cols)
        if mat.shape[1] != len(self.feature_names_):
            raise ValueError(
                f"{type(self).__name__} expected {len(self.feature_names_)} features, got {mat.shape[1]}."
            )
        return from_matrix(self._transform_matrix(mat), env)

    @overload
    def inverse_transform(
        self, X: pl.DataFrame, *, columns: Sequence[str] | None = None
    ) -> pl.DataFrame: ...

    @overload
    def inverse_transform(
        self, X: np.ndarray, *, columns: Sequence[str] | None = None
    ) -> np.ndarray: ...

    def inverse_transform(
        self,
        X: np.ndarray | pl.DataFrame,
        *,
        columns: Sequence[str] | None = None,
    ) -> np.ndarray | pl.DataFrame:
        self._require_fitted()
        use_cols = columns if columns is not None else (
            self.feature_names_ if isinstance(X, pl.DataFrame) else None
        )
        mat, env = to_matrix(X, use_cols)
        if mat.shape[1] != len(self.feature_names_):
            raise ValueError(
                f"{type(self).__name__} expected {len(self.feature_names_)} features, got {mat.shape[1]}."
            )
        return from_matrix(self._inverse_matrix(mat), env)

    def fit_transform(
        self,
        X: np.ndarray | pl.DataFrame,
        *,
        columns: Sequence[str] | None = None,
    ) -> np.ndarray | pl.DataFrame:
        return self.fit(X, columns=columns).transform(X, columns=columns)
