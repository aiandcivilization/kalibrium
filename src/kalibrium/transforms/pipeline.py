"""Composable transform pipeline with reverse-order inverse transforms."""

from __future__ import annotations

from collections.abc import Sequence
from typing import override

import numpy as np

from kalibrium.transforms._base import BaseScaler


class TransformPipeline(BaseScaler):
    """Chain several :class:`BaseScaler` steps with leak-free fit & exact inverse."""

    def __init__(self, steps: Sequence[tuple[str, BaseScaler]]) -> None:
        super().__init__()
        if not steps:
            raise ValueError("TransformPipeline requires at least one step.")
        names = [name for name, _ in steps]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate step names in TransformPipeline: {names}")
        self.steps: tuple[tuple[str, BaseScaler], ...] = tuple(steps)

    @override
    def _fit_matrix(self, mat: np.ndarray) -> None:
        cur = mat
        for _name, scaler in self.steps:
            scaler.fit(cur)
            cur = scaler.transform(cur)

    @override
    def _transform_matrix(self, mat: np.ndarray) -> np.ndarray:
        cur = mat
        for _name, scaler in self.steps:
            cur = scaler.transform(cur)
        return cur

    @override
    def _inverse_matrix(self, mat: np.ndarray) -> np.ndarray:
        cur = mat
        for _name, scaler in reversed(self.steps):
            cur = scaler.inverse_transform(cur)
        return cur
