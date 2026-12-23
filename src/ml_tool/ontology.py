"""Pydantic V2 ontology of an ML project.

The objects mirror the SQLite store one to one and carry the lineage links:

    DatasetVersion --(role)--> Run <--- ConfigVersion
                               |
                               +--> Checkpoint --(alias best/last/prod)
                               +--> MetricValue (key, split, group, step)
                               +--> Result (one evaluation of one checkpoint on one split)

Version and reference types are frozen: once written, a version never changes.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RunStatus(StrEnum):
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"
    KILLED = "killed"


class RunKind(StrEnum):
    TRAIN = "train"
    EVALUATE = "evaluate"
    BENCHMARK = "benchmark"
    INFERENCE = "inference"


class DatasetRole(StrEnum):
    TRAIN = "train"
    VALID = "valid"
    EVAL = "eval"
    TEST = "test"
    CALIB = "calib"
    BENCHMARK = "benchmark"
    INFERENCE = "inference"


class ColumnSchema(_Frozen):
    name: str
    dtype: str


class Dataset(_Frozen):
    """A named dataset of the project (train, test, benchmark...)."""

    id: int
    name: str
    key_columns: list[str] = Field(default_factory=list)
    target_column: str | None = None
    date_column: str | None = None
    description: str | None = None
    created_at: datetime


class DatasetVersion(_Frozen):
    """One immutable, content-addressed snapshot of a dataset."""

    id: int
    dataset_name: str
    version: int
    digest: str = Field(
        description="Order-insensitive content digest (schema + row hashes)"
    )
    file_sha256: str
    n_rows: int
    n_cols: int
    columns: list[ColumnSchema]
    profile: dict[str, Any] = Field(default_factory=dict)
    path: str
    source_path: str | None = None
    parent_id: int | None = None
    message: str | None = None
    created_at: datetime

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ref(self) -> str:
        return f"{self.dataset_name}@v{self.version}"


class ConfigVersion(_Frozen):
    """One immutable snapshot of a YAML config, deduplicated by sha256."""

    id: int
    name: str
    version: int
    sha256: str
    yaml_text: str
    source_path: str | None = None
    message: str | None = None
    created_at: datetime

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ref(self) -> str:
        return f"{self.name}@v{self.version}"


class MetricValue(_Frozen):
    key: str
    value: float | None
    split: str = ""
    group: str = ""
    step: int = 0


class Checkpoint(_Frozen):
    id: int
    run_id: str
    path: str
    step: int | None = None
    monitor: str | None = None
    score: float | None = None
    sha256: str | None = None
    aliases: list[str] = Field(default_factory=list)
    created_at: datetime


class Run(BaseModel):
    """A training / evaluation / benchmark execution and all its lineage."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    experiment: str
    kind: RunKind = RunKind.TRAIN
    status: RunStatus
    started_at: datetime
    ended_at: datetime | None = None
    config: ConfigVersion | None = None
    parent_checkpoint_id: int | None = Field(
        default=None,
        description="Checkpoint evaluated by this run (evaluate/benchmark runs)",
    )
    datasets: dict[str, DatasetVersion] = Field(default_factory=dict)
    params: dict[str, str] = Field(default_factory=dict)
    metrics: list[MetricValue] = Field(default_factory=list)
    checkpoints: list[Checkpoint] = Field(default_factory=list)
    tags: dict[str, str] = Field(default_factory=dict)
    git_sha: str | None = None
    git_dirty: bool | None = None
    argv: str | None = None
    host: str | None = None
    seed: int | None = None
    run_dir: str | None = None
    notes: str | None = None

    def metric(self, key: str, split: str = "", group: str = "") -> float | None:
        values = [
            m
            for m in self.metrics
            if m.key == key and m.split == split and m.group == group
        ]
        return max(values, key=lambda m: m.step).value if values else None


class Result(_Frozen):
    """The evaluation of one checkpoint on one dataset version (one split)."""

    run_id: str
    checkpoint_id: int | None
    dataset: str
    split: str
    metrics: dict[str, float | None]
    by_group: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    calibration: dict[str, float | None] = Field(default_factory=dict)
    conformal: dict[str, float | None] = Field(default_factory=dict)


class DiffSummary(_Frozen):
    """Git-like summary of the change between two dataset versions."""

    base: str
    head: str
    rows_base: int
    rows_head: int
    added: int
    removed: int
    changed: int
    unchanged: int
    keyed: bool
    columns_added: list[str] = Field(default_factory=list)
    columns_removed: list[str] = Field(default_factory=list)
    dtype_changes: dict[str, str] = Field(default_factory=dict)
    changed_by_column: dict[str, int] = Field(default_factory=dict)
    target_distribution: dict[str, dict[str, int]] = Field(default_factory=dict)
