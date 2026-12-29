"""Typed Pydantic v2 schema and cloning helper for experiment YAML configs.

Validates resolved ``experiments/<NN_domain_slug>/config.yaml`` files produced
by :func:`kalibrium.configs.resolve_inheritance` and lets users clone an
existing experiment folder with dotted overrides without editing the parent.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from kalibrium import configs, layout

EXP_DIR_NAME_RE = re.compile(r"^\d{2}_[a-z0-9][a-z0-9_]*$")


class ExperimentMeta(BaseModel):
    """Identity and objective of one experiment."""

    model_config = ConfigDict(extra="allow", frozen=True)

    name: str = Field(min_length=1)
    domain: str = ""
    hypothesis: str = ""
    primary_metric: str = Field(min_length=1)
    mode: Literal["min", "max"] = "min"


class DataSection(BaseModel):
    """Dataset identity, keys, target, and anti-leakage contract."""

    model_config = ConfigDict(extra="allow", frozen=True)

    train: str = ""
    valid: str = ""
    test: str = ""
    target_column: str = Field(min_length=1)
    date_column: str | None = None
    key_columns: list[str] = Field(default_factory=list)
    forbidden_cols: list[str] = Field(default_factory=list)
    cadence: str = ""
    cutoff_rule: str = ""
    publication_lag: str = ""
    digest: str = ""


class PipelineSection(BaseModel):
    """Preprocessing & feature-engineering specification."""

    model_config = ConfigDict(extra="allow", frozen=True)

    name: str = ""
    steps: list[str] = Field(default_factory=list)
    transforms: list[str] = Field(default_factory=list)
    feature_selector: str = ""
    anchor: str = ""
    n_features: int | None = Field(default=None, ge=0)
    features_hash: str = ""
    code_path: str = ""


class ModelSection(BaseModel):
    """Model family and hyperparameters."""

    model_config = ConfigDict(extra="allow", frozen=True)

    family: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)


class WalkForwardSection(BaseModel):
    """Causal walk-forward retraining configuration."""

    model_config = ConfigDict(extra="allow", frozen=True)

    enabled: bool = False
    retrain_days: int | None = Field(default=None, ge=1)
    window_days: int | None = Field(default=None, ge=1)
    purge_days: int = Field(default=0, ge=0)


class ConformalSection(BaseModel):
    """Conformal calibration settings."""

    model_config = ConfigDict(extra="allow", frozen=True)

    enabled: bool = False
    score: str = "cqr"
    confidence_level: float = Field(default=0.8, gt=0.0, lt=1.0)
    asymmetric: bool = False
    window_days: int | None = Field(default=None, ge=1)


class LineageSection(BaseModel):
    """Provenance linking an experiment config to ideas and arXiv papers."""

    model_config = ConfigDict(extra="allow", frozen=True)

    parent_experiment: str = ""
    idea_ids: list[str] = Field(default_factory=list)
    arxiv_ids: list[str] = Field(default_factory=list)
    urls: list[str] = Field(default_factory=list)
    claims: list[str] = Field(default_factory=list)


class ExperimentFileConfig(BaseModel):
    """Validated resolved YAML configuration for one experiment folder."""

    model_config = ConfigDict(extra="allow", frozen=True)

    experiment: ExperimentMeta
    data: DataSection
    model: ModelSection
    pipeline: PipelineSection = Field(default_factory=PipelineSection)
    walk_forward: WalkForwardSection = Field(default_factory=WalkForwardSection)
    conformal: ConformalSection = Field(default_factory=ConformalSection)
    lineage: LineageSection = Field(default_factory=LineageSection)


def load_and_validate_experiment_config(path: str | Path) -> ExperimentFileConfig:
    """Resolve ``extends:`` chains and validate ``config.yaml`` against the contract."""
    resolved = configs.resolve_inheritance(path)
    return ExperimentFileConfig.model_validate(resolved)


def _format_cloned_readme(
    dst_name: str, src_name: str, hypothesis: str, primary_metric: str
) -> str:
    return (
        f"# Experiment {dst_name}\n\n"
        "## Hypothesis\n\n"
        f"{hypothesis}\n\n"
        "## Difference vs parent\n\n"
        f"| Cloned from | Primary metric |\n"
        f"|---|---|\n"
        f"| `experiments/{src_name}` | `{primary_metric}` |\n"
    )


def clone_experiment_folder(
    root: str | Path,
    src: str,
    dst: str,
    *,
    hypothesis: str = "",
    idea_ids: list[str] | None = None,
    arxiv_ids: list[str] | None = None,
    overrides: list[str] | None = None,
) -> dict[str, Any]:
    """Clone an experiment's resolved config into a new canonical folder.

    Never mutates the source experiment. Applies dotted ``key=value`` overrides,
    records ``lineage.parent_experiment``, ensures the 4 standard subdirs, and
    validates the resulting YAML before returning.
    """
    root_path = Path(root).resolve()
    src_dir = layout.experiment_dir(root_path, src)
    src_cfg_path = src_dir / "config.yaml"
    if not src_cfg_path.is_file():
        raise FileNotFoundError(f"source experiment config not found: {src_cfg_path}")

    dst_dir = layout.experiment_dir(root_path, dst)
    if (dst_dir / "config.yaml").exists():
        raise FileExistsError(
            f"destination experiment already has config.yaml: {dst_dir}"
        )

    raw_src = configs.load_yaml(src_cfg_path)
    merged = configs.deep_merge({}, raw_src)
    exp_block = dict(merged.get("experiment") or {})
    exp_block["name"] = dst_dir.name
    if hypothesis:
        exp_block["hypothesis"] = hypothesis
    merged["experiment"] = exp_block

    lineage_block = dict(merged.get("lineage") or {})
    lineage_block["parent_experiment"] = src_dir.name
    if idea_ids is not None:
        lineage_block["idea_ids"] = list(idea_ids)
    if arxiv_ids is not None:
        lineage_block["arxiv_ids"] = list(arxiv_ids)
    merged["lineage"] = lineage_block

    if overrides:
        merged = configs.apply_overrides(merged, overrides)

    # Validate resolved chain from destination perspective without mutating src
    layout.ensure_experiment(root_path, dst_dir.name)
    dst_cfg_path = dst_dir / "config.yaml"
    dst_cfg_path.write_text(configs.dump_yaml(merged), encoding="utf-8")
    validated = load_and_validate_experiment_config(dst_cfg_path)

    readme_path = dst_dir / "README.md"
    if not readme_path.exists():
        readme_path.write_text(
            _format_cloned_readme(
                dst_dir.name,
                src_dir.name,
                validated.experiment.hypothesis or "Cloned experiment.",
                validated.experiment.primary_metric,
            ),
            encoding="utf-8",
        )

    return {
        "status": "ok",
        "src": src_dir.name,
        "dst": dst_dir.name,
        "config": str(dst_cfg_path.relative_to(root_path)),
        "primary_metric": validated.experiment.primary_metric,
        "parent_experiment": validated.lineage.parent_experiment,
    }


__all__ = [
    "EXP_DIR_NAME_RE",
    "ConformalSection",
    "DataSection",
    "ExperimentFileConfig",
    "ExperimentMeta",
    "LineageSection",
    "ModelSection",
    "PipelineSection",
    "WalkForwardSection",
    "clone_experiment_folder",
    "load_and_validate_experiment_config",
]
