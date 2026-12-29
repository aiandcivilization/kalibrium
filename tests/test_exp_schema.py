"""Tests for experiment YAML validation and cloning in Kalibrium."""

from __future__ import annotations

import pytest
from kalibrium.exp_schema import (
    clone_experiment_folder,
    load_and_validate_experiment_config,
)
from pydantic import ValidationError


def _setup_minimal_project(tmp_path):
    (tmp_path / "configs" / "domains").mkdir(parents=True)
    (tmp_path / "configs" / "base.yaml").write_text(
        """
project:
  name: demo
  seed: 42
model:
  family: catboost
  params:
    depth: 6
    lr: 0.05
walk_forward:
  enabled: true
  retrain_days: 60
conformal:
  enabled: true
  score: cqr
  confidence_level: 0.8
  asymmetric: true
""".strip()
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "configs" / "domains" / "solar.yaml").write_text(
        """
data:
  target_column: actual_mw
  date_column: ts
  key_columns: [ts]
  forbidden_cols: [actual_mw]
  cadence: 15min
""".strip()
        + "\n",
        encoding="utf-8",
    )
    exp1 = tmp_path / "experiments" / "01_solar_base"
    exp1.mkdir(parents=True)
    (exp1 / "config.yaml").write_text(
        """
extends:
  - ../../configs/base.yaml
  - ../../configs/domains/solar.yaml
experiment:
  name: 01_solar_base
  domain: solar
  hypothesis: Baseline CatBoost
  primary_metric: winkler
  mode: min
pipeline:
  name: mono_nwp
  steps: [nwp, calendar]
  n_features: 24
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return exp1 / "config.yaml"


def test_validate_extends_list_and_clone(tmp_path):
    cfg1 = _setup_minimal_project(tmp_path)
    parsed = load_and_validate_experiment_config(cfg1)
    assert parsed.experiment.primary_metric == "winkler"
    assert parsed.data.forbidden_cols == ["actual_mw"]
    assert parsed.conformal.asymmetric is True
    assert parsed.walk_forward.retrain_days == 60

    out = clone_experiment_folder(
        tmp_path,
        "01_solar_base",
        "02_solar_mnwp",
        hypothesis="Add 4 NWP models",
        idea_ids=["I03"],
        arxiv_ids=["2403.07815"],
        overrides=["model.params.depth=8", "pipeline.n_features=64"],
    )
    assert out["status"] == "ok"
    assert out["parent_experiment"] == "01_solar_base"

    cfg2_path = tmp_path / out["config"]
    parsed2 = load_and_validate_experiment_config(cfg2_path)
    assert parsed2.model.params["depth"] == 8
    assert parsed2.pipeline.n_features == 64
    assert parsed2.lineage.arxiv_ids == ["2403.07815"]
    for sub in ("results", "checkpoints", "graphs", "exports"):
        assert (cfg2_path.parent / sub).is_dir()

    # Original config stays untouched
    assert load_and_validate_experiment_config(cfg1).model.params["depth"] == 6


def test_validate_rejects_missing_target(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
experiment:
  name: bad
  primary_metric: winkler
data:
  key_columns: [ts]
model:
  family: catboost
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_and_validate_experiment_config(bad)
