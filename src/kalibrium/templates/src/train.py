"""Training entry point for {{project_name}}.

The template is a working baseline: it resolves the experiment's split (two
distinct sources, or one source split by percentage), fits a scikit-learn
baseline, then evaluates **train**, **valid** and **test** separately.  Each
split gets its own folder under ``experiments/<experiment>/results/<run>/`` and
its own figures under ``experiments/<experiment>/graphs/``.  The study reports
the test numbers, never the train ones.

Usage (run from the project root, with an environment that exposes kalibrium):
    uv run --project ~/.god-tier-cli/tools/kalibrium python src/train.py \
        --config configs/base.yaml --experiment baseline
"""

from __future__ import annotations

import argparse
import json
import pickle
from typing import TYPE_CHECKING, Any

import numpy as np
from kalibrium import configs, splits
from kalibrium.store import Store
from kalibrium.tracking import Tracker
from sklearn.dummy import DummyClassifier, DummyRegressor

if TYPE_CHECKING:
    import polars as pl


def feature_matrix(
    frame: pl.DataFrame, target: str, drop: list[str]
) -> tuple[pl.DataFrame, pl.Series]:
    """Select numeric features and the target, with a simple missing-value rule."""
    usable = [
        column for column in frame.columns if column != target and column not in drop
    ]
    numeric = [column for column in usable if frame.schema[column].is_numeric()]
    matrix = frame.select(numeric).fill_null(0)
    return matrix, frame[target]


def build_model(task: str, seed: int) -> Any:
    """Return the baseline estimator for the configured task."""
    if task == "regression":
        return DummyRegressor(strategy="mean")
    return DummyClassifier(strategy="prior", random_state=seed)


def predict(model: Any, matrix: pl.DataFrame, task: str) -> tuple[np.ndarray, Any]:
    """Return predictions and probabilities (probabilities for classification)."""
    values = matrix.to_numpy()
    prediction = model.predict(values)
    proba = None
    if task != "regression" and hasattr(model, "predict_proba"):
        proba = model.predict_proba(values)
    return prediction, proba


def main() -> None:
    """Fit the baseline, evaluate each split and save the checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--experiment", default="baseline")
    parser.add_argument(
        "--override", action="append", default=[], help="dotted key=value"
    )
    args = parser.parse_args()

    config = configs.apply_overrides(
        configs.resolve_inheritance(args.config), args.override
    )
    task = str(config.get("project", {}).get("task", "classification"))
    seed = int(config.get("project", {}).get("seed", 42))
    data = config.get("data", {})
    target = str(data.get("target_column", "target"))
    drop = list(data.get("drop_columns", []))
    primary = "rmse" if task == "regression" else "f1_macro"
    mode = "min" if task == "regression" else "max"
    carry_columns = list(config.get("evaluation", {}).get("carry_columns", []) or [])

    store = Store.open()
    frames = splits.resolve_splits(store, config)
    train = frames["train"].drop_nulls(subset=[target])
    features, truth = feature_matrix(train, target, drop)
    feature_names = list(features.columns)
    model = build_model(task, seed)
    model.fit(
        train.select(feature_names).fill_null(0).to_numpy(),
        truth.to_numpy(),
    )
    classes = (
        [
            str(value)
            for value in getattr(model, "classes_", np.unique(truth.to_numpy()))
        ]
        if task != "regression"
        else None
    )

    tracker = Tracker()
    declared = data.get("sources") or data.get("files")
    dataset_refs = (
        {str(role): str(ref) for role, ref in declared.items() if isinstance(ref, str)}
        if isinstance(declared, dict)
        else {}
    )
    with tracker.start_run(
        name="train",
        experiment=args.experiment,
        kind="train",
        config=config,
        datasets=dataset_refs,
        params={
            "model": type(model).__name__,
            "n_features": len(feature_names),
            "task": task,
            "split_method": str(data.get("split", {}).get("method", "explicit")),
        },
        seed=seed,
    ) as run:
        split_metrics: dict[str, dict[str, float]] = {}
        for role, frame in frames.items():
            if target not in frame.columns:
                continue
            matrix, split_truth = feature_matrix(frame, target, drop)
            prediction, proba = predict(
                model, matrix.select(feature_names).fill_null(0), task
            )
            summary = run.log_evaluation(
                role,
                split_truth,
                prediction,
                proba=proba,
                classes=classes,
                task=task,
                rows=frame,
                carry_columns=carry_columns,
            )
            split_metrics[role] = summary["metrics"]

        model_path = run.dir / "model.pkl"
        model_path.write_bytes(pickle.dumps(model))
        features_path = run.dir / "features.json"
        features_path.write_text(json.dumps(feature_names), encoding="utf-8")

        monitor_split = "test" if "test" in split_metrics else next(iter(split_metrics))
        score = float(split_metrics[monitor_split][primary])
        checkpoint = run.save_checkpoint(
            {"model.pkl": model_path, "features.json": features_path},
            monitor=f"{monitor_split}/{primary}",
            score=score,
            mode=mode,
            extra={"features": feature_names, "monitor_split": monitor_split},
        )
        run.set_tag("primary_metric", primary)

    print(f"run {run.id} -> {run.dir}")
    print(f"checkpoint {checkpoint.id} -> {checkpoint.path}")
    print(f"{monitor_split}/{primary} = {score:.6f}")


if __name__ == "__main__":
    main()
