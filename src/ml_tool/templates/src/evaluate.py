"""Evaluation entry point for {{project_name}}.

Restores the config that produced a checkpoint, reloads the model and the exact
feature list, resolves the experiment's splits and evaluates the requested one
(``test`` by default).  The evaluation run lives in the *same experiment
folder* as its parent, and its metrics, confusion matrices and reliability curve
land in ``results/<run>/<split>/`` and ``graphs/<split>/``.

Usage (run from the project root, with an environment that exposes ml_tool):
    uv run --project ~/.god-tier-cli/tools/ml_tool python src/evaluate.py \
        --checkpoint baseline:best --split test
"""

from __future__ import annotations

import argparse
import json
import pickle
from typing import Any

from ml_tool import configs, splits
from ml_tool.store import Store
from ml_tool.tracking import Tracker


def resolve_config(
    store: Store, checkpoint_ref: str, config_path: str | None
) -> dict[str, Any]:
    """Load an explicit config or the resolved config recorded by the run."""
    if config_path:
        return configs.resolve_inheritance(config_path)
    checkpoint = store.resolve_checkpoint(checkpoint_ref)
    run = store.get_run(checkpoint.run_id)
    if run.config is None:
        raise SystemExit(f"run {run.id} has no config version; pass --config")
    return configs.loads_yaml(run.config.yaml_text)


def main() -> None:
    """Load the checkpoint and evaluate one split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="checkpoint id, path or alias (baseline:best)",
    )
    parser.add_argument(
        "--config", default=None, help="override the config recorded by the run"
    )
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    args = parser.parse_args()

    store = Store.open()
    checkpoint = store.resolve_checkpoint(args.checkpoint)
    parent = store.get_run(checkpoint.run_id)
    folder = store.abs(checkpoint.path)
    model = pickle.loads((folder / "model.pkl").read_bytes())
    features = json.loads((folder / "features.json").read_text(encoding="utf-8"))
    config = resolve_config(store, args.checkpoint, args.config)
    task = str(config.get("project", {}).get("task", "classification"))
    target = str(config.get("data", {}).get("target_column", "target"))
    carry_columns = list(
        config.get("evaluation", {}).get("carry_columns", []) or []
    )

    frames = splits.resolve_splits(store, config)
    if args.split not in frames:
        raise SystemExit(
            f"the config produces {sorted(frames)}, not {args.split!r}"
        )
    frame = frames[args.split].dropna(subset=[target])
    matrix = frame[features].fillna(0.0)
    prediction = model.predict(matrix)
    proba = None
    if task != "regression" and hasattr(model, "predict_proba"):
        proba = model.predict_proba(matrix)
    classes = (
        [str(value) for value in getattr(model, "classes_", [])]
        if task != "regression"
        else None
    )

    tracker = Tracker()
    with tracker.start_run(
        name="evaluate",
        experiment=parent.experiment,
        kind="evaluate",
        config=config,
        datasets={},
        params={
            "checkpoint": checkpoint.id,
            "features": len(features),
            "split": args.split,
        },
        parent_checkpoint=str(checkpoint.id),
    ) as run:
        summary = run.log_evaluation(
            args.split,
            frame[target],
            prediction,
            proba=proba,
            classes=classes,
            task=task,
            rows=frame,
            carry_columns=carry_columns,
        )
        run.set_tag("parent_checkpoint_path", checkpoint.path)

    summary_text = ", ".join(
        f"{key}={value:.6f}"
        for key, value in summary["metrics"].items()
        if isinstance(value, (int, float)) and key != "n"
    )
    print(f"run {run.id} -> {run.dir}")
    print(f"{args.split} n={int(summary['metrics']['n'])}: {summary_text}")


if __name__ == "__main__":
    main()
