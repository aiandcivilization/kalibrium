"""Diagnosis reports, interchangeable technique inspection, and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Optional, cast

import typer
from cli_common.toon_output import render_data_as_toon
from toon import encode as toon_encode

from ml_tool.commands.shared import (
    _emit,
    _fail,
    _float_list,
    _read_csv,
    _require_columns,
    _split_list,
    _store,
)

imbalance_app = typer.Typer(
    help="Class-imbalance diagnosis and recommendations.", no_args_is_help=True
)
proba_app = typer.Typer(
    help="Quantile / probability forecast reports.", no_args_is_help=True
)
technique_app = typer.Typer(
    help=(
        "Interchangeable training techniques: losses, fine-tuning modes, heads, "
        "regularization and thresholds, each linked to the fleet knowledge graph."
    ),
    no_args_is_help=True,
)


@imbalance_app.command("report")
def imbalance_report(
    csv: Annotated[Path, typer.Argument(help="CSV/parquet holding the target column")],
    target: str = typer.Option(..., "--target", help="Target/label column"),
    model: str = typer.Option(
        "catboost", "--model", help="catboost | lightgbm | xgboost | sklearn | torch"
    ),
    task: str = typer.Option("multiclass", "--task", help="binary | multiclass"),
) -> None:
    """Diagnose class imbalance and order the remedies.

    Outputs: report,classes,recommendations
    """
    from ml_tool import imbalance

    frame = _read_csv(csv)
    _require_columns(frame, [target], "ml-cli imbalance report")
    if task not in {"binary", "multiclass"}:
        _fail(
            f"unknown task {task!r}; expected binary or multiclass",
            next_command="ml-cli imbalance report --help",
        )
    try:
        report = imbalance.diagnose_imbalance(
            frame[target].to_numpy(), task=cast("Any", task)
        )
        recommendations = imbalance.recommend_strategy(report, len(frame), model=model)
    except ValueError as exc:
        _fail(str(exc), next_command="ml-cli imbalance report --help")
    _emit(
        {
            "task": report.task,
            "n_samples": report.n_samples,
            "n_classes": report.n_classes,
            "severity": report.severity,
            "severity_rule": report.severity_rule,
            "imbalance_ratio": report.imbalance_ratio,
            "normalized_entropy": report.normalized_entropy,
            "majority_class": report.majority_class,
            "minority_class": report.minority_class,
            "counts": report.counts,
            "shares": report.shares,
            "classes": [profile.model_dump() for profile in report.profiles],
            "recommendations": [item.model_dump() for item in recommendations],
        }
    )


@proba_app.command("report")
def proba_report(
    csv: Annotated[
        Path, typer.Argument(help="CSV/parquet with truth and quantile columns")
    ],
    true_col: str = typer.Option(..., "--true-col", help="Observed target column"),
    quantile_cols: str = typer.Option(
        ..., "--quantile-cols", help="Quantile prediction columns, low to high"
    ),
    quantiles: str = typer.Option(
        "0.1,0.5,0.9", "--quantiles", help="Quantile levels, low to high"
    ),
) -> None:
    """Quantile forecast report: pinball, CRPS, PIT, interval coverage.

    Outputs: n,quantiles,pinball_mean,crps,coverage,crossing_rate,intervals
    """
    from ml_tool import probabilistic

    frame = _read_csv(csv)
    columns = _split_list(quantile_cols)
    levels = _float_list(quantiles, "quantiles")
    _require_columns(frame, [true_col, *columns], "ml-cli proba report")
    if len(columns) != len(levels):
        _fail(
            f"{len(columns)} quantile columns for {len(levels)} levels",
            next_command="ml-cli proba report --help",
        )
    matrix = frame[columns].to_numpy(dtype=float)
    try:
        report = probabilistic.quantile_metrics_report(
            frame[true_col].to_numpy(dtype=float), matrix, levels
        )
    except ValueError as exc:
        _fail(str(exc), next_command="ml-cli proba report --help")
    _emit({"n": len(frame), **report})


@technique_app.command("list")
def technique_list(
    kind: str = typer.Option(
        "",
        "--kind",
        "-k",
        help="loss | finetune | head | optimizer | regularization | threshold | hyperparameter-tuning",
    ),
) -> None:
    """List the interchangeable techniques of the registry.

    Outputs: slug,kind,name,graph_ref,summary
    """
    from ml_tool import techniques

    try:
        rows = [tech.as_row() for tech in techniques.list_techniques(kind or None)]
    except ValueError as exc:
        _fail(str(exc), next_command="ml-cli technique list --help")
    print(render_data_as_toon(["slug", "kind", "name", "graph_ref", "summary"], rows))


@technique_app.command("show")
def technique_show(
    slug: str = typer.Argument(help="Technique slug, e.g. asymmetric-loss"),
    graph: bool = typer.Option(
        False, "--graph", help="Also print the knowledge-graph node (papers + modules)"
    ),
) -> None:
    """Show one technique: what it does, its defaults, and where the evidence lives.

    Outputs: slug,name,kind,summary,graph_ref,source,defaults
    """
    from ml_tool import techniques

    try:
        document = techniques.describe(slug)
    except ValueError as exc:
        _fail(str(exc), next_command="ml-cli technique list")
    print(toon_encode(document))
    if graph and document["graph_ref"] != "-":
        import subprocess

        result = subprocess.run(
            ["arxiv-cli", "graph", "show", document["graph_ref"]],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            _fail(
                f"arxiv-cli graph show failed: {result.stderr.strip()[:200]}",
                next_command=f"arxiv-cli graph show {document['graph_ref']}",
            )
        print(result.stdout.strip())


def register_report_root(app: typer.Typer) -> None:
    """Register root ``overfit`` and ``predict`` commands on ``app``."""

    @app.command("overfit")
    def overfit_report(
        run: Annotated[str, typer.Argument(help="Run ref")],
        metric: str = typer.Option(
            "loss", "--metric", help="Metric key logged on both splits"
        ),
        split: str = typer.Option("valid", "--split", help="Validation split name"),
        train_split: str = typer.Option(
            "train", "--train-split", help="Training split name"
        ),
        mode: str = typer.Option(
            "min", "--mode", help="min for a loss, max for a score"
        ),
        patience: int = typer.Option(
            3,
            "--patience",
            help="Steps without a validation improvement before degradation counts",
        ),
        tolerance: float = typer.Option(
            0.01,
            "--tolerance",
            help="Relative tolerance on the best validation value (0.01 = 1%)",
        ),
    ) -> None:
        """Compare train and validation curves of a run.

        Outputs: run,metric,train_split,split,verdict,best_step,final_gap,trend,message
        """
        from ml_tool import regularization

        store = _store()
        try:
            detail = store.get_run(run)
        except KeyError as exc:
            _fail(str(exc).strip("'\""), next_command="ml-cli run list")
        train_points = store.metric_history(detail.id, metric, train_split)
        valid_points = store.metric_history(detail.id, metric, split)
        train_curve = [
            (int(row["step"]), float(row["value"]))
            for row in train_points
            if row["value"] is not None
        ]
        valid_curve = [
            (int(row["step"]), float(row["value"]))
            for row in valid_points
            if row["value"] is not None
        ]
        for label, curve in (
            (train_split, train_curve),
            (split, valid_curve),
        ):
            if len(curve) < 2:
                _fail(
                    f"metric {metric!r} has {len(curve)} point(s) on split {label!r}; "
                    f"log it with an increasing step on both splits",
                    next_command=f"ml-cli run show {detail.id[:8]}",
                )
        try:
            report = regularization.overfitting_report(
                train_curve,
                valid_curve,
                metric_mode=mode,
                patience=patience,
                tolerance=tolerance,
            )
        except ValueError as exc:
            _fail(str(exc), next_command=f"ml-cli run show {detail.id[:8]}")
        _emit(
            {
                "run": detail.id,
                "experiment": detail.experiment,
                "metric": metric,
                "train_split": train_split,
                "split": split,
                **report,
            }
        )

    @app.command("predict")
    def predict(
        checkpoint: Path = typer.Option(
            ...,
            "--checkpoint",
            help="Checkpoint folder: full fine-tune or LoRA adapter",
        ),
        csv: Path = typer.Option(..., "--csv", help="CSV or parquet holding the texts"),
        text_col: str = typer.Option(
            "text", "--text-col", help="Column holding the text"
        ),
        labels: str = typer.Option(
            "",
            "--labels",
            help="Comma-separated label names, in probability-column order",
        ),
        thresholds_path: Optional[Path] = typer.Option(
            None, "--thresholds", help="JSON {label: threshold} written by training"
        ),
        threshold: float = typer.Option(
            0.5, "--threshold", help="Global cut when no JSON"
        ),
        output: Optional[Path] = typer.Option(
            None,
            "--output",
            help="Write the CSV here (proba and pred columns per label)",
        ),
        device: str = typer.Option(
            "auto", "--device", help="auto | cpu | cuda | cuda:1"
        ),
        batch_size: int = typer.Option(
            32, "--batch-size", help="Texts per forward pass"
        ),
        max_length: int = typer.Option(512, "--max-length", help="Truncation length"),
    ) -> None:
        """Score a CSV with a trained encoder checkpoint.

        A LoRA checkpoint saves adapters only: this loads its base model first, so
        the classification head is not silently left at its random init.

        Outputs: checkpoint,adapter,rows,labels,threshold_source,positive_rate
        """
        from ml_tool.serving import EncoderClassifier, load_thresholds

        frame = _read_csv(csv)
        _require_columns(frame, [text_col], "ml-cli predict")
        label_names = [part.strip() for part in labels.split(",") if part.strip()]
        cuts = load_thresholds(thresholds_path) if thresholds_path else threshold

        try:
            classifier = EncoderClassifier.load(
                checkpoint, device=device, labels=label_names or None
            )
            texts = frame[text_col].astype(str).tolist()
            proba = classifier.predict_proba(
                texts, batch_size=batch_size, max_length=max_length
            )
            predicted = classifier.binarize(proba, cuts)
        except (FileNotFoundError, ValueError) as exc:
            _fail(str(exc), next_command="ml-cli predict --help")

        names = classifier.labels or [f"label_{i}" for i in range(proba.shape[1])]
        if len(names) != proba.shape[1]:
            _fail(
                f"{len(names)} label names for {proba.shape[1]} probability columns",
                next_command="ml-cli predict --labels <names in column order>",
            )

        if output:
            out = frame.copy()
            for index, name in enumerate(names):
                out[f"proba_{name}"] = proba[:, index]
            out["pred"] = [
                ", ".join(name for i, name in enumerate(names) if row[i] == 1)
                for row in predicted
            ]
            out.to_csv(output, index=False)
            print(f"wrote {len(out)} rows to {output}")

        print(
            toon_encode(
                {
                    "checkpoint": str(checkpoint),
                    "adapter": classifier.is_adapter,
                    "rows": len(frame),
                    "labels": len(names),
                    "threshold_source": str(thresholds_path)
                    if thresholds_path
                    else threshold,
                    "positive_rate": {
                        name: round(float(predicted[:, i].mean()), 4)
                        for i, name in enumerate(names)
                    },
                }
            )
        )
