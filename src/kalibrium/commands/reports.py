"""Diagnosis reports, interchangeable technique inspection, and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Optional, cast

import typer
from kalibrium._toon import render_data_as_toon, toon_encode

from kalibrium.commands.shared import (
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
        "Interchangeable training/serving techniques, GPU hardware probe, and Python class parameter introspection."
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
    from kalibrium import imbalance

    frame = _read_csv(csv)
    _require_columns(frame, [target], "kalibrium imbalance report")
    if task not in {"binary", "multiclass"}:
        _fail(
            f"unknown task {task!r}; expected binary or multiclass",
            next_command="kalibrium imbalance report --help",
        )
    try:
        report = imbalance.diagnose_imbalance(
            frame[target].to_numpy(), task=cast("Any", task)
        )
        recommendations = imbalance.recommend_strategy(report, len(frame), model=model)
    except ValueError as exc:
        _fail(str(exc), next_command="kalibrium imbalance report --help")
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
    from kalibrium import probabilistic

    frame = _read_csv(csv)
    columns = _split_list(quantile_cols)
    levels = _float_list(quantiles, "quantiles")
    _require_columns(frame, [true_col, *columns], "kalibrium proba report")
    if len(columns) != len(levels):
        _fail(
            f"{len(columns)} quantile columns for {len(levels)} levels",
            next_command="kalibrium proba report --help",
        )
    matrix = frame[columns].to_numpy(dtype=float)
    try:
        report = probabilistic.quantile_metrics_report(
            frame[true_col].to_numpy(dtype=float), matrix, levels
        )
    except ValueError as exc:
        _fail(str(exc), next_command="kalibrium proba report --help")
    _emit({"n": len(frame), **report})


@technique_app.command("list")
def technique_list(
    kind: str = typer.Option(
        "",
        "--kind",
        "-k",
        help=(
            "Filter by kind: loss | finetune | head | optimizer | regularization | "
            "threshold | hyperparameter-tuning | attention | acceleration"
        ),
    ),
) -> None:
    """List the interchangeable techniques of the registry.

    Outputs: slug,kind,name,graph_ref,summary
    """
    from kalibrium import techniques

    try:
        rows = [tech.as_row() for tech in techniques.list_techniques(kind or None)]
    except ValueError as exc:
        _fail(str(exc), next_command="kalibrium technique list --help")
    print(render_data_as_toon(["slug", "kind", "name", "graph_ref", "summary"], rows))


@technique_app.command("probe")
def technique_probe() -> None:
    """Inspect local GPU compute capability, installed kernels (FA2/3/4, Liger, QuACK, torchao) and recommended backend.

    Outputs: cuda_available,device_name,compute_capability,bf16_supported,fp8_capable,recommended_attn,backends
    """
    from kalibrium.acceleration import AttentionBackendConfig, hardware_capabilities

    caps = hardware_capabilities()
    caps["recommended_attn"] = AttentionBackendConfig(backend="auto").resolve()
    print(toon_encode(caps))


@technique_app.command("batch-size")
def technique_batch_size(
    vram_gb: Optional[float] = typer.Option(
        None,
        "--vram-gb",
        help="Total GPU VRAM in GiB (e.g. 16, 24, 80). Auto-detected from CUDA if omitted.",
    ),
    model: str = typer.Option(
        "",
        "--model",
        help="Optional local/cached Hugging Face model ID or config folder to inspect layers & hidden_size",
    ),
    params_b: float = typer.Option(
        0.6,
        "--params-b",
        help="Model parameter count in billions (used when --model is omitted)",
    ),
    layers: Optional[int] = typer.Option(
        None,
        "--layers",
        help="Override transformer layer count (auto-scaled from --params-b if omitted)",
    ),
    hidden_size: Optional[int] = typer.Option(
        None,
        "--hidden-size",
        help="Override hidden dimension (auto-scaled from --params-b if omitted)",
    ),
    max_length: int = typer.Option(
        256, "--max-length", help="Training sequence max_length"
    ),
    target_effective_batch: int = typer.Option(
        32,
        "--target-effective-batch",
        help="Desired effective batch size (train_batch_size * grad_accum)",
    ),
    dtype: str = typer.Option(
        "bf16", "--dtype", help="Compute precision: bf16 | fp16 | fp8 | fp32"
    ),
    quantization: str = typer.Option(
        "none",
        "--quantization",
        help="Base weight storage: none | int8 | int4 | nf4 | fp8 | int8_wo | int4_wo | fp8_wo",
    ),
    finetune: str = typer.Option(
        "lora", "--finetune", help="Adaptation mode: lora | qlora | full"
    ),
    optimizer: str = typer.Option(
        "adamw",
        "--optimizer",
        help="Optimizer state footprint: adamw | adam8bit | adam4bit | muon | cautious-adamw | sgd",
    ),
    gradient_checkpointing: str = typer.Option(
        "auto",
        "--gradient-checkpointing",
        help="auto (disables when VRAM allows for +20-30% speed) | on | off",
    ),
    padding_free: bool = typer.Option(
        False,
        "--padding-free/--no-padding-free",
        help="Account for sequence packing via DataCollatorWithFlattening",
    ),
    safety_utilization: float = typer.Option(
        0.85, "--safety-utilization", help="Fraction of VRAM targeted (0.20..0.98)"
    ),
) -> None:
    """Estimate optimal train/valid/eval batch sizes & gradient accumulation for GPU speed.

    Uses VRAM budget, quantization byte width, trainable ratio, optimizer states,
    activation memory and Tensor-Core alignment to maximise physical batch size
    and skip gradient checkpointing when headroom allows.

    Outputs: train_batch_size,gradient_accumulation_steps,effective_batch_size,max_hardware_train_batch_size,valid_batch_size,eval_batch_size,gradient_checkpointing,estimated_peak_gb,notes
    """
    from kalibrium.acceleration import BatchSizeEstimator

    ckpt_map: dict[str, bool | str] = {
        "auto": "auto",
        "on": True,
        "true": True,
        "1": True,
        "off": False,
        "false": False,
        "0": False,
    }
    ckpt_choice = gradient_checkpointing.strip().lower()
    if ckpt_choice not in ckpt_map:
        _fail(
            f"unknown --gradient-checkpointing {gradient_checkpointing!r}; expected auto | on | off",
            next_command="kalibrium technique batch-size --help",
        )
    try:
        estimator = BatchSizeEstimator(
            target_effective_batch_size=target_effective_batch,
            vram_gb=vram_gb,
            max_length=max_length,
            dtype=dtype,
            quantization=quantization,
            finetune=finetune,
            optimizer=optimizer,
            gradient_checkpointing=ckpt_map[ckpt_choice],
            padding_free=padding_free,
            safety_utilization=safety_utilization,
        )
        estimate = estimator.estimate(
            model or None,
            num_params_b=params_b,
            num_layers=layers,
            hidden_size=hidden_size,
        )
    except ValueError as exc:
        _fail(str(exc), next_command="kalibrium technique batch-size --help")
    print(toon_encode(estimate.to_dict()))


@technique_app.command("params")
def technique_params(
    target: str = typer.Argument(
        "",
        help="Public kalibrium class name (e.g. EncoderClassifier, AttentionBackendConfig, KernelAccelerationConfig, InferenceOptimizationConfig) or omit to list inspectable classes",
    ),
) -> None:
    """Inspect constructor parameters, types and defaults of a Python class in kalibrium.

    Outputs: class,summary,parameters
    """
    import importlib
    from kalibrium import techniques

    catalog = techniques.list_inspectable_classes()
    if not target:
        rows = [
            {"name": name, "module": mod, "attr": attr}
            for name, (mod, attr) in sorted(catalog.items())
        ]
        print(render_data_as_toon(["name", "module", "attr"], rows))
        return

    match = catalog.get(target)
    if match is None:
        _fail(
            f"unknown inspectable class {target!r}; expected one of {sorted(catalog)}",
            next_command="kalibrium technique params",
        )
    mod_name, attr_name = match
    cls = getattr(importlib.import_module(mod_name), attr_name)
    print(toon_encode(techniques.inspect_class_params(cls)))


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
    from kalibrium import techniques

    try:
        document = techniques.describe(slug)
    except ValueError as exc:
        _fail(str(exc), next_command="kalibrium technique list")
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
        from kalibrium import regularization

        store = _store()
        try:
            detail = store.get_run(run)
        except KeyError as exc:
            _fail(str(exc).strip("'\""), next_command="kalibrium run list")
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
                    next_command=f"kalibrium run show {detail.id[:8]}",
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
            _fail(str(exc), next_command=f"kalibrium run show {detail.id[:8]}")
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
        attn: str = typer.Option(
            "auto",
            "--attn",
            help="Attention backend: auto | sdpa | eager | flash_attention_2 | kernels-community/flash-attn3 | kernels-community/flash-attn4",
        ),
        dtype: str = typer.Option(
            "auto",
            "--dtype",
            help="Inference precision: auto | bf16 | fp16 | fp32",
        ),
        merge_lora: bool = typer.Option(
            True,
            "--merge-lora/--no-merge-lora",
            help="Fuse LoRA adapters via merge_and_unload() before inference/quantization",
        ),
        quantize: str = typer.Option(
            "none",
            "--quantize",
            help="torchao quantization: none | int8_wo | int4_wo | fp8_wo | fp8_dq",
        ),
        compile: bool = typer.Option(
            False,
            "--compile/--no-compile",
            help="Compile inference forward graph with torch.compile (TorchInductor)",
        ),
        compile_mode: str = typer.Option(
            "reduce-overhead",
            "--compile-mode",
            help="Inductor mode: default | reduce-overhead | max-autotune | max-autotune-no-cudagraphs",
        ),
        sort_by_length: bool = typer.Option(
            True,
            "--sort-by-length/--no-sort-by-length",
            help="Bucket texts by descending length to cut padding waste (restores exact order)",
        ),
    ) -> None:
        """Score a CSV with a trained encoder checkpoint (supports LoRA merge, torchao, FA3/4 & torch.compile).

        A LoRA checkpoint saves adapters only: this loads its base model first,
        rebuilds custom heads (``config.arc_head``), fuses adapters by default
        (``--merge-lora``), and optionally applies ``torchao`` quantization and
        ``torch.compile`` for deployment throughput.

        Outputs: checkpoint,adapter,merged_lora,attn_implementation,quantization,compiled,rows,rows_per_s,labels,threshold_source,positive_rate
        """
        import time

        from kalibrium.serving import EncoderClassifier, load_thresholds

        frame = _read_csv(csv)
        _require_columns(frame, [text_col], "kalibrium predict")
        label_names = [part.strip() for part in labels.split(",") if part.strip()]
        cuts = load_thresholds(thresholds_path) if thresholds_path else threshold

        try:
            classifier = EncoderClassifier.load(
                checkpoint,
                device=device,
                labels=label_names or None,
                attn_implementation=attn,
                dtype=dtype,
                merge_lora=merge_lora,
                quantize=quantize,
                compile=compile,
                compile_mode=compile_mode,
                sort_by_length=sort_by_length,
            )
            texts = frame[text_col].astype(str).tolist()
            t0 = time.perf_counter()
            proba = classifier.predict_proba(
                texts,
                batch_size=batch_size,
                max_length=max_length,
                sort_by_length=sort_by_length,
            )
            elapsed = max(1e-6, time.perf_counter() - t0)
            predicted = classifier.binarize(proba, cuts)
        except (FileNotFoundError, ValueError) as exc:
            _fail(str(exc), next_command="kalibrium predict --help")

        names = classifier.labels or [f"label_{i}" for i in range(proba.shape[1])]
        if len(names) != proba.shape[1]:
            _fail(
                f"{len(names)} label names for {proba.shape[1]} probability columns",
                next_command="kalibrium predict --labels <names in column order>",
            )

        if output:
            import polars as pl

            out = frame.with_columns(
                [
                    pl.Series(f"proba_{name}", proba[:, index])
                    for index, name in enumerate(names)
                ]
                + [
                    pl.Series(
                        "pred",
                        [
                            ", ".join(
                                name for i, name in enumerate(names) if row[i] == 1
                            )
                            for row in predicted
                        ],
                    )
                ]
            )
            out.write_csv(output)
            print(f"wrote {out.height} rows to {output}")

        print(
            toon_encode(
                {
                    "checkpoint": str(checkpoint),
                    "adapter": classifier.is_adapter,
                    "merged_lora": classifier.merged_lora,
                    "attn_implementation": classifier.attn_implementation,
                    "quantization": classifier.quantization,
                    "compiled": classifier.compiled,
                    "rows": len(frame),
                    "rows_per_s": round(len(frame) / elapsed, 2),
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
