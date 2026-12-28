"""Chart-rendering handlers invoked by ``kalibrium plot``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kalibrium.commands.shared import (
    _fail,
    _float_list,
    _matrix,
    _metric_lower_is_better,
    _parse_labels,
    _require_columns,
    _save_figure,
    _split_list,
    _store,
)


def _plot_confusion(
    plots: Any,
    frame: Any,
    true_col: str | None,
    pred_col: str | None,
    labels: str | None,
    title: str | None,
    triple: bool,
    counts: bool,
    out: Path | None,
    experiment: str | None,
) -> None:
    from kalibrium import metrics as metric_ops

    if frame is None or not true_col or not pred_col:
        _fail(
            "confusion needs --csv, --true-col and --pred-col",
            next_command="kalibrium plot --help",
        )
    _require_columns(frame, [true_col, pred_col], "kalibrium plot confusion")
    label_list = _parse_labels(labels) or sorted(
        {str(value) for value in frame[true_col].unique()}
        | {str(value) for value in frame[pred_col].unique()}
    )
    matrix = metric_ops.confusion(frame[true_col], frame[pred_col], labels=label_list)
    if triple:
        try:
            from kalibrium import plots_ml
        except ImportError:
            _fail(
                "plots_ml is not installed in this build; rerun without --triple",
                next_command="kalibrium plot confusion --help",
            )
        fig = plots_ml.plot_confusion_triple(
            matrix,
            [str(label) for label in label_list],
            title=title,
            include_counts=counts,
        )
    elif counts:
        fig = plots.plot_confusion_matrix(
            matrix, [str(label) for label in label_list], title=title
        )
    else:
        fig = plots.plot_confusion_pair(
            matrix, [str(label) for label in label_list], title=title
        )
    _save_figure(fig, "confusion", out, experiment)


def _plot_reliability(
    plots: Any,
    frame: Any,
    true_col: str | None,
    proba_cols: str | None,
    classes: str | None,
    bins: int,
    title: str | None,
    out: Path | None,
    experiment: str | None = None,
) -> None:
    from kalibrium import calibration

    if not true_col or not proba_cols:
        _fail(
            "reliability needs --true-col, --proba-cols and --classes",
            next_command="kalibrium plot --help",
        )
    columns = _split_list(proba_cols)
    label_list = _parse_labels(classes) or []
    proba = _matrix(frame, columns, "kalibrium plot reliability")
    try:
        curve = calibration.reliability_curve(
            frame[true_col], proba, label_list, n_bins=bins
        )
        ece = calibration.expected_calibration_error(
            frame[true_col], proba, label_list, n_bins=bins
        )
    except ValueError as exc:
        _fail(str(exc), next_command="kalibrium plot reliability --help")
    fig = plots.plot_reliability_diagram(curve, ece=ece, title=title)
    _save_figure(fig, "reliability", out, experiment)


def _plot_coverage(
    plots: Any,
    frame: Any,
    true_col: str | None,
    proba_cols: str | None,
    classes: str | None,
    levels: str,
    score: str,
    calib_frac: float,
    randomized: bool | None,
    title: str | None,
    out: Path | None,
    experiment: str | None = None,
) -> None:
    import numpy as np
    from kalibrium import conformal

    if not true_col or not proba_cols:
        _fail(
            "coverage needs --true-col, --proba-cols and --classes",
            next_command="kalibrium plot --help",
        )
    columns = _split_list(proba_cols)
    label_list = _parse_labels(classes) or []
    proba = _matrix(frame, columns, "kalibrium plot coverage")
    grid = _float_list(levels, "levels")
    n_rows = len(frame)
    seed = 0
    order = np.random.default_rng(seed).permutation(n_rows)
    n_cal = max(1, min(n_rows - 1, int(round(n_rows * calib_frac))))
    truth = frame[true_col].to_numpy()
    try:
        curve = conformal.coverage_curve(
            proba[order[:n_cal]],
            truth[order[:n_cal]],
            proba[order[n_cal:]],
            truth[order[n_cal:]],
            label_list,
            grid,
            score=score,
            randomized=randomized,
            seed=seed,
        )
    except ValueError as exc:
        _fail(str(exc), next_command="kalibrium plot coverage --help")
    fig = plots.plot_coverage_curve(curve, title=title)
    _save_figure(fig, "coverage", out, experiment)


def _plot_learning_curve(
    plots: Any,
    run: str | None,
    metric: str | None,
    split: str | None,
    title: str | None,
    out: Path | None,
    experiment: str | None = None,
) -> None:
    if not run:
        _fail("learning-curve needs --run", next_command="kalibrium run list")
    store = _store()
    try:
        detail = store.get_run(run)
    except KeyError as exc:
        _fail(str(exc).strip("'\""), next_command="kalibrium run list")
    experiment = experiment or detail.experiment
    if split:
        splits = [split]
    else:
        present = {item.split for item in detail.metrics}
        splits = [
            name for name in ("train", "valid", "eval", "test") if name in present
        ]
        if not splits:
            splits = [""]
    if metric:
        keys = [metric]
    else:
        available = sorted(
            {item.key for item in detail.metrics if item.split in splits}
        )
        priority = (
            "f1_macro",
            "balanced_accuracy",
            "accuracy",
            "rmse",
            "mae",
            "log_loss",
            "loss",
        )
        chosen = next(
            (name for name in priority if name in available),
            available[0] if available else "",
        )
        keys = [chosen] if chosen else []
    history: dict[str, list[tuple[int, float]]] = {}
    for split_name in splits:
        for key in keys:
            points = store.metric_history(detail.id, key, split_name)
            series = [
                (int(row["step"]), float(row["value"]))
                for row in points
                if row["value"] is not None
            ]
            if len(series) >= 2:
                label = f"{split_name}/{key}" if split_name else key
                history[label] = series
    if not history:
        _fail(
            f"run {detail.id[:8]} has no metric history with at least two steps on split {split!r}; "
            "log metrics with a step in the training loop",
            next_command=f"kalibrium run show {detail.id[:8]}",
        )
    fig = plots.plot_learning_curve(
        history, title=title or f"Learning curves of {detail.experiment}"
    )
    _save_figure(fig, "learning-curve", out, experiment)


def _plot_leaderboard(
    plots: Any,
    metric: str | None,
    split: str | None,
    experiment: str | None,
    highlight: str | None,
    lower_is_better: bool | None,
    title: str | None,
    out: Path | None,
) -> None:
    import polars as pl

    if not metric:
        _fail("leaderboard needs --metric", next_command="kalibrium run list")
    store = _store()
    rows = store.metric_table([metric], split, experiment)
    if not rows:
        _fail(
            f"no run logged metric {metric!r}; try `kalibrium run list --experiment {experiment or '<exp>'}`",
            next_command="kalibrium run list",
        )
    frame = pl.DataFrame(rows)
    frame = frame.with_columns(
        pl.Series(
            "label",
            [
                f"{name} ({run_id[:6]})"
                for name, run_id in zip(frame["name"], frame["run_id"], strict=False)
            ],
        )
    )
    lower = (
        _metric_lower_is_better(metric) if lower_is_better is None else lower_is_better
    )
    focus = highlight
    if focus is None and not lower:
        focus = str(frame["label"][int(frame["value"].arg_max())])
    elif focus is None:
        focus = str(frame["label"][int(frame["value"].arg_min())])
    fig = plots.plot_leaderboard(
        frame,
        "label",
        "value",
        highlight=focus,
        title=title or f"{metric} leaderboard",
    )
    _save_figure(fig, "leaderboard", out, experiment)


def _plot_checkpoint_benchmark(
    plots: Any,
    experiment: str | None,
    metrics_cols: str | None,
    split: str | None,
    highlight: str | None,
    lower_is_better: bool | None,
    title: str | None,
    out: Path | None,
) -> None:
    import json

    import polars as pl

    store = _store()
    checkpoints = store.checkpoint_rows(experiment)
    if not checkpoints:
        _fail(
            "no checkpoint to benchmark; run a training that calls save_checkpoint",
            next_command="kalibrium ckpt list",
        )
    records: list[dict[str, Any]] = []
    for row in checkpoints:
        folder = store.abs(row["path"])
        metrics_file = folder / "metrics.json"
        if not metrics_file.exists():
            continue
        try:
            payload = json.loads(metrics_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        block = payload.get("metrics") if isinstance(payload, dict) else None
        if not isinstance(block, dict):
            continue
        aliases = [part for part in str(row["aliases"] or "").split(",") if part]
        step = row["step"]
        label = (
            f"{row['run_name']}@s{step}"
            if step is not None
            else f"{row['run_name']}#{row['id']}"
        )
        record: dict[str, Any] = {
            "label": label,
            "checkpoint_id": row["id"],
            "run": row["run_id"][:6],
            "aliases": aliases,
        }
        for name, entry in block.items():
            if not isinstance(entry, dict) or entry.get("value") is None:
                continue
            label = str(name)
            if split and not label.startswith(f"{split}/") and "/" in label:
                continue
            record[label] = entry["value"]
        records.append(record)
    if not records:
        _fail(
            "checkpoints carry no metrics.json value; log metrics before save_checkpoint",
            next_command="kalibrium ckpt show <ref>",
        )
    frame = pl.DataFrame(records)
    wanted = _split_list(metrics_cols)
    if wanted:
        missing = [column for column in wanted if column not in frame.columns]
        if missing:
            _fail(
                f"checkpoint metrics have no {missing}; available: {[c for c in frame.columns if c not in {'label', 'checkpoint_id', 'run'}]}",
                next_command="kalibrium plot checkpoint-benchmark --help",
            )
        chosen = wanted
    else:
        candidates = [
            column
            for column in frame.columns
            if column not in {"label", "checkpoint_id", "run", "aliases"}
            and "@" not in column
        ]
        if not candidates:
            candidates = [
                column
                for column in frame.columns
                if column not in {"label", "checkpoint_id", "run", "aliases"}
            ]
        chosen = candidates[:4]
    if not chosen:
        _fail(
            "no metric column available for the benchmark",
            next_command="kalibrium plot checkpoint-benchmark --help",
        )
    frame = frame.filter(
        pl.any_horizontal([pl.col(column).is_not_null() for column in chosen])
    )
    if frame.is_empty():
        _fail(
            "no checkpoint has a value for the chosen metrics",
            next_command="kalibrium plot checkpoint-benchmark --help",
        )
    seen: dict[str, int] = {}
    labels = []
    for index, label in enumerate(frame["label"].cast(pl.String)):
        count = seen.get(label, 0) + 1
        seen[label] = count
        labels.append(label if count == 1 else f"{label}#{index}")
    frame = frame.with_columns(pl.Series("label", labels))

    focus = None
    if highlight:
        for record in records:
            if (
                highlight == record["label"]
                or highlight in record["aliases"]
                or highlight == str(record["checkpoint_id"])
            ):
                focus = record["label"]
                break
        focus = focus or highlight
    if lower_is_better is None:
        directions: bool | dict[str, bool] = {
            metric: _metric_lower_is_better(metric) for metric in chosen
        }
    else:
        directions = lower_is_better
    fig = plots.plot_checkpoint_benchmark(
        frame,
        "label",
        chosen,
        title=title,
        highlight=focus,
        lower_is_better=directions,
    )
    _save_figure(fig, "checkpoint-benchmark", out, experiment)
