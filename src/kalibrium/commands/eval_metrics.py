"""Evaluation metrics, split reports, calibration and conformal prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import polars as pl
import typer
from kalibrium import layout
from kalibrium.commands.shared import (
    _emit,
    _fail,
    _float_list,
    _matrix,
    _metric_lower_is_better,
    _parse_labels,
    _read_csv,
    _require_columns,
    _split_list,
    _store,
)
from kalibrium.store import Store

metrics_app = typer.Typer(
    help="Metrics: compute from a CSV, with per-group table.", no_args_is_help=True
)
calibrate_app = typer.Typer(
    help="Calibration reports and calibrators.", no_args_is_help=True
)
conformal_app = typer.Typer(help="Conformal prediction reports.", no_args_is_help=True)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
@metrics_app.command("compute")
def metrics_compute(
    csv: Annotated[Path, typer.Argument(help="CSV/parquet with truth and predictions")],
    true_col: str = typer.Option(..., "--true-col", help="Ground-truth column"),
    pred_col: str = typer.Option(..., "--pred-col", help="Predicted label/column"),
    proba_cols: str = typer.Option(
        None, "--proba-cols", help="Probability columns, one per class"
    ),
    classes: str = typer.Option(None, "--classes", help="Class order, comma separated"),
    proba_classes: str = typer.Option(
        None,
        "--proba-classes",
        help="Labels of the probability columns when they are a subset of --classes (e.g. 1,2,3,4 with ND)",
    ),
    group_col: str = typer.Option(
        None, "--group-col", help="Group column for the per-group table"
    ),
    carry_cols: str = typer.Option(
        None,
        "--carry-cols",
        help="Comma-separated context columns copied into errors.csv (id, date/month, stage, text)",
    ),
    run: str = typer.Option(None, "--run", help="Run ref to log the metrics into"),
    split: str = typer.Option(
        "test", "--split", help="Split name stored with the metrics"
    ),
    task: str = typer.Option(
        "classification", "--task", help="classification | regression"
    ),
) -> None:
    """Score a CSV of predictions, optionally logging into a run.

    Outputs: metrics,by_group,logged
    """
    import numpy as np
    from kalibrium import metrics as metric_ops

    frame = _read_csv(csv)
    _require_columns(frame, [true_col, pred_col, group_col], "kalibrium metrics compute")
    labels = _parse_labels(classes)
    result: dict[str, Any] = {}
    by_group: list[dict[str, Any]] = []

    if task == "regression":
        truth = np.asarray(frame[true_col].to_numpy(), dtype=float)
        pred = np.asarray(frame[pred_col].to_numpy(), dtype=float)
        result = metric_ops.regression_metrics(truth, pred)
        if group_col:
            if group_col not in frame.columns:
                _fail(
                    f"missing group column {group_col!r}",
                    next_command="kalibrium metrics compute --help",
                )
            for raw_group in frame[group_col].unique(maintain_order=True).to_list():
                chunk = frame.filter(
                    pl.col(group_col).is_null()
                    if raw_group is None
                    else pl.col(group_col) == raw_group
                )
                if chunk.is_empty():
                    continue
                group_truth = np.asarray(chunk[true_col].to_numpy(), dtype=float)
                group_pred = np.asarray(chunk[pred_col].to_numpy(), dtype=float)
                row: dict[str, Any] = {
                    "group": "(missing)" if raw_group is None else raw_group
                }
                row.update(metric_ops.regression_metrics(group_truth, group_pred))
                by_group.append(row)
    elif task == "classification":
        result = metric_ops.classification_metrics(
            frame[true_col], frame[pred_col], labels=labels
        )
        if proba_cols:
            proba_columns = _split_list(proba_cols)
            proba = _matrix(
                frame, proba_columns, "kalibrium metrics compute", allow_nan=True
            )
            resolved = (
                _parse_labels(proba_classes)
                or labels
                or sorted({str(value) for value in frame[true_col].unique().to_list()})
            )
            if proba.shape[1] != len(resolved):
                _fail(
                    f"{len(proba_columns)} probability columns for {len(resolved)} classes; pass --classes or --proba-classes",
                    next_command="kalibrium metrics compute --help",
                )
            truth_values = frame[true_col].cast(pl.String).fill_null("nan")
            known = truth_values.is_in([str(value) for value in resolved]).fill_null(
                False
            )
            known = known & pl.Series(np.isfinite(proba).all(axis=1))
            if bool(known.any()):
                result.update(
                    metric_ops.probabilistic_metrics(
                        truth_values.filter(known),
                        proba[known.to_numpy()],
                        resolved,
                    )
                )
        if group_col:
            grouped = metric_ops.metrics_by_group(
                frame, group_col, true_col, pred_col, labels=labels
            )
            by_group = grouped.to_dicts()
    else:
        _fail(
            f"unknown task {task!r}; expected classification or regression",
            next_command="kalibrium metrics compute --help",
        )

    logged: dict[str, Any] | None = None
    report: dict[str, Any] | None = None
    if run:
        store = _store()
        try:
            run_id = store.resolve_run_id(run)
        except KeyError as exc:
            _fail(str(exc).strip("'\""), next_command="kalibrium run list")
        values = metric_ops.to_metric_values(result, split=split)
        for row in by_group:
            group = str(row.get("group", ""))
            values.extend(metric_ops.to_metric_values(row, split=split, group=group))
        store.log_metrics(run_id, values)
        logged = {
            "run_id": run_id,
            "split": split,
            "metric_values": len(values),
            "keys": sorted({value.key for value in values}),
        }
        report = _write_split_report(
            store,
            run_id,
            split,
            frame,
            true_col,
            pred_col,
            proba_cols,
            labels,
            _parse_labels(proba_classes),
            group_col,
            task,
            carry_cols,
        )

    _emit({"metrics": result, "by_group": by_group, "logged": logged, "report": report})


def _paired_classification_bootstrap(
    y_true: Any,
    y_a: Any,
    y_b: Any,
    labels: list[str],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, tuple[Any, Any]]:
    """Run paired bootstrap resampling for hard-label classification metrics.

    Purpose: Compute paired bootstrap distributions for model A and model B on
    the exact same resampled rows so correlated predictions cancel variance.
    Logic: For <= 50 classes, compress rows into the 3D joint contingency tensor
    ``[true, pred_a, pred_b]`` and draw multinomial resamples in O(C^3); fall
    back to index resampling for larger label sets.

    Args:
        y_true: Ground-truth series or array.
        y_a: Prediction A series or array.
        y_b: Prediction B series or array.
        labels: Ordered label universe.
        n_boot: Number of bootstrap draws.
        seed: Random seed.

    Returns:
        Mapping ``metric_key -> (draws_a, draws_b)`` numpy arrays.
    """
    import numpy as np
    from kalibrium import bootstrap_stats

    n_rows = len(y_true)
    n_classes = len(labels)
    rng = np.random.default_rng(seed)
    metric_keys = bootstrap_stats.SUPPORTED_METRICS
    draws_a = {key: np.empty(n_boot, dtype=float) for key in metric_keys}
    draws_b = {key: np.empty(n_boot, dtype=float) for key in metric_keys}

    if n_classes <= 50:
        label_to_idx = {label: idx for idx, label in enumerate(labels)}
        t_idx = np.fromiter(
            (label_to_idx[str(v)] for v in y_true), dtype=np.int64, count=n_rows
        )
        a_idx = np.fromiter(
            (label_to_idx[str(v)] for v in y_a), dtype=np.int64, count=n_rows
        )
        b_idx = np.fromiter(
            (label_to_idx[str(v)] for v in y_b), dtype=np.int64, count=n_rows
        )
        flat = (t_idx * n_classes + a_idx) * n_classes + b_idx
        joint = np.bincount(flat, minlength=n_classes**3).reshape(
            (n_classes, n_classes, n_classes)
        )
        probs = joint.ravel() / float(n_rows)
        for boot_i in range(n_boot):
            sampled = rng.multinomial(n_rows, probs).reshape(
                (n_classes, n_classes, n_classes)
            )
            ma = bootstrap_stats.metrics_from_confusion(sampled.sum(axis=2), labels)
            mb = bootstrap_stats.metrics_from_confusion(sampled.sum(axis=1), labels)
            for key in metric_keys:
                draws_a[key][boot_i] = ma[key]
                draws_b[key][boot_i] = mb[key]
        return {key: (draws_a[key], draws_b[key]) for key in metric_keys}

    from kalibrium import metrics as metric_ops

    t_arr = np.asarray(
        y_true.to_numpy() if hasattr(y_true, "to_numpy") else y_true, dtype=object
    )
    a_arr = np.asarray(
        y_a.to_numpy() if hasattr(y_a, "to_numpy") else y_a, dtype=object
    )
    b_arr = np.asarray(
        y_b.to_numpy() if hasattr(y_b, "to_numpy") else y_b, dtype=object
    )
    for boot_i in range(n_boot):
        idx = rng.integers(0, n_rows, size=n_rows)
        ma = metric_ops.classification_metrics(t_arr[idx], a_arr[idx], labels=labels)
        mb = metric_ops.classification_metrics(t_arr[idx], b_arr[idx], labels=labels)
        for key in metric_keys:
            draws_a[key][boot_i] = float(ma[key])
            draws_b[key][boot_i] = float(mb[key])
    return {key: (draws_a[key], draws_b[key]) for key in metric_keys}


@metrics_app.command("compare")
def metrics_compare(
    csv: Annotated[
        Path, typer.Argument(help="CSV/parquet with truth and two prediction columns")
    ],
    true_col: str = typer.Option(..., "--true-col", help="Ground-truth column"),
    pred_a: str = typer.Option(..., "--pred-a", help="Prediction column A (baseline)"),
    pred_b: str = typer.Option(..., "--pred-b", help="Prediction column B (candidate)"),
    classes: str = typer.Option(None, "--classes", help="Class order, comma separated"),
    group_col: str = typer.Option(
        None, "--group-col", help="Optional group column for paired group deltas"
    ),
    task: str = typer.Option(
        "classification", "--task", help="classification | regression"
    ),
    bootstrap: int = typer.Option(
        500, "--bootstrap", help="Paired bootstrap resamples (0 = point estimate only)"
    ),
    ci_level: float = typer.Option(
        0.95, "--ci-level", help="Confidence level for paired delta CIs"
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
) -> None:
    """Compare two prediction columns on the same rows with a paired bootstrap test.

    Outputs: n_rows,task,pred_a,pred_b,bootstrap,ci_level,comparisons[]{metric,a,b,delta,lo,hi,p_value,significant,winner},by_group
    """
    import numpy as np
    from kalibrium import metrics as metric_ops

    if bootstrap < 0:
        _fail("--bootstrap must be >= 0", next_command="kalibrium metrics compare --help")
    if not 0 < ci_level < 1:
        _fail(
            "--ci-level must be in (0, 1)", next_command="kalibrium metrics compare --help"
        )
    if task not in {"classification", "regression"}:
        _fail(
            f"unknown task {task!r}; expected classification or regression",
            next_command="kalibrium metrics compare --help",
        )

    frame = _read_csv(csv)
    _require_columns(
        frame, [true_col, pred_a, pred_b, group_col], "kalibrium metrics compare"
    )
    if frame.is_empty():
        _fail("input file has 0 rows", next_command="kalibrium metrics compare --help")

    labels = _parse_labels(classes)
    boot_draws: dict[str, tuple[Any, Any]] = {}
    if task == "regression":
        truth = np.asarray(frame[true_col].to_numpy(), dtype=float)
        arr_a = np.asarray(frame[pred_a].to_numpy(), dtype=float)
        arr_b = np.asarray(frame[pred_b].to_numpy(), dtype=float)
        point_a = metric_ops.regression_metrics(truth, arr_a)
        point_b = metric_ops.regression_metrics(truth, arr_b)
        metric_keys = [
            k for k in point_a if isinstance(point_a[k], (int, float)) and k != "n"
        ]
        if bootstrap > 0:
            rng = np.random.default_rng(seed)
            n_rows = len(truth)
            draws_a = {key: np.empty(bootstrap, dtype=float) for key in metric_keys}
            draws_b = {key: np.empty(bootstrap, dtype=float) for key in metric_keys}
            for boot_i in range(bootstrap):
                idx = rng.integers(0, n_rows, size=n_rows)
                ma = metric_ops.regression_metrics(truth[idx], arr_a[idx])
                mb = metric_ops.regression_metrics(truth[idx], arr_b[idx])
                for key in metric_keys:
                    draws_a[key][boot_i] = float(ma[key])
                    draws_b[key][boot_i] = float(mb[key])
            boot_draws = {key: (draws_a[key], draws_b[key]) for key in metric_keys}
    else:
        y_true = frame[true_col].cast(pl.String).fill_null("nan")
        y_a = frame[pred_a].cast(pl.String).fill_null("nan")
        y_b = frame[pred_b].cast(pl.String).fill_null("nan")
        point_a = metric_ops.classification_metrics(y_true, y_a, labels=labels)
        point_b = metric_ops.classification_metrics(y_true, y_b, labels=labels)
        metric_keys = [
            k
            for k in point_a
            if isinstance(point_a[k], (int, float)) and k not in {"n", "n_classes"}
        ]
        if bootstrap > 0:
            label_universe = (
                [str(lbl) for lbl in labels]
                if labels
                else sorted(
                    {
                        *y_true.unique().to_list(),
                        *y_a.unique().to_list(),
                        *y_b.unique().to_list(),
                    }
                )
            )
            boot_draws = _paired_classification_bootstrap(
                y_true, y_a, y_b, label_universe, n_boot=bootstrap, seed=seed
            )

    comparisons: list[dict[str, Any]] = []
    alpha_lo = (1.0 - ci_level) * 50.0
    alpha_hi = (1.0 + ci_level) * 50.0
    for key in metric_keys:
        val_a = float(point_a[key])
        val_b = float(point_b[key])
        delta = val_b - val_a
        lower_is_better = _metric_lower_is_better(key)
        row: dict[str, Any] = {
            "metric": key,
            "a": round(val_a, 6),
            "b": round(val_b, 6),
            "delta": round(delta, 6),
            "lo": None,
            "hi": None,
            "p_value": None,
            "significant": None,
            "winner": (
                pred_b
                if (delta < 0 if lower_is_better else delta > 0)
                else (pred_a if delta != 0 else "tie")
            ),
        }
        if key in boot_draws:
            da, db = boot_draws[key]
            deltas = db - da
            lo, hi = np.percentile(deltas, [alpha_lo, alpha_hi])
            p_val = float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0)))
            row["lo"] = round(float(lo), 6)
            row["hi"] = round(float(hi), 6)
            row["p_value"] = round(min(1.0, p_val), 6)
            row["significant"] = bool(lo > 0.0 or hi < 0.0)
        comparisons.append(row)

    by_group: list[dict[str, Any]] = []
    if group_col and task == "classification":
        grouped_pairs = [
            (key[0] if isinstance(key, tuple) else key, sub)
            for key, sub in frame.filter(pl.col(group_col).is_not_null()).group_by(
                group_col
            )
        ]
        try:
            grouped_pairs.sort(key=lambda item: item[0])
        except TypeError:
            grouped_pairs.sort(key=lambda item: str(item[0]))
        for group_val, sub in grouped_pairs:
            sub_a = metric_ops.classification_metrics(
                sub[true_col].cast(pl.String).fill_null("nan"),
                sub[pred_a].cast(pl.String).fill_null("nan"),
                labels=labels,
            )
            sub_b = metric_ops.classification_metrics(
                sub[true_col].cast(pl.String).fill_null("nan"),
                sub[pred_b].cast(pl.String).fill_null("nan"),
                labels=labels,
            )
            by_group.append(
                {
                    "group": str(group_val),
                    "n": int(len(sub)),
                    "accuracy_a": round(float(sub_a["accuracy"]), 6),
                    "accuracy_b": round(float(sub_b["accuracy"]), 6),
                    "delta_accuracy": round(
                        float(sub_b["accuracy"] - sub_a["accuracy"]), 6
                    ),
                    "f1_macro_a": round(float(sub_a["f1_macro"]), 6),
                    "f1_macro_b": round(float(sub_b["f1_macro"]), 6),
                    "delta_f1_macro": round(
                        float(sub_b["f1_macro"] - sub_a["f1_macro"]), 6
                    ),
                }
            )

    _emit(
        {
            "n_rows": int(len(frame)),
            "task": task,
            "pred_a": pred_a,
            "pred_b": pred_b,
            "bootstrap": bootstrap,
            "ci_level": ci_level,
            "comparisons": comparisons,
            "by_group": by_group,
        }
    )


def _write_split_report(
    store: Store,
    run_id: str,
    split: str,
    frame: Any,
    true_col: str,
    pred_col: str,
    proba_cols: str | None,
    labels: list[Any] | None,
    proba_labels: list[Any] | None,
    group_col: str | None,
    task: str,
    carry_cols: str | None,
) -> dict[str, Any]:
    """Write ``results/<run>/<split>/`` and the split's figures."""
    from kalibrium import evaluation
    from kalibrium import metrics as metric_ops

    run = store.get_run(run_id)
    if not run.run_dir:
        _fail(
            f"run {run_id[:8]} has no results folder; re-run the training",
            next_command=f"kalibrium run show {run_id[:8]}",
        )
    target = store.abs(run.run_dir) / split
    proba = None
    if proba_cols:
        proba = _matrix(
            frame, _split_list(proba_cols), "kalibrium metrics compute", allow_nan=True
        )
    summary = evaluation.evaluate_split(
        target,
        split=split,
        y_true=frame[true_col],
        y_pred=frame[pred_col],
        proba=proba,
        classes=labels,
        proba_classes=proba_labels,
        group=frame[group_col] if group_col else None,
        task=task,
        rows=frame,
        carry_columns=_split_list(carry_cols) or None,
    )
    figures: list[str] = []
    toon_file: str | None = None
    report_payload = summary.get("toon")
    if report_payload is not None:
        from kalibrium import evaluation

        toon_dir = target.parent / "toon"
        toon_dir.mkdir(parents=True, exist_ok=True)
        toon_path = toon_dir / f"{split}.toon"
        toon_path.write_text(evaluation.toon_text(report_payload), encoding="utf-8")
        toon_file = str(toon_path)
    if task == "classification":
        import matplotlib.pyplot as plt
        from kalibrium import plots

        label_list = [
            str(value) for value in (labels or sorted(set(frame[true_col].to_list())))
        ]
        matrix = metric_ops.confusion(
            frame[true_col], frame[pred_col], labels=label_list
        )
        graph_dir = layout.graphs_dir(store.root, run.experiment) / split
        graph_dir.mkdir(parents=True, exist_ok=True)
        figure = plots.plot_confusion_pair(matrix.astype(float).tolist(), label_list)
        figures.append(str(plots.save_figure(figure, graph_dir / "confusion_pair.png")))
        plt.close(figure)
        curve_path = target / "reliability.csv"
        if curve_path.exists():
            figure = plots.plot_reliability_diagram(pl.read_csv(curve_path))
            figures.append(
                str(plots.save_figure(figure, graph_dir / "reliability.png"))
            )
            plt.close(figure)
    for path in figures:
        store.add_artifact(run_id, "figure", store.rel(path), None)
    return {
        "directory": summary["directory"],
        "split": split,
        "files": summary["files"],
        "toon": toon_file,
        "figures": figures,
    }


# ---------------------------------------------------------------------------
# calibration and conformal
# ---------------------------------------------------------------------------
@calibrate_app.command("report")
def calibrate_report(
    csv: Annotated[
        Path, typer.Argument(help="CSV/parquet with truth and probabilities")
    ],
    true_col: str = typer.Option(..., "--true-col", help="Ground-truth column"),
    proba_cols: str = typer.Option(
        ..., "--proba-cols", help="Probability columns, one per class"
    ),
    classes: str = typer.Option(..., "--classes", help="Class order, comma separated"),
    bins: int = typer.Option(15, "--bins", help="Number of reliability bins"),
    strategy: str = typer.Option("uniform", "--strategy", help="uniform | quantile"),
) -> None:
    """Calibration report and reliability curve.

    Outputs: report,reliability[]{bin_lo,bin_hi,confidence,accuracy,count}
    """
    from kalibrium import calibration

    frame = _read_csv(csv)
    columns = _split_list(proba_cols)
    labels = _parse_labels(classes) or []
    proba = _matrix(frame, columns, "kalibrium calibrate report")
    try:
        report = calibration.calibration_report(
            frame[true_col], proba, labels, n_bins=bins, strategy=strategy
        )
        curve = calibration.reliability_curve(
            frame[true_col], proba, labels, n_bins=bins, strategy=strategy
        )
    except ValueError as exc:
        _fail(str(exc), next_command="kalibrium calibrate report --help")
    _emit(
        {
            "n": len(frame),
            "classes": labels,
            "bins": bins,
            "strategy": strategy,
            "report": report,
            "reliability": curve.to_dicts(),
        }
    )


@calibrate_app.command("quantile")
def calibrate_quantile(
    csv: Annotated[
        Path, typer.Argument(help="CSV/parquet with truth and quantile predictions")
    ],
    true_col: str = typer.Option(..., "--true-col", help="Ground-truth column"),
    pred_col: str = typer.Option(..., "--pred-col", help="Predicted quantile column"),
    level: float = typer.Option(0.5, "--level", help="Quantile level in (0, 1)"),
    n_bins: int = typer.Option(
        20, "--bins", help="Number of isotonic calibration bins"
    ),
    calib_frac: float = typer.Option(
        0.5, "--calib-frac", help="Fraction used to calibrate the monotone map"
    ),
    calib_mode: str = typer.Option(
        "temporal", "--calib-mode", help="random | temporal (calibration rows first)"
    ),
    seed: int = typer.Option(0, "--seed", help="Seed for random calibration split"),
) -> None:
    """Fit a monotone quantile recalibrator and report before/after metrics.

    Outputs: n,n_cal,n_test,level,calib_mode,bins,before{coverage,pinball},after{coverage,pinball}
    """
    import numpy as np
    from kalibrium import calibration
    from kalibrium.metrics import pinball_loss

    frame = _read_csv(csv)
    _require_columns(frame, [true_col, pred_col], "kalibrium calibrate quantile")
    truth = np.asarray(frame[true_col].cast(pl.Float64).to_numpy(), dtype=float)
    predictions = np.asarray(frame[pred_col].cast(pl.Float64).to_numpy(), dtype=float)
    if not (np.all(np.isfinite(truth)) and np.all(np.isfinite(predictions))):
        _fail(
            "true and predicted columns must be finite",
            next_command="kalibrium calibrate quantile --help",
        )
    if not 0.0 < calib_frac < 1.0:
        _fail(
            "--calib-frac must be in (0, 1)",
            next_command="kalibrium calibrate quantile --help",
        )
    if calib_mode not in {"random", "temporal"}:
        _fail(
            f"unknown --calib-mode {calib_mode!r}; expected random or temporal",
            next_command="kalibrium calibrate quantile --help",
        )
    n_rows = truth.size
    if calib_mode == "random":
        order = np.random.default_rng(seed).permutation(n_rows)
    else:
        order = np.arange(n_rows)
    n_cal = max(1, min(n_rows - 1, int(round(n_rows * calib_frac))))
    cal_index, test_index = order[:n_cal], order[n_cal:]
    try:
        calibrator = calibration.QuantileIsotonicCalibrator(level=level, n_bins=n_bins)
        calibrator.fit(predictions[cal_index], truth[cal_index])
        calibrated = calibrator.predict(predictions[test_index])
    except ValueError as exc:
        _fail(str(exc), next_command="kalibrium calibrate quantile --help")
    before_pred = predictions[test_index]
    after_truth = truth[test_index]
    _emit(
        {
            "n": int(n_rows),
            "n_cal": int(cal_index.size),
            "n_test": int(test_index.size),
            "level": float(level),
            "calib_mode": calib_mode,
            "bins": int(n_bins),
            "before": {
                "coverage": float(np.mean(after_truth <= before_pred)),
                "pinball": float(pinball_loss(after_truth, before_pred, level)),
            },
            "after": {
                "coverage": float(np.mean(after_truth <= calibrated)),
                "pinball": float(pinball_loss(after_truth, calibrated, level)),
            },
        }
    )


@conformal_app.command("report")
def conformal_report(
    csv: Annotated[
        Path, typer.Argument(help="CSV/parquet with truth and probabilities")
    ],
    true_col: str = typer.Option(..., "--true-col", help="Ground-truth column"),
    proba_cols: str = typer.Option(
        None, "--proba-cols", help="Probability columns, one per class"
    ),
    classes: str = typer.Option(None, "--classes", help="Class order, comma separated"),
    task: str = typer.Option(
        "classification", "--task", help="classification | regression"
    ),
    lo_col: str = typer.Option(
        None, "--lo-col", help="Lower quantile column (regression)"
    ),
    hi_col: str = typer.Option(
        None, "--hi-col", help="Upper quantile column (regression)"
    ),
    calib_mode: str = typer.Option(
        "random", "--calib-mode", help="random | temporal (regression)"
    ),
    levels: str = typer.Option(
        "0.8,0.9,0.95", "--levels", help="Confidence levels, comma separated"
    ),
    score: str = typer.Option("lac", "--score", help="lac | aps | raps"),
    calib_frac: float = typer.Option(
        0.5, "--calib-frac", help="Fraction used to calibrate qhat"
    ),
    randomized: bool | None = typer.Option(
        None,
        "--randomized/--no-randomized",
        help=(
            "APS/RAPS randomised score (default: on, MAPIE include_last_label='randomized'). "
            "--no-randomized keeps the deterministic score, which over-covers. "
            "LAC ignores this flag."
        ),
    ),
    seed: int = typer.Option(
        0,
        "--seed",
        help="Seed for the calibration split shuffle and the APS/RAPS randomisation",
    ),
) -> None:
    """Conformal coverage and set size (classification) or intervals (regression).

    Classification uses the calibration-preserving randomised APS/RAPS score;
    pass --no-randomized for the deterministic variant. Regression requires
    --lo-col/--hi-col and supports --calib-mode temporal for ordered data
    (calibration rows must precede test rows).

    Outputs classification:
    n,n_cal,n_test,score,randomized,seed,curve[]{level,coverage,mean_set_size,empty_rate}
    Outputs regression:
    n,n_cal,n_test,calib_mode,curve[]{level,coverage,mean_width,winkler}
    """
    import numpy as np
    from kalibrium import conformal
    from kalibrium.metrics import winkler_score

    frame = _read_csv(csv)
    grid = _float_list(levels, "levels")
    if not 0.0 < calib_frac < 1.0:
        _fail(
            "--calib-frac must be in (0, 1)",
            next_command="kalibrium conformal report --help",
        )
    if task == "regression":
        if not lo_col or not hi_col:
            _fail(
                "--task regression requires --lo-col and --hi-col",
                next_command="kalibrium conformal report --help",
            )
        if calib_mode not in {"random", "temporal"}:
            _fail(
                f"unknown --calib-mode {calib_mode!r}; expected random or temporal",
                next_command="kalibrium conformal report --help",
            )
        _require_columns(frame, [true_col, lo_col, hi_col], "kalibrium conformal report")
        truth = np.asarray(frame[true_col].cast(pl.Float64).to_numpy(), dtype=float)
        low = np.asarray(frame[lo_col].cast(pl.Float64).to_numpy(), dtype=float)
        high = np.asarray(frame[hi_col].cast(pl.Float64).to_numpy(), dtype=float)
        if not (
            np.all(np.isfinite(truth))
            and np.all(np.isfinite(low))
            and np.all(np.isfinite(high))
        ):
            _fail(
                "regression columns contain NaN or infinite values",
                next_command="kalibrium conformal report --help",
            )
        n_rows = truth.size
        if calib_mode == "random":
            order = np.random.default_rng(seed).permutation(n_rows)
        else:
            order = np.arange(n_rows)
        n_cal = max(1, min(n_rows - 1, int(round(n_rows * calib_frac))))
        cal_index, test_index = order[:n_cal], order[n_cal:]
        curve_rows: list[dict[str, Any]] = []
        for level in grid:
            try:
                cqr = conformal.ConformalizedQuantileRegressor(confidence_level=level)
                cqr.conformalize(low[cal_index], high[cal_index], truth[cal_index])
                test_lo, test_hi = cqr.predict_interval(
                    low[test_index], high[test_index]
                )
                interval = conformal.interval_metrics(
                    truth[test_index], test_lo, test_hi
                )
                score_value = winkler_score(
                    truth[test_index], test_lo, test_hi, 1.0 - level
                )
            except ValueError as exc:
                _fail(str(exc), next_command="kalibrium conformal report --help")
            curve_rows.append(
                {
                    "level": float(level),
                    "coverage": interval["coverage"],
                    "mean_width": interval["mean_width"],
                    "winkler": score_value,
                }
            )
        _emit(
            {
                "n": int(n_rows),
                "n_cal": int(cal_index.size),
                "n_test": int(test_index.size),
                "calib_mode": calib_mode,
                "curve": curve_rows,
            }
        )
        return
    if task != "classification":
        _fail(
            f"unknown task {task!r}; expected classification or regression",
            next_command="kalibrium conformal report --help",
        )
    if not proba_cols or not classes:
        _fail(
            "--proba-cols and --classes are required for classification",
            next_command="kalibrium conformal report --help",
        )
    columns = _split_list(proba_cols)
    labels = _parse_labels(classes) or []
    proba = _matrix(frame, columns, "kalibrium conformal report")
    n_rows = len(frame)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_rows)
    n_cal = max(1, min(n_rows - 1, int(round(n_rows * calib_frac))))
    cal_index, test_index = order[:n_cal], order[n_cal:]
    truth = frame[true_col].to_numpy()
    try:
        curve = conformal.coverage_curve(
            proba[cal_index],
            truth[cal_index],
            proba[test_index],
            truth[test_index],
            labels,
            grid,
            score=score,
            randomized=randomized,
            seed=seed,
        )
    except ValueError as exc:
        _fail(str(exc), next_command="kalibrium conformal report --help")
    effective = (
        False
        if score == "lac"
        else score in ("aps", "raps")
        if randomized is None
        else randomized
    )
    _emit(
        {
            "n": n_rows,
            "n_cal": int(cal_index.size),
            "n_test": int(test_index.size),
            "classes": labels,
            "score": score,
            "randomized": effective,
            "seed": seed,
            "curve": curve.to_dicts(),
        }
    )
