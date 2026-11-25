"""Evaluation metrics, split reports, calibration and conformal prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer
from ml_tool import layout
from ml_tool.commands.shared import (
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
from ml_tool.store import Store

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
    from ml_tool import metrics as metric_ops

    frame = _read_csv(csv)
    _require_columns(frame, [true_col, pred_col, group_col], "ml-cli metrics compute")
    labels = _parse_labels(classes)
    result: dict[str, Any] = {}
    by_group: list[dict[str, Any]] = []

    if task == "regression":
        if group_col:
            _fail(
                "--group-col is only supported with --task classification",
                next_command="ml-cli metrics compute --help",
            )
        truth = frame[true_col].to_numpy(dtype=float)
        pred = frame[pred_col].to_numpy(dtype=float)
        result = metric_ops.regression_metrics(truth, pred)
    elif task == "classification":
        result = metric_ops.classification_metrics(
            frame[true_col], frame[pred_col], labels=labels
        )
        if proba_cols:
            proba_columns = _split_list(proba_cols)
            proba = _matrix(
                frame, proba_columns, "ml-cli metrics compute", allow_nan=True
            )
            resolved = (
                _parse_labels(proba_classes)
                or labels
                or sorted({str(value) for value in frame[true_col].unique()})
            )
            if proba.shape[1] != len(resolved):
                _fail(
                    f"{len(proba_columns)} probability columns for {len(resolved)} classes; pass --classes or --proba-classes",
                    next_command="ml-cli metrics compute --help",
                )
            truth_values = frame[true_col].astype(str)
            known = truth_values.isin([str(value) for value in resolved]).to_numpy()
            known = known & np.isfinite(proba).all(axis=1)
            if known.any():
                result.update(
                    metric_ops.probabilistic_metrics(
                        truth_values[known], proba[known], resolved
                    )
                )
        if group_col:
            grouped = metric_ops.metrics_by_group(
                frame, group_col, true_col, pred_col, labels=labels
            )
            by_group = grouped.to_dict("records")
    else:
        _fail(
            f"unknown task {task!r}; expected classification or regression",
            next_command="ml-cli metrics compute --help",
        )

    logged: dict[str, Any] | None = None
    report: dict[str, Any] | None = None
    if run:
        store = _store()
        try:
            run_id = store.resolve_run_id(run)
        except KeyError as exc:
            _fail(str(exc).strip("'\""), next_command="ml-cli run list")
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
    from ml_tool import bootstrap_stats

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

    from ml_tool import metrics as metric_ops

    t_arr = np.asarray(y_true, dtype=object)
    a_arr = np.asarray(y_a, dtype=object)
    b_arr = np.asarray(y_b, dtype=object)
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
    from ml_tool import metrics as metric_ops

    if bootstrap < 0:
        _fail("--bootstrap must be >= 0", next_command="ml-cli metrics compare --help")
    if not 0 < ci_level < 1:
        _fail(
            "--ci-level must be in (0, 1)", next_command="ml-cli metrics compare --help"
        )
    if task not in {"classification", "regression"}:
        _fail(
            f"unknown task {task!r}; expected classification or regression",
            next_command="ml-cli metrics compare --help",
        )

    frame = _read_csv(csv)
    _require_columns(
        frame, [true_col, pred_a, pred_b, group_col], "ml-cli metrics compare"
    )
    if frame.empty:
        _fail("input file has 0 rows", next_command="ml-cli metrics compare --help")

    labels = _parse_labels(classes)
    boot_draws: dict[str, tuple[Any, Any]] = {}
    if task == "regression":
        truth = frame[true_col].to_numpy(dtype=float)
        arr_a = frame[pred_a].to_numpy(dtype=float)
        arr_b = frame[pred_b].to_numpy(dtype=float)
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
        y_true = frame[true_col].astype(str)
        y_a = frame[pred_a].astype(str)
        y_b = frame[pred_b].astype(str)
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
                else sorted({*y_true.unique(), *y_a.unique(), *y_b.unique()})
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
        for group_val, sub in frame.groupby(group_col, sort=True):
            sub_a = metric_ops.classification_metrics(
                sub[true_col].astype(str), sub[pred_a].astype(str), labels=labels
            )
            sub_b = metric_ops.classification_metrics(
                sub[true_col].astype(str), sub[pred_b].astype(str), labels=labels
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
    from ml_tool import evaluation
    from ml_tool import metrics as metric_ops

    run = store.get_run(run_id)
    if not run.run_dir:
        _fail(
            f"run {run_id[:8]} has no results folder; re-run the training",
            next_command=f"ml-cli run show {run_id[:8]}",
        )
    target = store.abs(run.run_dir) / split
    proba = None
    if proba_cols:
        proba = _matrix(
            frame, _split_list(proba_cols), "ml-cli metrics compute", allow_nan=True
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
        from ml_tool import evaluation

        toon_dir = target.parent / "toon"
        toon_dir.mkdir(parents=True, exist_ok=True)
        toon_path = toon_dir / f"{split}.toon"
        toon_path.write_text(evaluation.toon_text(report_payload), encoding="utf-8")
        toon_file = str(toon_path)
    if task == "classification":
        import matplotlib.pyplot as plt
        from ml_tool import plots

        label_list = [str(value) for value in (labels or sorted(set(frame[true_col])))]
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
            import pandas as pd

            figure = plots.plot_reliability_diagram(pd.read_csv(curve_path))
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
    from ml_tool import calibration

    frame = _read_csv(csv)
    columns = _split_list(proba_cols)
    labels = _parse_labels(classes) or []
    proba = _matrix(frame, columns, "ml-cli calibrate report")
    try:
        report = calibration.calibration_report(
            frame[true_col], proba, labels, n_bins=bins, strategy=strategy
        )
        curve = calibration.reliability_curve(
            frame[true_col], proba, labels, n_bins=bins, strategy=strategy
        )
    except ValueError as exc:
        _fail(str(exc), next_command="ml-cli calibrate report --help")
    _emit(
        {
            "n": len(frame),
            "classes": labels,
            "bins": bins,
            "strategy": strategy,
            "report": report,
            "reliability": curve.to_dict("records"),
        }
    )


@conformal_app.command("report")
def conformal_report(
    csv: Annotated[
        Path, typer.Argument(help="CSV/parquet with truth and probabilities")
    ],
    true_col: str = typer.Option(..., "--true-col", help="Ground-truth column"),
    proba_cols: str = typer.Option(
        ..., "--proba-cols", help="Probability columns, one per class"
    ),
    classes: str = typer.Option(..., "--classes", help="Class order, comma separated"),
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
    """Conformal coverage and set size over a grid of levels.

    Default is the calibration-preserving randomised APS/RAPS score; pass
    --no-randomized for the deterministic (over-covering) variant.

    Outputs: n,n_cal,n_test,score,randomized,seed,curve[]{level,coverage,mean_set_size,empty_rate}
    """
    import numpy as np
    from ml_tool import conformal

    frame = _read_csv(csv)
    columns = _split_list(proba_cols)
    labels = _parse_labels(classes) or []
    proba = _matrix(frame, columns, "ml-cli conformal report")
    grid = _float_list(levels, "levels")
    if not 0.0 < calib_frac < 1.0:
        _fail(
            "--calib-frac must be in (0, 1)",
            next_command="ml-cli conformal report --help",
        )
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
        _fail(str(exc), next_command="ml-cli conformal report --help")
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
            "curve": curve.to_dict("records"),
        }
    )
