"""End-to-end gallery of every chart in :mod:`kalibrium.plots`.

Usage::

    python -m kalibrium.plots_gallery /tmp/ml_cli_gallery

Each function runs on synthetic data and writes one PNG; the script prints
the written paths.  It is the proof that the chart module works without the
metrics / calibration batches.
"""

from __future__ import annotations

import datetime
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import numpy as np
import polars as pl
from kalibrium import plots
from kalibrium.ontology import DiffSummary

LABELS = ["billing", "delivery", "account", "refund", "other"]
MONTHS = [
    datetime.datetime.combine(datetime.date(2025, month, 1), datetime.time())
    for month in range(1, 13)
]
ERROR_TYPES = ["ok", "missing", "wrong", "late", "duplicate"]


def _matrix(rng: np.random.Generator, size: int = 5) -> np.ndarray:
    matrix = np.zeros((size, size), dtype=int)
    for row in range(size):
        total = int(rng.integers(160, 460))
        weights = rng.dirichlet(np.full(size, 0.22))
        weights[row] += 1.35
        weights = weights / weights.sum()
        matrix[row] = np.floor(weights * total).astype(int)
    return matrix


def _period_frame(rng: np.random.Generator) -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    base = {"catboost": 0.71, "baseline": 0.66}
    for index, month in enumerate(MONTHS):
        for name in base:
            n = int(rng.integers(380, 520))
            trend = 0.0032 * index if name == "catboost" else 0.0011 * index
            value = base[name] + trend + rng.normal(0, 0.008)
            half = 1.96 * 0.018 * np.sqrt(400 / n)
            rows.append(
                {
                    "month": month,
                    "model": name,
                    "macro_f1": float(value),
                    "lo": float(value - half),
                    "hi": float(value + half),
                    "n": n,
                }
            )
    return pl.DataFrame(rows)


def _per_class(rng: np.random.Generator) -> pl.DataFrame:
    precision = np.array([0.88, 0.81, 0.76, 0.68, 0.59])
    recall = np.array([0.86, 0.78, 0.71, 0.62, 0.55])
    f1 = 2 * precision * recall / (precision + recall)
    noise = rng.normal(0, 0.008, size=(len(LABELS), 3))
    values = np.clip(np.column_stack([precision, recall, f1]) + noise, 0.1, 0.99)
    return pl.DataFrame(values, schema=["precision", "recall", "f1"]).with_columns(
        pl.Series("label", LABELS)
    )


def _reliability(rng: np.random.Generator) -> pl.DataFrame:
    edges = np.linspace(0, 1, 16)
    counts = np.array(
        [40, 55, 90, 140, 210, 320, 410, 520, 610, 540, 420, 300, 190, 95, 45]
    )
    confidence = (edges[:-1] + edges[1:]) / 2
    accuracy = np.clip(confidence * 0.84 + 0.05 + rng.normal(0, 0.012, 15), 0, 1)
    return pl.DataFrame(
        {
            "bin_lo": edges[:-1],
            "bin_hi": edges[1:],
            "confidence": confidence,
            "accuracy": accuracy,
            "count": counts,
        }
    )


def _coverage(rng: np.random.Generator) -> pl.DataFrame:
    levels = np.array([0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99])
    coverage = np.clip(levels + rng.normal(0, 0.009, levels.size), 0, 1)
    sizes = 0.9 + 5.4 * levels**2
    return pl.DataFrame({"level": levels, "coverage": coverage, "mean_set_size": sizes})


def _learning(rng: np.random.Generator) -> dict[str, list[tuple[int, float]]]:
    steps = list(range(0, 320, 10))
    valid = [
        0.58 + 0.30 * (1 - np.exp(-step / 70)) + rng.normal(0, 0.004) for step in steps
    ]
    train = [
        0.60 + 0.36 * (1 - np.exp(-step / 60)) + rng.normal(0, 0.003) for step in steps
    ]
    return {
        "valid macro F1": [
            (step, float(value)) for step, value in zip(steps, valid, strict=False)
        ],
        "train macro F1": [
            (step, float(value)) for step, value in zip(steps, train, strict=False)
        ],
    }


def _leaderboard() -> pl.DataFrame:
    names = [
        "catboost-v7",
        "lightgbm-v3",
        "xgboost-v5",
        "catboost-v6",
        "mlp-v2",
        "rule-baseline",
        "logreg-v1",
        "catboost-ordinal",
    ]
    values = [0.812, 0.804, 0.799, 0.788, 0.762, 0.701, 0.688, 0.821]
    return pl.DataFrame({"run": names, "macro_f1": values})


def _stacked(rng: np.random.Generator) -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    per_period = {
        "2025-07": 900,
        "2025-08": 1040,
        "2025-09": 980,
        "2025-10": 1120,
        "2025-11": 1170,
        "2025-12": 1090,
    }
    for period, total in per_period.items():
        shares = rng.dirichlet([7.0, 0.9, 1.2, 0.7, 0.3])
        for name, share in zip(ERROR_TYPES, shares, strict=False):
            rows.append(
                {"period": period, "error_type": name, "count": round(total * share)}
            )
    return pl.DataFrame(rows)


def _diff(rng: np.random.Generator) -> DiffSummary:
    base = {label: int(rng.integers(180, 420)) for label in LABELS}
    head = {
        label: int(max(10, value + rng.integers(-30, 45)))
        for label, value in base.items()
    }
    return DiffSummary(
        base="train@v2",
        head="train@v3",
        rows_base=int(sum(base.values())),
        rows_head=int(sum(head.values())),
        added=312,
        removed=48,
        changed=127,
        unchanged=int(sum(base.values())) - 127,
        keyed=True,
        columns_added=["discount"],
        columns_removed=["legacy_flag"],
        dtype_changes={"quantity": "int64 -> float64"},
        changed_by_column={
            "amount": 58,
            "label": 31,
            "quantity": 22,
            "region": 11,
            "channel": 5,
        },
        target_distribution={"base": base, "head": head},
    )


def _benchmark() -> pl.DataFrame:
    labels = ["persistence", "xgboost", "catboost-lf", "catboost-nwp", "qra-cams"]
    winkler = [4.82, 4.15, 3.94, 3.71, 3.52]
    rmse = [5.91, 5.12, 4.88, 4.61, 4.44]
    return pl.DataFrame({"checkpoint": labels, "winkler_80": winkler, "rmse_q50": rmse})


def render(out_dir: Path) -> list[Path]:
    rng = np.random.default_rng(7)
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = _matrix(rng)
    period = _period_frame(rng)
    per_class = _per_class(rng)
    reliability = _reliability(rng)
    coverage = _coverage(rng)
    learning = _learning(rng)
    leaderboard = _leaderboard()
    benchmark = _benchmark()
    stacked = _stacked(rng)
    summary = _diff(rng)
    sizes = rng.choice(
        [0, 1, 2, 3, 4, 5], size=1200, p=[0.01, 0.34, 0.41, 0.17, 0.05, 0.02]
    )
    truth = {
        label: int(row) for label, row in zip(LABELS, cm.sum(axis=1), strict=False)
    }
    predicted = {
        label: int(row) for label, row in zip(LABELS, cm.sum(axis=0), strict=False)
    }

    figures = {
        "01_headline": plots.plot_headline(
            0.9412,
            "Test accuracy",
            "CatBoost v7 · 2,480 rows · Nov 2026",
        ),
        "02_confusion_matrix": plots.plot_confusion_matrix(
            cm,
            LABELS,
            title="Four of five classes clear 70%, refund lags behind",
        ),
        "03_confusion_matrix_recall": plots.plot_confusion_matrix(
            cm,
            LABELS,
            normalize="true",
        ),
        "04_confusion_pair": plots.plot_confusion_pair(cm, LABELS),
        "05_metric_by_period": plots.plot_metric_by_period(
            period,
            "month",
            "macro_f1",
            lo_col="lo",
            hi_col="hi",
            n_col="n",
            series_col="model",
            ylabel="Macro F1",
            reference=0.75,
        ),
        "06_per_class_bars": plots.plot_per_class_bars(
            per_class,
            "label",
            ["precision", "recall", "f1"],
        ),
        "07_class_distribution": plots.plot_class_distribution(truth, predicted),
        "08_reliability": plots.plot_reliability_diagram(reliability, ece=0.062),
        "09_coverage_curve": plots.plot_coverage_curve(coverage),
        "10_set_size_hist": plots.plot_set_size_hist(sizes),
        "11_learning_curve": plots.plot_learning_curve(
            learning, best_step=120, ylabel="Macro F1"
        ),
        "12_leaderboard": plots.plot_leaderboard(
            leaderboard, "run", "macro_f1", highlight="catboost-v7"
        ),
        "13_stacked_share": plots.plot_stacked_share(
            stacked, "period", "error_type", "count"
        ),
        "14_dataset_diff": plots.plot_dataset_diff(summary),
        "15_checkpoint_benchmark": plots.plot_checkpoint_benchmark(
            benchmark,
            "checkpoint",
            ["winkler_80", "rmse_q50"],
            highlight="qra-cams",
            lower_is_better=True,
        ),
    }

    written: list[Path] = []
    for name, figure in figures.items():
        path = plots.save_figure(figure, out_dir / f"{name}.png", dpi=200)
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    default = Path("/tmp/claude-1000/kalibrium_smoke/gallery")
    out_dir = Path(arguments[0]) if arguments else default
    written = render(out_dir)
    for path in written:
        print(f"{path}  ({path.stat().st_size // 1024} KiB)")
    print(f"{len(written)} figures written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
