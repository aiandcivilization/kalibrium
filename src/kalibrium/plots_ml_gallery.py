"""End-to-end gallery of every chart in :mod:`kalibrium.plots_ml`.

Usage::

    python -m kalibrium.plots_ml_gallery /tmp/ml_cli_gallery

Each chart runs on synthetic data produced by the real modules (imbalance,
regularization, probabilistic), then the script writes one PNG per chart and
prints the paths.  It is the proof that the batch works without pytest.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import numpy as np
import polars as pl
from kalibrium import plots_ml
from kalibrium.imbalance import compute_class_weights, diagnose_imbalance
from kalibrium.plots import save_figure
from kalibrium.probabilistic import (
    coverage_by_group,
    crps_from_quantiles,
    fix_quantile_crossing,
    pinball_by_quantile,
    pit_values,
    quantile_reliability,
)
from kalibrium.regularization import (
    adversarial_validation,
    catboost_regularization_preset,
    cross_validate,
    leakage_scan,
    learning_curve_data,
    overfitting_report,
)
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

CLASS_NAMES = ["billing", "delivery", "account", "refund", "other"]
IMBALANCE_NAMES = np.asarray(["head", "common", "rare", "tail"])
QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


def _classification_frame(
    rng: np.random.Generator, n: int = 2400
) -> tuple[pl.DataFrame, np.ndarray]:
    shares = np.asarray([0.42, 0.24, 0.16, 0.11, 0.07])
    labels = rng.choice(len(shares), size=n, p=shares)
    centers = rng.normal(0.0, 1.9, size=(len(shares), 6))
    features = centers[labels] + rng.normal(0.0, 1.05, size=(n, 6))
    frame = pl.DataFrame(features, schema=[f"signal_{index}" for index in range(6)])
    return frame, labels


def _regression_frame(
    rng: np.random.Generator, n: int = 1600
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    driver = rng.uniform(0.0, 100.0, n)
    sigma = 2.5 + 0.085 * driver
    observed = 18.0 + 0.9 * driver + rng.normal(0.0, sigma)
    predicted = 20.0 + 0.86 * driver + rng.normal(0.0, 1.6)
    return driver, observed, predicted, sigma


def _save(fig: object, out_dir: Path, name: str) -> Path:
    path = save_figure(fig, out_dir / f"{name}.png", dpi=170)
    print(f"  {path}")
    return path


def main(out_dir: str | Path | None = None) -> list[Path]:
    """Render every chart and return the written PNG paths."""
    target_dir = (
        Path(out_dir) if out_dir else Path("/tmp/claude-1000/kalibrium_smoke/G/gallery")
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    written: list[Path] = []

    # -- imbalance ---------------------------------------------------------
    labels = IMBALANCE_NAMES[rng.choice(4, size=5000, p=[0.70, 0.15, 0.10, 0.05])]
    report = diagnose_imbalance(labels)
    weights = {
        method: compute_class_weights(labels, method)
        for method in ("balanced", "sqrt_balanced", "effective_number", "inverse_freq")
    }
    written.append(_save(plots_ml.plot_imbalance(report), target_dir, "imbalance"))
    written.append(
        _save(plots_ml.plot_class_weights(weights), target_dir, "class_weights")
    )

    # -- confusion triple --------------------------------------------------
    features, codes = _classification_frame(rng)
    train_x, test_x, train_y, test_y = train_test_split(
        features, codes, test_size=0.32, random_state=7, stratify=codes
    )
    classifier = HistGradientBoostingClassifier(max_iter=120, random_state=7)
    classifier.fit(train_x, train_y)
    predicted = classifier.predict(test_x)
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for truth, guess in zip(test_y, predicted, strict=False):
        matrix[truth, guess] += 1
    written.append(
        _save(
            plots_ml.plot_confusion_triple(matrix, CLASS_NAMES),
            target_dir,
            "confusion_triple",
        )
    )

    # -- overfitting -------------------------------------------------------
    noisy_features, noisy_codes = _classification_frame(rng, n=1400)
    flipped = rng.random(noisy_codes.size) < 0.22
    noisy_codes = np.where(
        flipped, rng.integers(0, len(CLASS_NAMES), noisy_codes.size), noisy_codes
    )
    train_x, valid_x, train_y, valid_y = train_test_split(
        noisy_features,
        noisy_codes,
        test_size=0.35,
        random_state=7,
        stratify=noisy_codes,
    )
    staged = GradientBoostingClassifier(
        n_estimators=180,
        learning_rate=0.16,
        max_depth=3,
        subsample=0.85,
        random_state=7,
    )
    staged.fit(train_x, train_y)
    train_curve = [
        float(
            -np.mean(
                np.log(np.clip(proba[np.arange(len(train_y)), train_y], 1e-12, 1.0))
            )
        )
        for proba in staged.staged_predict_proba(train_x)
    ]
    valid_curve = [
        float(
            -np.mean(
                np.log(np.clip(proba[np.arange(len(valid_y)), valid_y], 1e-12, 1.0))
            )
        )
        for proba in staged.staged_predict_proba(valid_x)
    ]
    curve_report = overfitting_report(train_curve, valid_curve, "min")
    print(
        f"  overfitting verdict: {curve_report['verdict']} · gap {curve_report['final_gap']:+.3f}"
    )
    written.append(
        _save(
            plots_ml.plot_overfitting(
                train_curve, valid_curve, curve_report["best_iteration"]
            ),
            target_dir,
            "overfitting",
        )
    )

    # -- cross-validation --------------------------------------------------
    cv_frame = cross_validate(
        lambda: HistGradientBoostingClassifier(max_iter=70, random_state=7),
        features,
        codes,
        cv="stratified",
        n_splits=5,
        metric_fns={
            "accuracy": lambda truth, guess: float(
                np.mean(np.asarray(truth) == np.asarray(guess))
            ),
            "f1_macro": lambda truth, guess: float(
                f1_score(truth, guess, average="macro", zero_division=0)
            ),
        },
    )
    written.append(_save(plots_ml.plot_cv_folds(cv_frame), target_dir, "cv_folds"))
    print(
        f"  learning curve rows: {len(learning_curve_data(lambda: LogisticRegression(max_iter=400), features, codes, [0.25, 0.5, 0.75, 1.0]))}"
    )

    # -- adversarial validation -------------------------------------------
    drift_train = pl.DataFrame(
        {
            "cloud_cover": rng.normal(55.0, 12.0, 900),
            "temperature": rng.normal(14.0, 6.0, 900),
            "wind_speed": rng.normal(18.0, 5.0, 900),
            "station": rng.choice(["north", "south", "east"], 900, p=[0.5, 0.3, 0.2]),
        }
    )
    drift_test = pl.DataFrame(
        {
            "cloud_cover": rng.normal(71.0, 15.0, 700),
            "temperature": rng.normal(17.5, 6.5, 700),
            "wind_speed": rng.normal(18.3, 5.2, 700),
            "station": rng.choice(["north", "south", "east"], 700, p=[0.2, 0.3, 0.5]),
        }
    )
    adversarial = adversarial_validation(
        drift_train, drift_test, cat_features=["station"]
    )
    print(f"  adversarial AUC: {adversarial['auc']:.3f} · {adversarial['verdict']}")
    written.append(
        _save(plots_ml.plot_adversarial(adversarial), target_dir, "adversarial")
    )

    leak_features = drift_train.clone().with_columns(
        pl.Series("row_id", np.arange(len(drift_train))),
        pl.Series(
            "leak",
            drift_train["cloud_cover"].to_numpy() * 1.4
            + rng.normal(0, 2, len(drift_train)),
        ),
    )
    leak_target = (
        (leak_features["leak"] > leak_features["leak"].median()).to_numpy().astype(int)
    )
    scan = leakage_scan(leak_features, leak_target, top=6)
    print(f"  leakage flags: {list(scan['flag'])}")

    # -- regression diagnostics -------------------------------------------
    driver, observed, predicted, sigma = _regression_frame(rng)
    written.append(
        _save(
            plots_ml.plot_predicted_vs_actual(observed, predicted),
            target_dir,
            "predicted_vs_actual",
        )
    )
    written.append(
        _save(plots_ml.plot_residuals(observed, predicted), target_dir, "residuals")
    )

    lower = predicted - 1.2816 * sigma
    upper = predicted + 1.2816 * sigma
    written.append(
        _save(
            plots_ml.plot_interval_coverage(
                observed, lower, upper, n_samples=220, nominal=0.8
            ),
            target_dir,
            "interval_coverage",
        )
    )

    # -- quantile diagnostics ---------------------------------------------
    from scipy.stats import norm

    levels = np.asarray(QUANTILES)
    base = 20.0 + 0.86 * driver
    quantile_preds = base[:, None] + (sigma[:, None] + 0.35) * norm.ppf(levels)[None, :]
    quantile_preds = fix_quantile_crossing(quantile_preds, "isotonic")
    reliability = quantile_reliability(observed, quantile_preds, levels)
    pit = pit_values(observed, quantile_preds, levels)
    written.append(
        _save(
            plots_ml.plot_quantile_reliability(reliability),
            target_dir,
            "quantile_reliability",
        )
    )
    written.append(_save(plots_ml.plot_pit_histogram(pit), target_dir, "pit_histogram"))

    quantile_edges = np.unique(np.quantile(base, np.linspace(0.0, 1.0, 7)))
    groups = (
        np.searchsorted(quantile_edges[1:-1], base, side="left")
        if quantile_edges.size > 2
        else np.zeros(base.size, dtype=int)
    )
    group_table = coverage_by_group(observed, lower, upper, groups)
    group_table = group_table.with_columns(pl.lit(0.8).alias("nominal"))
    written.append(
        _save(
            plots_ml.plot_coverage_by_group(group_table, "group"),
            target_dir,
            "coverage_by_group",
        )
    )

    pinball = pinball_by_quantile(observed, quantile_preds, levels)
    written.append(
        _save(
            plots_ml.plot_pinball_by_quantile(pinball),
            target_dir,
            "pinball_by_quantile",
        )
    )
    print(
        f"  CRPS from quantiles: {crps_from_quantiles(observed, quantile_preds, levels):.4f}"
    )

    # -- checkpoint benchmark ---------------------------------------------
    benchmark = pl.DataFrame(
        {
            "checkpoint": [
                "qra_cqr",
                "qra_raw",
                "catboost_nwp",
                "catboost_ifs",
                "ridge_baseline",
            ],
            "winkler_80": [41.2, 44.8, 47.3, 49.1, 58.7],
            "rmse_q50": [18.9, 19.6, 20.4, 21.0, 24.2],
        }
    )
    written.append(
        _save(
            plots_ml.plot_checkpoint_benchmark(
                benchmark,
                "checkpoint",
                ["winkler_80", "rmse_q50"],
                lower_is_better=True,
            ),
            target_dir,
            "checkpoint_benchmark",
        )
    )

    preset = catboost_regularization_preset("medium", n_rows=5000, has_text=False)
    print(f"  catboost preset keys: {sorted(preset)}")
    print(f"\n{len(written)} figures written to {target_dir}")
    return written


if __name__ == "__main__":
    argument = sys.argv[1] if len(sys.argv) > 1 else None
    main(argument)
