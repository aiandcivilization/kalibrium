# kalibrium design contract (shared by all implementation batches)

Repository: `https://github.com/aiandcivilization/kalibrium` (local clone `~/kalibrium`, package `src/kalibrium/`, venv `.venv`, Python 3.13). The legacy `~/.god-tier-cli/tools/kalibrium/` copy is archived and must not be edited.
Research input: `~/ml_research_repos/RESEARCH_REPORT.md` (read sections b and c).
Already written, do not rewrite (extend only if needed): `ontology.py` (Pydantic V2 objects),
`store.py` (SQLite access, `Store`, `find_root`, `now_iso`), `sql/001_init.sql` (schema).

## Hard rules (fleet)

- English code, comments and docstrings. Type hints everywhere. Small functions.
- No `rich`, no JSON on stdout. CLI output is TOON (`toon.encode(dict)` from `python-toon`,
  tables via `cli_common.toon_output.render_data_as_toon(columns, rows)`).
- SQL lives in `.sql` files, never long SQL strings in Python (short one-liners in store.py are fine).
- Zero pytest, no `tests/` folder. Proof = run the real code end to end on real or synthetic data
  with `cd ~/.god-tier-cli/tools/kalibrium && uv run python -c "..."` (or a script in
  `/tmp/claude-1000/ml_tool_smoke/`) and read the output back.
- Do NOT run `uv add` / edit `pyproject.toml` dependencies: the venv already has numpy, pandas,
  pyarrow, scipy, scikit-learn, matplotlib, pydantic, pyyaml, typer, python-toon, cli-common.
- Never hardcode personal home paths; use `Path.home()` / project root.
- Each batch only writes its OWN files listed below. Other modules are being written in
  parallel: import them only through the signatures below.

## Module map and public signatures

### Batch A: data + config + tracking + scaffold (DB part)
- `hashing.py`: `file_sha256(path) -> str`; `row_hashes(df) -> np.ndarray[uint64]`
  (`pd.util.hash_pandas_object(df[sorted(cols)], index=False)`); `dataset_digest(df) -> str`
  (sha256 of schema json + sorted row hashes, first 12 hex chars; order-insensitive);
  `text_sha256(text) -> str`.
- `datasets.py`:
  - `read_table(path) -> pd.DataFrame` (csv with sep sniffing `;`/`,`, parquet), all as read by pandas.
  - `profile(df, target_column=None, date_column=None) -> dict` (per column: dtype, null_pct,
    n_unique, top-5 values or min/max/mean; target distribution; date min/max; rows per month).
  - `add_version(store, name, path, key_columns=None, target_column=None, date_column=None,
    message=None) -> tuple[DatasetVersion, bool]` (bool = created; identical digest = no-op).
    Immutable copy at `data/datasets/<name>/v{version:03d}_{digest[:8]}.parquet`.
  - `load(store, ref) -> pd.DataFrame` (ref `name`, `name@v2`, `name@<digest>`).
  - `diff(store, base_ref, head_ref, sample_rows=10) -> tuple[DiffSummary, pd.DataFrame]`
    keyed outer merge when the dataset has key_columns (added / removed / changed with per-column
    counts, numeric tolerance, NaN==NaN), keyless multiset diff of row hashes otherwise; schema diff;
    target distribution base vs head. Sample frame has a `_change` column in `+`, `-`, `~`.
  - `checkout(store, ref, out_path) -> Path` (writes csv or parquet by extension).
- `configs.py`:
  - `load_yaml(path) -> dict`, `dump_yaml(dict) -> str`, `deep_merge(base, override) -> dict`
    (recursive deep merge), `apply_overrides(cfg, ["a.b=1", "x=[1,2]"]) -> dict`
    (values parsed with yaml.safe_load), `flatten(cfg) -> dict[str, Any]` (dotted keys).
  - `add(store, path_or_dict, name=None, message=None) -> tuple[ConfigVersion, bool]`
    (name defaults to the file stem; snapshot also written to `configs/versions/<name>/v{n:03d}_{sha8}.yaml`).
  - `diff(store, a_ref, b_ref) -> list[dict(key, old, new)]` on flattened dicts.
  - `restore(store, checkpoint_ref, out_path=None) -> dict(config_path, config_ref, run_id, datasets)`
    writes `configs/restored/<run_id[:8]>.yaml`.
- `tracking.py`:
  - `class Tracker(root: Path | None = None)` (opens Store via `find_root`).
  - `Tracker.start_run(name, experiment, kind="train", config=None (path | dict | ConfigVersion ref str),
    datasets: dict[str, str] | None = None (role -> dataset ref), params: dict | None = None,
    seed=None, parent_checkpoint: str | None = None, notes=None) -> RunHandle`.
    Records git sha/dirty of the project (if a git repo), argv, host. Run id = uuid4 hex.
    Run dir `runs/<YYYYMMDD-HHMMSS>_<experiment>_<id6>/` created with `exist_ok=False`.
  - `RunHandle` is a context manager (status finished, failed on exception) with:
    `id`, `dir`, `log_params(dict)`, `log_metric(key, value, step=0, split="", group="")`,
    `log_metrics(dict, step=0, split="", group="")`, `log_result(Result)`,
    `log_artifact(path, kind="figure") -> Path` (copies into run dir unless already inside),
    `set_tag(k, v)`, `save_checkpoint(files: dict[str, Path] | Path, step=None, monitor=None,
    score=None, mode="max", extra: dict | None = None) -> Checkpoint`, `finish(status="finished")`.
  - Checkpoint folder `checkpoints/<YYYYMMDD-HHMMSS>_<experiment>_<id6>[_s<step>]/` (exist_ok=False)
    containing the copied files + `config.yaml` (resolved config of the run) + `run.yaml`
    (run id, experiment, dataset refs + digests, git sha, argv, params) + `metrics.json`.
    Aliases in DB: `<experiment>:last` always, `<experiment>:best` when score improves (mode max/min).
    Relative symlinks `checkpoints/<experiment>_last` and `checkpoints/<experiment>_best`, copy
    fallback on OSError.
  - `Tracker.import_checkpoint(path, experiment, alias=None, config_path=None, notes=None) -> Checkpoint`
    registers an existing legacy checkpoint folder (creates a finished run of kind "train").
- `scaffold.py`: `init_project(path, name, datasets=("train","valid","test"), task="classification")
  -> dict` creates the layout below (idempotent: never overwrites an existing file, reports created
  vs kept), writes templates from `src/kalibrium/templates/`, creates `.ml/ml.sqlite` via `Store.create`.

```
<project>/
  .ml/ml.sqlite            # run/dataset/config/checkpoint store (git-ignored objects only)
  README.md  TASK.md  MCD_SCHEMA.md  CONCLUSION.html   # study standard (4-file root)
  configs/base.yaml        # project, data (dataset refs per role), model, training
                           # (early_stopping), calibration, conformal, evaluation, plots
  configs/versions/        # immutable config snapshots
  data/raw/                # extractions as received (csv)
  data/labels/             # human / LLM labels
  data/datasets/<name>/    # immutable versions vNNN_<digest8>.parquet
  sql/                     # extraction queries
  src/                     # train.py, evaluate.py templates
  runs/  checkpoints/  reports/figures/
  .gitignore               # data/datasets, checkpoints, runs, .ml/*.sqlite-wal
```

### Batch B: metrics + training techniques
- `metrics.py`:
  - `classification_metrics(y_true, y_pred, labels=None) -> dict[str, float]`: n, accuracy,
    balanced_accuracy, f1_macro, f1_weighted, precision_macro, recall_macro, cohen_kappa,
    qwk (quadratic weighted kappa), mae_ordinal, within_1_accuracy (ordinal metrics only when labels
    are numeric-like).
  - `per_class_metrics(y_true, y_pred, labels) -> pd.DataFrame[label, precision, recall, f1, support]`.
  - `confusion(y_true, y_pred, labels, normalize=None|"true"|"pred"|"all") -> np.ndarray`.
  - `probabilistic_metrics(y_true, proba, labels) -> dict` (log_loss, brier_multiclass, roc_auc_ovr).
  - `regression_metrics(y_true, y_pred) -> dict` (mae, rmse, mape, mare, r2, bias);
    `pinball_loss(y, q_pred, quantile)`, `winkler_score(y, lo, hi, alpha)`.
  - `bootstrap_ci(y_true, y_pred, metric_fn, n_boot=1000, alpha=0.05, seed=0) -> tuple[float, float, float]`.
  - `wilson_interval(successes, n, alpha=0.05) -> tuple[float, float]`.
  - `metrics_by_group(df, group_col, y_true_col, y_pred_col, labels=None, ci=True) -> pd.DataFrame`
    (one row per group: n, accuracy, accuracy_lo, accuracy_hi (Wilson), f1_macro, qwk, ...).
  - `to_metric_values(metrics: dict, split="", group="", step=0) -> list[MetricValue]`.
- `early_stopping.py`: `class EarlyStopping(monitor, mode="min", patience=10, min_delta=0.0,
  check_finite=True, stopping_threshold=None, divergence_threshold=None)` with
  `update(value, step) -> StopDecision(stop: bool, improved: bool, reason: StopReason)`,
  `best_score`, `best_step`, `wait_count`, `state_dict()`, `load_state_dict()`; plus
  `catboost_early_stopping_params(cfg) -> dict` mapping a config block to CatBoost
  (`od_type`, `od_wait`, `use_best_model`) and `lightgbm/xgboost` equivalents.
- `thresholds.py`: per-class multiplicative thresholds as used in the CatBoost study
  (`predict_with_thresholds(proba, classes, thresholds)` = argmax(proba / t)),
  `optimize_class_thresholds(y_true, proba, classes, metric="f1_macro", n_trials=200, bounds=(0.5, 1.5),
  seed=42) -> dict[label, float]` (scipy/random search, no optuna dependency).

### Batch B2: calibration + conformal
- `calibration.py`: `TemperatureScaler`, `PlattScaler` (one-vs-rest + renormalise), `IsotonicCalibrator`
  (one-vs-rest + renormalise), common interface `fit(proba, y, classes) -> self`, `transform(proba) -> proba`,
  `save(path)`, `load(path)` (pickle). Temperature works on `log(proba)` when logits are absent.
  Metrics: `expected_calibration_error(y_true, proba, classes, n_bins=15, strategy="uniform"|"quantile",
  kind="top_label"|"classwise") -> float`, `max_calibration_error`, `reliability_curve(...) -> pd.DataFrame
  [bin_lo, bin_hi, confidence, accuracy, count]`, `brier_score(y_true, proba, classes)`,
  `spiegelhalter_test(y_true_binary, p) -> (z, p_value)`,
  `calibration_report(y_true, proba, classes) -> dict` (ece_top, ece_classwise, mce, brier, log_loss).
- `conformal.py`: `SplitConformalClassifier(score="lac"|"aps"|"raps", confidence_level=0.9,
  mondrian=False, ordinal_contiguous=False, raps_lambda=0.01, raps_k_reg=1, randomized=None, seed=0)`
  with `conformalize(proba_cal, y_cal, classes) -> self`, `predict_set(proba) -> np.ndarray[bool]`,
  `qhat` (dict per class when mondrian). `randomized=None` resolves to the MAPIE
  `include_last_label="randomized"` score for APS/RAPS (deterministic only with `--no-randomized`);
  the generator is reset per `predict_set` so a seed reproduces the sets. Sets may be empty
  (`empty_rate`), which is the coverage-preserving answer; the argmax is not forced in.
  `SplitConformalRegressor(confidence_level)` on absolute
  residuals with `conformalize(y_pred_cal, y_cal)` and `predict_interval(y_pred) -> (lo, hi)`;
  `ConformalizedQuantileRegressor(confidence_level)` with `conformalize(q_lo_cal, q_hi_cal, y_cal)` and
  `predict_interval(q_lo, q_hi)`. Metrics: `coverage_metrics(sets, y_true, classes) -> dict(coverage,
  mean_set_size, empty_rate, singleton_rate)`, `per_class_coverage(...) -> pd.DataFrame`,
  `size_stratified_coverage(...) -> pd.DataFrame`, `interval_metrics(y, lo, hi) -> dict(coverage, mean_width)`,
  `coverage_curve(proba_cal, y_cal, proba_test, y_test, classes, levels, score, randomized=None,
  seed=0) -> pd.DataFrame[level, coverage, mean_set_size, empty_rate]`.
  Quantile level `ceil((n+1)(1-alpha))/n`, `np.quantile(..., method="higher")`.

### Batch C: charts
- `plot_style.py` is the ONE style engine; `plots.py`, `plots_ml.py` and `plots_pipeline.py` import
  every colour, font size and helper from it and never redefine one. matplotlib only, static PNG,
  returns `matplotlib.figure.Figure`, `save_figure(fig, path, dpi=None)`.
  Palette ("Claude chart charter", from the dataviz skill reference palette):
  surface `#fcfcfb`, text primary `#0b0b0b`, secondary `#52514e`, muted `#8a8984` (decorative only),
  grid `#e4e3df`, border `#d7d5cf`, accent `#2a78d6`, context grey `#b9b7b0`;
  categorical slots in FIXED order: `#2a78d6` blue, `#eb6834` orange, `#1baf7a` aqua, `#eda100` yellow,
  `#e87ba4` magenta, `#008300` green, `#6250d6` violet, `#e34948` red; sequential blue ramp
  `#eef4fc → #0d366b`; diverging blue `#2a78d6` / gray `#f0efec` / red `#e34948`;
  status good `#0ca30c`, warning `#fab219`, serious `#ec835a`, critical `#d03b3b`
  (status never reused as series colours).
  Rules: **accent mode by default** — the series, bar or cell the title talks about is the single
  saturated accent, everything else is warm context grey; the categorical palette only when the
  categories are the message (stage mix, class weights) or on `palette="categorical"`.
  One y axis (never dual axis), 2 px lines, bars with a 2 px surface gap, recessive grid on one axis
  only, no top/right spines (bars get a light zero baseline), text in text colours (never series
  colour), direct line-end labels instead of a legend, 1-3 leader-line annotations on the points
  that carry the story, a narrative title that states the finding, a subtitle with n/period/method,
  a source note. **Every rate axis is percent** (`percent_axis`/`rate_axis`), never `0.8` under a
  title that says `80 %`. No legend when direct labels fit.
  Typography: bundled **Inter** (Regular, SemiBold, Bold + two tabular-digit variants) under
  `src/kalibrium/fonts/` with `OFL.txt`; registered with `font_manager.addfont` at import, no network.
  Fallback chain Inter → Source Sans 3 → IBM Plex Sans → Arial → DejaVu Sans; `font_report()`
  returns the resolved family, file and whether the bundle loaded. Numeric labels and numeric ticks
  use the tabular twin. Three text tiers only — title / body / note — in two presets:
  `report` (16 / 10.5 / 9.5 pt, default) and `slide` (26 / 19 / 16 pt, canvas scaled 1.32x).
  Layout: `frame(fig, title, subtitle, note)` places the header above the real axes/legends and the
  note at the bottom-left; `finish(...)` does the same on a caller-owned axis.
  Typography and text are fully overridable: every public chart accepts `title`, `subtitle`,
  `footnote`, and where meaningful `xlabel`/`ylabel`/`panel_titles`, so a French study can pass
  French strings (defaults are computed findings in English).
  API: `apply_style()`, `set_preset("report"|"slide")`, `get_preset()`, `size(tier)`, `save_figure`,
  `canvas`, `setup`, `axes_style`, `baseline_zero`, `frame`, `finish`, `panel_title`,
  `percent_axis`, `rate_axis`, `is_rate`, `rate_label`, `percent`, `points`, `format_rate`,
  `fmt_number`, `fmt_int`, `pretty`, `format_periods`, `rotate_labels_if_needed`,
  `direct_labels`, `annotate`, `apply_annotations`, `accent_colors`, `categorical_colors`,
  `readable_on`, `contrast_ratio`, `font_report`, `cvd_check`, `cvd_report`.
  `cvd_check(png)` simulates deuteranopia and protanopia with the Machado (2009) matrices in numpy
  and writes `<stem>_cvd.png` with the original and the two simulations side by side.
  Functions (all accept `ax=None` when single-panel and return the Figure; `highlight` selects the
  accent entity and `annotations` adds caller annotations):
  `plot_headline(value, label, sublabel=None)`, `plot_confusion_matrix(cm, labels, normalize=None)`,
  `plot_confusion_pair(cm_counts, labels)` (counts + recall), `plot_confusion_triple` in `plots_ml`,
  `plot_metric_by_period(df, period_col, value_col, lo_col=None, hi_col=None, n_col=None,
  series_col=None, reference=None, highlight=None)`, `plot_per_class_bars(df, label_col, metric_cols,
  highlight=None, ci_cols=None)` (one sorted panel per metric), `plot_class_distribution(true_counts,
  pred_counts)` (diverging predicted-minus-true bars), `plot_reliability_diagram(curve_df, ece=None)`,
  `plot_coverage_curve(df)`, `plot_set_size_hist(sizes)`, `plot_learning_curve(history, best_step=None)`,
  `plot_leaderboard(df, name_col, value_col, highlight=None, lower_is_better=False)`,
  `plot_stacked_share(df, category_col, part_col, value_col)`, `plot_dataset_diff(summary)`,
  `plot_checkpoint_benchmark(df, label_col, metric_cols, highlight=None, lower_is_better=True)`.
  `plots_ml.py` and `plots_pipeline.py` follow the same recipes (imbalance, class weights, overfitting,
  CV folds, adversarial, predicted vs actual, residuals, interval coverage, PIT, quantile reliability,
  pinball, stage breakdown, error attribution, accuracy by group and stage, stage confusions,
  counterfactual). Write `src/kalibrium/plots_gallery.py` and `plots_ml_gallery.py`
  (`python -m kalibrium.plots_gallery <out_dir>`) as the end-to-end proof.

### Batch D (after A, B, B2, C): CLI + packaging
- `cli.py` (Typer, `install_toon_help_patch` before the app), sub-apps: `init`, `status`,
  `data add|list|log|show|diff|checkout`, `config add|list|show|diff|restore`,
  `run list|show|compare`, `ckpt list|alias|show|import`, `metrics compute` (from a CSV: true/pred/proba
  columns, optional group column, optional `--run` to log into the store), `calibrate report`,
  `conformal report`, `plot <kind>` (from a run or CSV), `show-config` not needed (no config file).
  Every write command prints its proof (paths, ids, digests, counts) in TOON.

### Batch H: multi-stage cascade benchmark + charts
- `pipeline_benchmark.py`:
  - `StageOutput(mask_claimed, prediction, proba=None, info=None)` dataclass: one row per input row;
    `prediction` may be a scalar (broadcast), `proba` a `DataFrame` or `class -> values` mapping,
    `info` a `dict[str, values]` of review columns.
  - `Stage` Protocol (`name`, `kind` in `rule|model|abstain`, `decide(df) -> StageOutput`);
    `FunctionStage(name, kind, fn)` wraps a function returning a `StageOutput` or `(mask, pred[, proba])`.
  - `CascadePipeline(stages, abstain_label="ND")`: `run(df) -> DataFrame` with `pred`, `stage`,
    `stage_order` (0 = unclaimed), `stage_kind`, optional `p_<class>` probability columns and one
    column per stage info key. First claiming stage wins; unclaimed rows get `pred=abstain_label`,
    `stage="unclaimed"`.
  - `from_predictions(df, pred_col, stage_col, proba_cols=None, *, stage_order=None,
    abstain_label="ND") -> DataFrame`: canonicalise a production table (NaN pred -> abstain,
    NaN stage -> unclaimed, add `pred`, `stage`, `stage_order`, `p_<class>`; all input columns kept).
    `proba_cols` is `class -> column` or a sequence of `p_<class>`/`proba_<class>`/`<class>` columns.
  - `PipelineBenchmark(classes, abstain_label="ND", group_cols=(), confidence_col=None, ordinal=True,
    fallback_col=None, alpha=0.05, stage_kinds=None, info_cols=None)`:
    `evaluate(results_df, y_true_col) -> PipelineReport` (Pydantic V2). Global: `classification_metrics`
    with abstain as a class, accuracy + Wilson CI, coverage, accuracy on covered rows, abstention
    precision/recall/F1. Per stage: n, share, accuracy + Wilson CI, macro F1, within-1 accuracy on
    numeric rows, abstain rate, errors + share of all pipeline errors, per-stage confusion.
    Counterfactual: oracle-per-stage global accuracy, and removal accuracy when `fallback_col`
    (a column or a `stage -> column` mapping) is supplied, else `None`. Tables: group x stage,
    confidence level, error rows (`error_type` in `wrong_label|false_abstain|missed_abstain`)
    with stage truth/pred and info columns.
  - `PipelineReport.to_metric_values(split="", step=0) -> list[MetricValue]`: keys `accuracy`,
    `stage=<name>/accuracy`, `confidence=<level>/accuracy`, group `<col>=<value>`.
    `PipelineReport.save(directory) -> list[Path]` writes `global.csv`, `stages.csv`,
    `counterfactual.csv`, `group_stage.csv`, `by_confidence.csv`, `errors.csv`,
    `confusion_<stage>.csv` and `report.yaml`.
- `plots_pipeline.py` (imports the palette and editorial helpers from `kalibrium.plots`, returns `Figure`,
  optional `title`/`subtitle`/`footnote` for French figures; stage colours fixed by pipeline order,
  `unclaimed` neutral): `plot_stage_breakdown(report)` (100 % share bar + per-stage accuracy with CI),
  `plot_error_attribution(report)` (errors per stage and share of all errors),
  `plot_accuracy_by_group_and_stage(report, group_col)` (accuracy line + CI band, stage-share stacked
  bars below, never dual axis), `plot_stage_confusions(report)` (small multiples, counts with recall
  shading), `plot_counterfactual(report)` (current vs oracle-per-stage, removal when computed).
  Proof: `/tmp/claude-1000/ml_tool_smoke/H/proof_pipeline_benchmark.py` (synthetic 4-stage cascade with
  known per-stage accuracies, then the real 500-row missing-notes benchmark and its five PNGs).

### Batch G: class imbalance + regularization + probabilistic forecasting + charts
- `imbalance.py` (Pydantic V2 models, no imbalanced-learn):
  - `diagnose_imbalance(y, task="multiclass"|"binary") -> ImbalanceReport`: class counts
    (`dict[str, int]`), shares, `imbalance_ratio` (max/min), `per_class_ir`, `normalized_entropy`
    (Shannon / log K), `minority_classes` (share < 1/(2K)), `effective_number` per class
    (Cui et al. 2019, beta=0.999), `majority_class`, `minority_class`, `profiles`, `severity`
    (`none|mild|moderate|severe|extreme`; IR bands 1.5/3/10/30 escalated one level when entropy
    < 0.6), `severity_rule`, `notes`.
  - `severity_from_ratio(imbalance_ratio, normalized_entropy=None) -> str`,
    `effective_number(counts, beta=0.999) -> np.ndarray`.
  - `recommend_strategy(report, n_samples, model="catboost"|"lightgbm"|"xgboost"|"sklearn"|"torch",
    has_text=False) -> list[Recommendation]` ordered by priority: stratified split, imbalance-aware
    metrics (balanced accuracy, macro F1, PR-AUC, QWK for ordinal), loss reweighting
    (`auto_class_weights Balanced/SqrtBalanced`, explicit `class_weights`, effective-number weights,
    focal loss), threshold moving (links `kalibrium.thresholds`), resampling (random over/under, SMOTE
    only with numeric non-text features), balanced ensemble, post-hoc calibration (links
    `kalibrium.calibration`). Resampling and ensemble are omitted for `none`/`mild`.
  - `compute_class_weights(y, method="balanced"|"sqrt_balanced"|"effective_number"|"inverse_freq",
    beta=0.999) -> dict[label, float]` (`balanced`/`sqrt_balanced`/`effective_number`/`inverse_freq`
    rescaled to mean sample weight 1 except balanced, which already is); `sample_weights(y,
    class_weights) -> np.ndarray`.
  - `random_oversample(X, y, seed=42)`, `random_undersample(X, y, seed=42)`,
    `smote(X, y, k=5, seed=42) -> (X_res, y_res)` (own nearest-neighbour interpolation in numpy/
    scikit-learn on numeric arrays; DataFrame in → DataFrame out).
  - `model_imbalance_params(strategy, model, y) -> dict`: `none`, `auto_balanced`, `sqrt_balanced`,
    `auto_sqrt_balanced`, `class_weights`, `inverse_freq`, `effective_number`, `is_unbalance`,
    `scale_pos_weight`, `focal_loss`, `sample_weight`; CatBoost `auto_class_weights`/`class_weights`,
    LightGBM `class_weight`/`is_unbalance`/`scale_pos_weight`, XGBoost `scale_pos_weight`/
    `sample_weight`, sklearn `class_weight`, torch loss weights.
  - `prior_shift_correction(proba, train_priors, target_priors) -> np.ndarray` (Saerens adjustment,
    1-D binary in odds space, 2-D multiclass per row).
- `regularization.py`:
  - `catboost_regularization_preset(level="light"|"medium"|"strong", n_rows=10000, has_text=False)
    -> PresetDict` (dict usable as `**preset`, plus `.notes[key]`): depth, l2_leaf_reg, rsm,
    bootstrap_type=Bernoulli, subsample, random_strength, min_data_in_leaf, border_count,
    learning_rate, iterations and `od_type`/`od_wait`/`use_best_model` from
    `early_stopping.catboost_early_stopping_params`; `rsm=1.0` when `has_text`.
  - `overfitting_report(train_curve, valid_curve, metric_mode="min", patience=3, tolerance=0.01) -> dict`:
    `best_iteration`, `best_step`, `final_gap`, `relative_gap`, `gap_trend`, `gap_change`, `trend`
    (`widening|stable|narrowing`), `verdict` (`ok|watch|overfit`; `overfit` only when validation
    degraded from its best for `patience` steps while train improved, or the gap widened from an
    already meaningful level; bounded metrics use absolute 0.02/0.05, unbounded use relative 5%/20%
    for the `ok`/`watch` band), `final_train`, `final_valid`, `n_steps`, `patience`, `tolerance`,
    `steps_since_best`, `valid_degradation`, `train_improving`, `gap_widening`, `gap_scale`, `message`.
  - `catboost_curves(model) -> dict[str, list[tuple[int, float]]]` (`"learn:Logloss"` style keys).
  - `cross_validate(model_factory, X, y, cv="stratified"|"group"|"time", n_splits=5, groups=None,
    fit_params=None, metric_fns=None, gap=0, seed=42) -> DataFrame`: one row per fold (`fold`,
    `n_train`, `n_valid`, metric columns, `fit_seconds`) plus `fold="mean"` and `"std"` rows;
    StratifiedKFold/KFold, StratifiedGroupKFold/GroupKFold, TimeSeriesSplit(gap).
  - `learning_curve_data(model_factory, X, y, train_sizes, cv="stratified", n_splits=5, groups=None,
    gap=0, seed=42) -> DataFrame` (`train_size`, `requested_size`, `fold`, `n_train`, `train_score`,
    `valid_score`, `fit_seconds`).
  - `adversarial_validation(train_df, test_df, cat_features=None, text_features=None, seed=42,
    top=10) -> dict(auc, top_features, verdict, n_train, n_test, n_features,
    text_features_summarised)`: HistGradientBoosting on encoded features (one-hot ≤12 levels else
    ordinal codes, text → length/word count), 4-fold AUC, permutation importance + KS drift per
    encoded column.
  - `leakage_scan(X, y, top=10) -> DataFrame[feature, kind, n_unique, missing_pct, score, abs_corr,
    flag, note]`: normalised mutual information (target entropy; 10 quantile bins for regression),
    flags `identifier` (near-unique key), `datetime`, `constant`, `high_signal` (MI ≥ 0.5/0.6 or
    |Spearman| ≥ 0.9).
- `probabilistic.py`:
  - `catboost_quantile_params(quantiles, iterations=2000, learning_rate=0.05)` (`MultiQuantile:alpha=`),
    `lightgbm_quantile_params(quantiles, learning_rate=0.05)`, `xgboost_quantile_params(quantiles,
    learning_rate=0.05)`.
  - `fix_quantile_crossing(q_preds, method="sort"|"isotonic") -> np.ndarray` (PAVA isotonic).
  - `class QuantileRegressionAveraging(quantiles=(0.1,0.5,0.9), alpha=0.05, solver="highs",
    fix_crossing="sort")` with `fit(member_preds, y, quantiles=None)` where `member_preds` is a
    mapping `name -> (n,)`/`(n, q)` or an array `(n, members, q)`; `predict(member_preds) -> (n, q)`;
    `coef_frame() -> DataFrame[quantile, feature, weight]`. sklearn `QuantileRegressor` per level
    with a scipy `linprog` pinball fallback.
  - `crps_from_quantiles(y, q_preds, quantiles) -> float` (2 × trapezoidal integral of pinball,
    renormalised over the given levels), `pinball_by_quantile(y, q_preds, quantiles) -> DataFrame
    [quantile, pinball, mean_prediction, observed_coverage, bias]`, `interval_score(y, lo, hi,
    alpha=0.2)`, `pit_values(y, q_preds, quantiles)`, `quantile_reliability(y, q_preds, quantiles)
    -> DataFrame[nominal, observed, deviation]`, `coverage_by_group(y, lo, hi, groups) -> DataFrame
    [group, n, coverage, mean_width, missed]`, `quantile_metrics_report(y, q_preds, quantiles) ->
    dict(n, quantiles, pinball_mean, pinball, coverage, crps, crossing_rate, pit{mean,ks_stat,
    ks_pvalue,tail_mass}, interval_80, interval_90)` (interval blocks only when both levels exist).
  - Classification helpers: `entropy(proba, normalize=False)`, `margin(proba)`,
    `top_k_confidence(proba, k=2)`, `predictive_summary(proba, classes=None) -> DataFrame
    [predicted_class, confidence, second_class, second_probability, margin, entropy,
    top2_confidence]`.
- `plots_ml.py` (imports `apply_style`, `save_figure` and every palette constant from
  `kalibrium.plots`; returns `Figure`; status colours for verdicts, series colours for series):
  `plot_confusion_triple(cm_counts, labels, title=None)` (counts + recall rows + precision columns,
  shared ramp, dynamic size), `plot_imbalance(report)`, `plot_class_weights(weights_by_method)`,
  `plot_overfitting(train_curve, valid_curve, best_iteration=None, metric_mode="min")` (shaded gap,
  selected checkpoint, final-gap badge), `plot_cv_folds(df)` (wide or long input, mean line ±1 std),
  `plot_adversarial(df | result_dict)`, `plot_predicted_vs_actual(y_true, y_pred, title=None,
  ax=None)`, `plot_residuals(y_true, y_pred, title=None)` (vs prediction + histogram),
  `plot_interval_coverage(y, lo, hi, x=None, n_samples=200, nominal=None)` (band, missed points in
  red, figure legend), `plot_quantile_reliability(df)`, `plot_pit_histogram(pit)`,
  `plot_coverage_by_group(df, group_col)`, `plot_pinball_by_quantile(df)`.
  `plot_checkpoint_benchmark` is imported from `kalibrium.plots` (one implementation, `plots.py`).
  Gallery: `python -m kalibrium.plots_ml_gallery [out_dir]` renders
  all fourteen charts on synthetic data through the real modules.
  Proof: `/tmp/claude-1000/ml_tool_smoke/G/batch_g_smoke.py`, `batch_g_edges.py` and the PNGs in
  `/tmp/claude-1000/ml_tool_smoke/G/gallery/` + `edges/`.

## Batch D additions (CLI + packaging, after Batch G landed)

- `cli.py`: Typer app, `install_toon_help_patch` before creation, TOON only.
  Sub-apps `data`, `config`, `run`, `ckpt`, `metrics`, `calibrate`, `conformal`,
  `proba`, `imbalance`; top-level `init`, `status`, `plot`, `overfit`, `suggest`.
  `main() -> int`. Every command documents an `Outputs:` line. Every error is
  `error: [tool|db|io] <message> | next: <command>` on stderr, exit 1.
  `COMMAND_GROUPS` + `INTENT_HINTS` drive `suggest` (rapidfuzz, difflib
  fallback).
- `configs.py` additions: `resolve_inheritance(path)` resolves a top-level
  `extends:` path or list (relative to the declaring file, cycle-detected);
  `load_layers(*paths)` deep-merges mother/daughter files; `add()` stores the
  RESOLVED YAML when `extends:` is present, so a snapshot is self-contained.
- `scaffold.py`: `experiments/` is now part of `PROJECT_DIRS`, and
  `experiments/01_baseline/{config.yaml,README.md,train.py,evaluate.py}`
  are template files (the numbered experiment layout, config inheriting
  `../../configs/base.yaml` via `extends:`).
- `tracking.py`: `_unique_directory` gives a run or checkpoint folder the next
  free `_N` suffix instead of failing on a same-second collision. Folders are
  still never reused or overwritten.
- `calibration.py` additions: `BetaCalibrator` (Kull et al. 2017, one-vs-rest
  `LogisticRegression` on `[ln p, -ln(1-p)]`, renormalised) and
  `VennAbersCalibrator` (inductive Venn-Abers; binary `[1-p, p]`, multiclass
  one-vs-rest then renormalise). Both share `fit` / `transform` / `save` /
  `load`; `CALIBRATORS` now has `beta` and `venn_abers`.
- `plots.py` addition: `plot_checkpoint_benchmark(df, label_col, metric_cols,
  title=None, highlight=None, lower_is_better=True|Mapping[str,bool],
  subtitle=None)` — one bar panel per metric, per-metric direction, best of
  each panel in the accent blue. The CLI's `plot checkpoint-benchmark` reads the
  metrics snapshot of each checkpoint's `metrics.json`.
- `cli.py` Batch G wiring: `imbalance report`, `overfit <run>`,
  `proba report`, and `plot confusion --triple` -> `plots_ml.plot_confusion_triple`.
- Overlap resolved: `plots_ml.plot_checkpoint_benchmark` is now an import of
  `plots.plot_checkpoint_benchmark` (one implementation; the `plots.py` version
  keeps per-metric directions, `--highlight` and `--title`).

## Batch J: remote Colab runs + portable run bundles

New module `remote_colab.py` (the only module that knows Colab exists) and five
new commands. The Colab protocol is **never re-implemented**: every remote
operation is a subprocess call to the fleet's `colab-cli`, which drives Google's
official `colab` binary. `remote_colab.py` only decides the order and checks the
result.

### Public signatures

- `plan_entry(root, entry, experiment=None, config=None) -> EntryPlan`
  (`experiment`, `script`, `script_rel`, `folder`, `folder_rel`, `config_path`,
  `config_rel`, `remote_args`). An entry is either a Python script
  (`src/train.py`) or an experiment folder (`experiments/01_baseline/`). A
  folder carries its own `config.yaml` and its own name: `--experiment` and
  `--config` are refused for a folder, accepted for a script.
- `parse_dataset_args("train=synth@v1,valid=synth@v1") -> dict[str, str]`,
  `config_dataset_refs(resolved_config) -> dict[str, str]` (the `data.<role>`
  refs), `resolve_versions(store, refs) -> dict[str, DatasetVersion]`.
- `guard_datasets(root, versions, confirm, next_command) -> list[str]`: raises
  `GuardRefusedError` before any upload when the project path contains
  `etudes`/`flux` or a dataset version carries a free-text column, unless
  `--confirm-no-client-data` is given. Same rule as `hub.py`, one
  implementation of the intent, two callers.
- `build_bundle(store, plan, versions, workspace) -> Bundle`
  (`path`, `project`, `files`, `bytes`, `wheel`, `requirements`, `datasets`,
  `manifest`). `build_wheel(out_dir) -> Path` runs `uv build --wheel` in the
  tool folder. `build_requirements(root)` merges the project's
  `[project].dependencies` (and `requirements.txt` when present) with the
  wheel's own runtime dependencies.
- `export_run(store, run_ref, out=None) -> dict` / `import_run(store, bundle) ->
  dict`: the portable bundle, usable **without Colab**.
- `remote_run(store, RunOptions) -> dict`, `status(store, ref, live=True)`,
  `logs(store, ref, follow=False, lines=200)`, `pull(store, ref, keep=False)`,
  `stop(store, session)`: the five CLI commands.
- Driver helpers: `usage`, `usage_safe`, `sessions`, `session_status`,
  `new_session`, `push_file`, `pull_file`, `exec_shell`, `job_start`,
  `job_status`, `job_logs`, `job_stop`, `stop_session`, `stop_safe`,
  `auth_state`, `require_auth`.
- `python -m kalibrium.remote_colab {latest-run|export}`: the **remote** entry
  point, executed on the runtime against the pushed store. It prints a TOON
  payload between `__ML_CLI_PAYLOAD__` and `__ML_CLI_END__`; the local side
  slices it and decodes it with `cli_common.toon_query` (never a shell parser).

### Run bundle format (`kalibrium run export` / `run import`)

```
manifest.json
runs/<run folder>/...            every file of the run folder
checkpoints/<folder>/...         every file of each checkpoint of the run
```

`manifest.json` carries `format: kalibrium-run-bundle`, `format_version: 1`, the
run row (id, name, experiment, kind, status, timestamps, git sha/dirty, argv,
host, seed, notes), the **full metric history** (not only `latest_metrics`),
params, tags, the dataset refs **with `digest` + `file_sha256`** (never the
parquet), the config version (`name`, `version`, `sha256`, `yaml`), the
checkpoints (`step`, `monitor`, `score`, `sha256`, `aliases`, folder) and the
artifacts (kind, path, sha256).

`import_run` verifies each dataset **digest** exists locally (`data add` the
same file first, or import fails with `error: [db] ... | next: kalibrium data add
<name> <file>`), inserts the config version by sha, copies the folders into the
first free `runs/` / `checkpoints/` name, inserts the run **with its remote id**
and its remote `ended_at`, upserts params/metrics/tags, inserts checkpoints and
artifacts with remapped paths, and restores an alias only when it is free or
already points at that checkpoint (`aliases_skipped` names the ones kept on
another checkpoint). A parent checkpoint id is a local row id, so it is carried
as the `imported_parent_checkpoint_id` tag instead of a foreign key. A second
import of the same bundle is a no-op (`created: false`) and never duplicates a
folder, a checkpoint or a metric.

### Remote flow (`kalibrium colab run`)

1. Resolve the entry, the config and the dataset refs; **guard**; **require
   auth** (a cached OAuth token from `colab --auth=oauth2 usage`).
2. Read `colab-cli usage` (balance before).
3. Build the bundle in a temp folder: `src/`, the experiment folder (or the
   script), `configs/`, the project `pyproject.toml`/`requirements.txt`, only
   the referenced dataset parquets at their store-relative paths, a
   `sqlite3.backup()` snapshot of `.ml/ml.sqlite`, the `kalibrium` wheel, the
   generated `requirements.txt`, `manifest.json`; one `.tar.gz`.
4. `colab-cli new --session ml-<project>-<experiment>-<6hex> [--gpu|--tpu]
   [--high-mem]`, then `colab-cli status --session <s> --live` for the real
   accelerator.
5. `colab-cli push` the single tarball (one file: the 500-file transfer ceiling
   of `colab-cli` is never reached).
6. One `colab-cli exec --cmd` bootstraps the runtime: extract, `pip install uv`
   when absent, `uv pip install --system --no-deps <wheel>`, then
   `uv pip install --system -r requirements.txt`.
7. `colab-cli job start --cwd <project> --cmd "ML_EXECUTOR=colab ML_REMOTE_RUN=1
   python <entry> ..."` — a background job, so the run survives the cell wall
   clock.
8. Poll `colab-cli job status` (no log in the poll payload) until the exit code
   exists, or kill the job and release the runtime at `--timeout`.
9. `python -m kalibrium.remote_colab latest-run --experiment <exp>` on the
   runtime, then `export --run <id> --out <remote>/artifacts/run_bundle.tar.gz`.
10. `colab-cli pull` that one bundle, `import_run` it locally.
11. Read `colab-cli usage` (balance after), tag the imported run
    `executor=colab`, `accelerator` (the probed card, not the request),
    `colab_session`, `colab_job`, `colab_project`, `colab_entry`,
    `colab_remote_run`, `wall_seconds`, `compute_units`,
    `compute_units_before/after`.
12. `colab-cli stop` unless `--keep` or `--detach`; **on failure too** — the
    runtime meters by wall clock whether or not it computes.

`--detach` returns right after the job starts and writes `.ml/colab/<session>.json`
(session, job, experiment, entry, remote project, `run_id: null`). `colab
status|logs|pull|stop` resolve that file (or the `colab_session`/`colab_job`
tags of an imported run).

Why `colab-cli new` and not `colab-cli run`: `run` provisions, executes one
local script and releases — it has no push step, so it cannot carry a project,
its datasets or the store. `new` + `push` + `job start` + `stop` is the only
sequence that runs the real project.

Why the wheel is installed with `--no-deps`: its metadata requires the fleet's
path-installed `cli-common`, which no registry resolves. The training path never
imports `cli_common` (`tracking`, `store`, `configs`, `datasets` do not), and
the remote export entry point does not either, so the explicit
`requirements.txt` is sufficient — and it is printed in the command's output.

### Packaging fix (needed by the wheel)

`[tool.setuptools.package-data] kalibrium = ["sql/*.sql", "templates/**/*"]`.
Without it the built wheel had no `sql/001_init.sql` and no templates, so
`Store.create` and `scaffold.init_project` failed on any machine installing the
wheel — including the runtime.

### CLI wiring

`run export <run> [--out]`, `run import <bundle>`, and the `colab` sub-app:
`run`, `status`, `logs`, `pull`, `stop`. `COMMAND_GROUPS`/`INTENT_HINTS` list
them for `suggest`. `_remote_call` maps `GuardRefusedError`, `RemoteError`
(origin `tool|io|db|driver|remote`), `KeyError` and anything else onto
`error: [<origin>] <message> | next: <command>` with exit 1.

### Proof

`/tmp/claude-1000/ml_tool_smoke/`: `colab_proj` (synthetic 600-row dataset
`synth@v1`, `experiments/01_baseline` with a progressive `SGDClassifier` that
logs 8 steps and saves a checkpoint), `bundle_build/` (the built bundle),
`sim4/` (the bundle extracted and run in a bare `uv venv` with only the wheel +
requirements: the local stand-in for the runtime), `final_proj/` (a second store
holding the same dataset digest, where the remote bundle is imported).
Export → import → re-import, the missing-digest refusal, the confidentiality
refusals (`flux` path, text column), the auth wall, and the remote entry point
(`latest-run`, `export`) are all exercised there.

## Batch K: experiment folders, splits, TOON results

The project layout is experiment-centric. One folder per method, with its own
config, runs, checkpoints and graphs; there is no project-wide `runs/`,
`checkpoints/` or `reports/figures/` any more.

```
experiments/<experiment>/
  config.yaml  README.md # what it tests + what sets it apart
  results/<ts>_<id6>/{config.yaml,run.yaml,metrics.json}
  results/<ts>_<id6>/{train,valid,test}/{metrics.json,report.toon,confusion.csv,...}
  results/<ts>_<id6>/toon/{run,<split>}.toon
  checkpoints/<ts>_<id6>[_sN]/ + best,last symlinks
  graphs/<split>/*.png
  exports/*.tar.gz
```

- `layout.py`: `experiment_dir`, `ensure_experiment`, `results_dir`,
  `checkpoints_dir`, `graphs_dir`, `exports_dir`, `experiment_of`,
  `safe_name`. `experiment_dir` matches `catboost` to `01_catboost`; a new name
  creates `experiments/<slug>`.
- `tracking.py`: runs go to `results_dir`, checkpoints to `checkpoints_dir`,
  aliases to `best`/`last` inside the experiment. `RunHandle.log_evaluation`
  calls `evaluation.evaluate_split` and writes the split folder, its figures
  (`graphs/<split>/confusion_pair.png`, `reliability.png`) and
  `toon/<split>.toon`; `finish` writes `toon/run.toon`. A finished run without
  a test evaluation is tagged `evaluation_gap`.
- `evaluation.py`: `evaluate_split` writes `metrics.json`, `confusion.csv`,
  `recall.csv`, `precision.csv`, `per_class.csv`, `errors.csv`,
  `errors_summary.csv`, `reliability.csv`, `calibration.json`, `groups.csv`,
  `report.toon`. `errors.csv` holds one row per failure with the carried
  context (`rows=` + `carry_columns=`), `y_true`/`y_pred`, `error_type`
  (`wrong_label`/`missed_abstain`/`false_abstain`), `confidence`, `margin` and
  every class probability; `errors_summary.csv` aggregates it by each
  low-cardinality carried column (month, stage, annotation confidence).
  `proba_classes` lets the probability columns be a subset of the label set
  (1-4 with an ND abstain class), and rows without probabilities stay
  evaluable. `build_run_toon` backfills an
  old run from the store and its CSV tables. `toon_text` JSON-sanitises then
  encodes with `toon.encode`.
- `splits.py`: `ExplicitSplitter`, `RandomSplitter` (stratified or grouped),
  `TemporalSplitter`, `split_frame`, `resolve_splits(store, config)`,
  `write_splits`, `describe_splits`. Config: `data.sources` or
  `data.dataset` + `data.split {method,test_size,valid_size,stratify,group,time,key,seed}`.
  Roles are checked non-empty, `train`/`test` mandatory, keys disjoint.
- `cli.py`: `experiment new|list|show`, `split show|make`,
  `migrate layout [--graphs section=experiment] [--apply]`, `run report
  [--split] [--build]`. `plot` writes to `<experiment>/graphs/<split>` when
  `--experiment` (or `--run`) is given; study-level charts go to `graphs/`.
  `plot confusion` defaults to recall + precision, `--counts` for the matrix,
  `--triple` for the legacy three panels.
- `scaffold.py` + templates: `PROJECT_DIRS` drops `runs`, `checkpoints`,
  `reports/figures`; `init_project` creates `experiments/01_baseline/{results,
  checkpoints,graphs,exports}` and `graphs/`. `src/train.py` and
  `src/evaluate.py` use `splits.resolve_splits` and `run.log_evaluation`.
- `hub.py` / `remote_colab.py`: a pulled checkpoint lands in
  `experiments/<experiment>/checkpoints/` (experiment from `--experiment` or the
  checkpoint `run.yaml`); bundles keep their internal `runs/`/`checkpoints/`
  staging names and import into the experiment folders.

Proof: `/tmp/ml_struct_test` (init -> dataset -> `split show` -> run with three
`log_evaluation` calls -> checkpoint inside the experiment -> `run report
--split test`), plus a real tabular study
migrated with `kalibrium migrate layout --apply`.

## Batch: interchangeable techniques + encoder inference (2026-11-11)

- `techniques.py`: one registry of the training choices a study swaps without
  touching its training script. `Technique(slug, name, kind, summary, graph_ref,
  source, default_params)`, `KINDS = loss | finetune | head | threshold`,
  `TECHNIQUES`, `get`, `list_techniques(kind=None)`, `describe(slug)`,
  `build_loss(slug, **params)`, `lora_settings`, `apply_lora(model, ...)`,
  `detect_head(model)`. Importing it never imports torch: the factories import it
  inside the call, so `kalibrium technique list` runs in a scikit-learn environment.
  Losses: `bce`, `asymmetric-loss` (arXiv 2009.14119, code adapted from
  Alibaba-MIIL/ASL, MIT), `zlpr-loss` (arXiv 2208.02955, ported from bert4keras,
  Apache-2.0), `focal-loss`. Each entry carries `graph_ref`, the
  `math_technique:<slug>` node of `arxiv-cli graph`.
  `apply_lora` forces the classification head into `modules_to_save`: PEFT freezes
  every parameter that is not an adapter, so a head left out never trains
  (verified in peft 0.21.2).
- `serving.py`: `EncoderClassifier.load(checkpoint, device, labels, num_labels)`,
  `.predict_proba(texts, batch_size, max_length)`, `.binarize(proba, thresholds)`,
  `.predict(...)`, plus `load_thresholds(path)`. Handles a plain transformers
  checkpoint and a LoRA folder: an adapter saves **adapters only**, so the base
  model named in `adapter_config.json` is loaded first and the head width is read
  from `adapter_model.safetensors`. Loading an adapter as a plain checkpoint
  silently leaves the head at its random init.
- `cli.py`: `technique list|show [--graph]`, `predict --checkpoint --csv
  --text-col [--labels --thresholds --output]`. `predict` needs torch in the
  active environment: it says so and points at the project venv.

Proof: `kalibrium technique list --kind loss` in the torch-free tool venv;
`kalibrium predict` on a LoRA checkpoint (`bert-tiny`, 702 verbatims, proba + pred
columns written); the ARC encoder trainer run end to end (8 % of the verbatims,
CPU, macro-F1 0.300 at 0.5 -> 0.391 at per-label thresholds).
