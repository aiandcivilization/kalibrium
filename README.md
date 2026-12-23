# ml-cli

Manage an ML study from one command: scaffold a project, commit immutable
dataset and config versions, record runs and checkpoints, compute metrics,
calibration and conformal reports, and render charts. A run can be exported as
one portable bundle, and an experiment can be trained on a Google Colab runtime
and pulled back into the same store. Every answer is TOON on stdout; every
write prints its proof.

Read `ml-cli <command> --help` before a command: it carries the flags, the
output schema and the tricks for that exact command.

`ml-tool` is the standalone repository
(`https://github.com/aiandcivilization/ml-tool`); the legacy copy under
`~/.god-tier-cli/tools/ml_tool/` is retired and archived, so all code changes
belong here.

## Quickstart

```bash
# 1. create the project layout (idempotent: existing files are kept)
ml-cli init my-study --name my-study --datasets train,valid,test
cd my-study

# 2. commit a dataset version (immutable, content-addressed)
ml-cli data add train data/raw/train.csv --key id --target target --date date
ml-cli data log train
ml-cli data diff train@v1 train@v2 --rows 10

# 3. snapshot a config (a `extends:` chain is resolved first)
ml-cli config add configs/base.yaml --message "initial"
ml-cli config add experiments/01_baseline/config.yaml --name base
ml-cli config diff base@v1 base@v2

# 4. train from the template, then inspect the run
ml-cli run list
ml-cli run show <run-id>
ml-cli run compare <run-a> <run-b> --metrics accuracy,f1_macro --split valid
ml-cli ckpt list --experiment 01_baseline
ml-cli ckpt show 01_baseline:best

# 5. restore the config that produced a checkpoint
ml-cli config restore 01_baseline:best --out configs/restored/best.yaml

# 6. score predictions from a CSV
ml-cli metrics compute preds.csv --true-col target --pred-col pred \
  --proba-cols p1,p2,p3,p4 --classes 1,2,3,4 --group-col segment \
  --run <run-id> --split test
ml-cli calibrate report preds.csv --true-col target \
  --proba-cols p1,p2,p3,p4 --classes 1,2,3,4 --bins 15
ml-cli conformal report preds.csv --true-col target \
  --proba-cols p1,p2,p3,p4 --classes 1,2,3,4 \
  --levels 0.8,0.9,0.95 --score aps

# 7. charts (PNG paths are printed)
ml-cli plot confusion --csv preds.csv --true-col target --pred-col pred --experiment 01_baseline
ml-cli plot reliability --csv preds.csv --true-col target \
  --proba-cols p1,p2,p3,p4 --classes 1,2,3,4
ml-cli plot learning-curve --run <run-id> --metric f1_macro --split valid
ml-cli plot leaderboard --metric f1_macro --split test
ml-cli plot checkpoint-benchmark --experiment 01_baseline \
  --metrics test/f1_macro,test/log_loss

# 8. move a run between projects, or bring one back from Colab
ml-cli run export <run-id> --out /tmp/run_bundle.tar.gz
ml-cli run import /tmp/run_bundle.tar.gz

# 9. not sure which command?
ml-cli suggest "compare two dataset versions"
```

Run all Python calls from the project root (or any subfolder): `Store.open()`
walks up to the nearest `.ml/ml.sqlite`.

## NLP primitives

`ml_tool.nlp` carries the text and multi-label contract shared by NLP studies.
It imports polars, numpy and scikit-learn only: tokenizers, torch and
SentenceTransformers stay in the project's training script.

```python
from ml_tool.nlp import (
    EmbeddingSpec, LabelSchema, TextCleaner, TextDataset, multilabel_metrics,
)

schema = LabelSchema.from_mapping({"motif": 0, "delai": 1})   # sorted order
cleaner = TextCleaner(min_length=20, max_length=512)
dataset = TextDataset.from_csv("data/train.csv", schema, cleaner=cleaner)

parts = dataset.split(test_size=0.1, valid_size=0.1, seed=42)
report = multilabel_metrics(parts["test"].labels, parts["test"].matrix, labels=schema)
print(report.to_dict())          # eval_f1_micro, eval_f1_macro, eval_hamming_loss...
print(report.per_class)          # precision, recall, f1, support per label
```

- `LabelSchema` validates the label universe, parses comma-separated rows and
  encodes/decodes multi-hot vectors. The order of `schema.labels` is the model
  output order.
- `TextCleaner` normalizes whitespace and control characters, applies the length
  bounds and removes duplicate verbatims before a split.
- `TextDataset` binds a cleaned frame to a schema and splits train/valid/test
  with frequency-aware label-combination stratification.
- `EmbeddingSpec` holds a backbone id, its max sequence length and the official
  EmbeddingGemma prompt templates (`task: classification | query: ...`).
- `multilabel_metrics` returns micro/macro/weighted/samples F1, subset accuracy,
  hamming loss and the per-class table.

## Time-series primitives

`ml_tool.timeseries` carries the reusable feature contract shared by
forecasting studies. Every derived feature is computed inside each entity
group, on a copy sorted by time, from the series shifted by `horizon`, so a
row at `t` never sees a value after `t - horizon`.

```python
from ml_tool.timeseries import TimeSeriesFeatureSpec

spec = TimeSeriesFeatureSpec(
    time_col="date_valid",
    columns=("load_factor_pct", "ghi_weighted_w_m2", "cloud_cover_weighted_pct"),
    group_cols=(),
    horizon=96,                 # day-ahead at 15-minute resolution
    lags=(96, 192, 672, 35040),
    differences=(96, 672),
    pct_changes=(96,),
    rolling_windows=(96, 672, 35040),
    rolling_stats=("mean", "std", "min", "max", "q10", "q90"),
    expanding_stats=("mean", "std"),
    ewma_spans=(96, 672),
    calendar_features=("hour", "minute", "weekday", "dayofyear", "month", "is_weekend"),
    cyclic_features=("hour", "weekday", "dayofyear"),
    fourier_periods=(24.0, 8766.0),
    fourier_terms=2,
    prefix="ts",
)
features = spec.transform(frame)
```

- `TimeSeriesFeatureSpec` is a frozen, validated declaration (time column,
  numeric series, groups, horizon, lags, differences, rolling/expanding/EWMA
  statistics, calendar, cyclic and Fourier harmonics). The same spec can be
  applied to train, validation and inference frames, and saved in a config.
- `spec.feature_names(frame)` returns the deterministic output schema;
  `spec.transform(frame)` appends features while preserving the original row
  order and never mutating the input.
- Rolling and expanding features operate on the `t - horizon` base series with
  full-window defaults (`rolling_min_samples` makes partial windows explicit).
- Panel data uses `group_cols`: shifts and windows reset at each group
  boundary, so one frame can include several regions, sites or challenges.
- Calendar features cover second, minute, hour, ISO weekday, day-of-year,
  month, quarter, week, day, weekend and month-boundary flags. Cyclic and
  Fourier features share the same timestamp axis (periods in hours for temporal
  columns, or in column units for numeric time axes). Duplicate timestamps are
  rejected; `expected_freq="15m"` optionally rejects irregular spacing, and
  `pct_change_eps` guards near-zero percentage denominators.

Leak-free time-series workflow:

- `ml-cli split make --method temporal --gap <horizon> --embargo <k>
  --calib-size <share>` writes isolated `train/calib/valid/test` parquet
  roles; cuts align on unique timestamps by default.
- `ml-cli split walk-forward --time-col t --folds 5 --horizon 96` draws
  expanding/rolling walk-forward folds; `--label-end-col` purges training rows
  whose label window overlaps validation.
- `ml-cli split audit config.yaml` verifies strict chronology, no timestamp
  leak and the requested gap between roles.
- `ml_tool.timeseries.audit_feature_leakage(...)` rejects target-in-features,
  forbidden prefixes, duplicate timestamps and lags shorter than the horizon.
- Quantile calibration: `ml-cli calibrate quantile` (monotone binned
  quantile isotonic); conformal: `ml-cli conformal report --task regression`
  (CQR, asymmetric/normalized/clipped/Mondrian in the library, weighted and
  ensemble EnCQR-style classes, plus online `ConformalPIDRegressor`).

## Hugging Face Hub

`ml-cli hub` publishes immutable dataset versions and checkpoints to private
Hugging Face repositories, and pulls them back with digest verification. It is
an optional extra:

```bash
cd ~/ml-tool && uv sync --extra hub
ml-cli hub whoami                 # username only, never the token
ml-cli hub probe                  # API reachability + token status

# private dataset repo: <user>/<project>-datasets
ml-cli hub push-dataset train@v2 --repo <user>/<project>-datasets \
  --private --confirm-no-client-data
ml-cli hub push-ckpt 01_baseline:best --repo <user>/<project>-models \
  --private --confirm-no-client-data --alias-branch best

ml-cli hub list <user>/<project>-datasets
ml-cli hub pull-dataset <user>/<project>-datasets train --version 2 --register
ml-cli hub pull-ckpt <user>/<project>-models <folder> --import \
  --experiment 01_baseline --alias best
```

Pushes are private-only. `--confirm-no-client-data` is mandatory when the
project path contains `etudes` or `flux`, or when a dataset carries free-text
columns. The layout is fixed: `data/<name>/v{NNN}_{YYYYMMDD}_{digest8}.parquet`
plus a `.yaml` sidecar and a generated `README.md` dataset card; checkpoints go
to `checkpoints/{YYYYMMDD-HHMMSS}_{experiment}_{run6}/` with a model card and a
`MANIFEST.sha256`. Every push writes an `artifact` row whose path is the commit
URL and prints the repo URL, commit sha/URL, uploaded files and tag.

## Remote runs on Google Colab

`ml-cli colab` rents a Colab runtime, pushes the project, runs the experiment
there and merges the produced run back into the local store. It drives the
fleet's `gpu-cli --provider colab` (which drives Google's official `colab` binary): the Colab
protocol is never re-implemented here. The runtime meters compute units by wall
clock, so it is released at the end — on success **and** on failure — unless
`--keep` or `--detach` is given.

```bash
# one interactive authorization per machine, then the CLI never asks again
colab --auth=oauth2 usage
gpu-cli --provider colab usage       # balance and live burn rate
gpu-cli --provider colab sessions    # which runtimes the account still holds

# an experiment folder carries its own config and name
ml-cli colab run experiments/01_baseline \
  --datasets train=synth@v1 --gpu T4 --confirm-no-client-data

# a script entry takes --config/--experiment
ml-cli colab run src/train.py --experiment 01_baseline \
  --config experiments/01_baseline/config.yaml --datasets train=synth@v1

# a long run: start it, then collect it later
ml-cli colab run experiments/01_baseline --datasets train=synth@v1 --detach
ml-cli colab status <session>          # live accelerator, job state
ml-cli colab logs <session> --follow   # stream the remote log
ml-cli colab pull <session>            # export, pull, import, release
ml-cli colab stop <session>            # release now
```

What `colab run` does, in order: build a bundle (`src/`, the experiment folder,
`configs/`, the project `pyproject.toml`, **only** the referenced dataset
parquet files, a consistent copy of `.ml/ml.sqlite`, and the `ml_tool` wheel
built with `uv build`), provision the session, push the single archive, install
the wheel and the derived requirements on the runtime (`uv pip install
--system`), start the training as a background job with `ML_EXECUTOR=colab
ML_REMOTE_RUN=1`, poll it, export the produced run on the runtime, pull that
bundle, import it, and stop the runtime. The imported run is tagged
`executor=colab`, `accelerator` (read from `gpu-cli --provider colab status --live`, never from
the request), `colab_session`, `colab_job`, `wall_seconds` and
`compute_units` (the `gpu-cli --provider colab usage` balance before minus after).

Colab is an external Google service. The command refuses to upload anything
when the project path contains `etudes` or `flux`, or when a pushed dataset has
a free-text column, and prints the exact command to re-run with
`--confirm-no-client-data`.

## Moving a run between projects

`ml-cli run export` writes one `.tar.gz` holding the run row, its params, its
**full** metric history, the dataset refs with their digests, the config version,
the checkpoint folders with their aliases, and the artifacts. Dataset parquet
files are not copied: the importer verifies each digest exists locally.

```bash
ml-cli run export <run-id> --out /tmp/bundle.tar.gz
ml-cli run import /tmp/bundle.tar.gz     # idempotent, remaps paths, keeps the run id
```

`import` refuses when a dataset digest is absent (`next: ml-cli data add <name>
<file>`), keeps the remote run id, and restores an alias only when it is free or
already points at that checkpoint; the others are listed in `aliases_skipped`.

## Project layout

```
my-study/
  .ml/ml.sqlite            dataset / config / run / checkpoint store
  README.md TASK.md MCD_SCHEMA.md CONCLUSION.html
  configs/base.yaml        shared config
  configs/versions/        immutable snapshots vNNN_<sha8>.yaml
  configs/restored/        configs recovered from a checkpoint
  data/raw/ data/labels/   files as received
  data/datasets/<name>/    immutable versions vNNN_<digest8>.parquet
  sql/                     extraction queries
  src/                     train.py and evaluate.py templates
  graphs/                  study-level charts only (leaderboard across experiments)
  .ml/colab/<session>.json remote session record of a `--detach` run

  experiments/<experiment>/       one folder per method tested
    config.yaml                   the config this experiment runs
    README.md # what it tests + what sets it apart
    results/<ts>_<id6>/           per-run: config.yaml, run.yaml, metrics.json
      train/ valid/ test/         metrics.json, report.toon, confusion.csv,
                                  errors.csv, errors_summary.csv, reliability.csv
      toon/run.toon               every split, agent-readable TOON
    checkpoints/<ts>_<id6>[_sN]/  several checkpoints + best/last symlinks
    graphs/<split>/               every figure, split by split
    exports/                      run bundles written by `ml-cli run export`
```

## Python API

```python
from ml_tool.tracking import Tracker
from ml_tool import datasets, configs, metrics, calibration, conformal, plots

tracker = Tracker()                       # walks up to the project root
with tracker.start_run(
    name="catboost-v1", experiment="01_baseline", kind="train",
    config="configs/base.yaml",          # path, dict or ConfigVersion
    datasets={"train": "train@v2", "valid": "train@v1"},
    params={"depth": 6}, seed=42,
) as run:
    run.log_metrics({"f1_macro": 0.81}, step=1, split="valid")
    run.save_checkpoint(
        {"model.cbm": "artifacts/model.cbm"},
        step=1, monitor="valid/f1_macro", score=0.81, mode="max",
    )
```

Other entry points:

- `datasets.add_version(store, name, path, key_columns=...,
  target_column=...)` returns `(version, created)`; `datasets.diff(store, a, b,
  sample_rows=10)` returns `(DiffSummary, DataFrame)`.
- `configs.resolve_inheritance(path)` resolves an `extends:` chain;
  `configs.deep_merge(mother, daughter)` merges layers; `configs.restore(store,
  "exp:best")` writes the config of a checkpoint.
- `metrics.classification_metrics`, `metrics.metrics_by_group`,
  `calibration.calibration_report`, `calibration.BetaCalibrator`,
  `calibration.VennAbersCalibrator`, `conformal.coverage_curve`.
- `plots.plot_confusion_matrix`, `plots.plot_reliability_diagram`,
  `plots.plot_coverage_curve`, `plots.plot_learning_curve`,
  `plots.plot_leaderboard`, `plots.plot_checkpoint_benchmark`; each returns a
  `Figure`, `plots.save_figure(fig, path)` writes the PNG.

See `DESIGN.md` for the module contract and `TECH.md` for the technology
decisions.
