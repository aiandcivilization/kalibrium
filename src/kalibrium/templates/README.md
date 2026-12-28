# {{project_name}}

Machine-learning study managed by `kalibrium`. The project keeps one SQLite store
(`.ml/ml.sqlite`) for dataset versions, config versions, runs and checkpoints.

## The four study files

| File | Purpose |
|---|---|
| `README.md` | This page: scope, layout, quickstart. |
| `TASK.md` | The question, the data perimeter, the metric and the acceptance criteria. |
| `MCD_SCHEMA.md` | Conceptual data model: entities, keys, relations, lineage. |
| `CONCLUSION.html` | Final report: findings, figures, limitations, decision. |

## Layout

```
.ml/ml.sqlite            run / dataset / config / checkpoint store
configs/base.yaml        project, data, model, training, calibration, conformal...
configs/versions/        immutable config snapshots (vNNN_<sha8>.yaml)
experiments/01_baseline/ one folder per experiment (see below)
data/raw/                files as received (csv)
data/labels/             human or LLM labels
data/datasets/<name>/    immutable versions vNNN_<digest8>.parquet
sql/                     extraction queries
src/train.py             training entry point
src/evaluate.py          evaluation entry point
graphs/                  study-level charts (leaderboard across experiments)
```

### One folder per experiment

```
experiments/01_baseline/
  config.yaml               the config this experiment runs
  README.md                 what it tests + what sets it apart
  results/<run>/            every run: config.yaml, run.yaml, metrics.json
  checkpoints/<ckpt>/       every checkpoint; one experiment holds several
  checkpoints/best,last     aliases of the best and latest checkpoint
  graphs/                   every figure of this experiment
  exports/                  portable run bundles
```

An experiment is one method being tested, for example *CatBoost with ordinal
weights*. It owns several runs and several checkpoints. There is no global
`runs/`, `checkpoints/` or `reports/figures` folder any more: `kalibrium
experiment new <name>` creates the folder, `kalibrium plot ... --experiment <name>`
writes into `<experiment>/graphs/`.

## Quickstart

```bash
# 1. Commit the first dataset versions (identical content is a no-op).
kalibrium data add train data/raw/train.csv --key id --target target
kalibrium data add valid data/raw/valid.csv --key id --target target
kalibrium data add test  data/raw/test.csv  --key id --target target

# 2. Diff two versions: added / removed / changed rows, schema and target shift.
kalibrium data diff train@v1 train@v2 --rows 20

# 3. Snapshot the config (deduplicated by sha256).
kalibrium config add configs/base.yaml

# 4. Train; the run records the config, dataset versions, git sha and argv.
#    Run from the project root with an environment that exposes kalibrium.
uv run --project ~/.god-tier-cli/tools/kalibrium python src/train.py \
  --config configs/base.yaml --experiment baseline

# 5. Inspect runs and checkpoints.
kalibrium run list
kalibrium ckpt list --experiment baseline

# 6. Evaluate the best checkpoint (restores its config and feature list).
uv run --project ~/.god-tier-cli/tools/kalibrium python src/evaluate.py \
  --checkpoint baseline:best

# 7. Restore the config that produced the best checkpoint.
kalibrium config restore baseline:best
```

## Rules

- Dataset versions and config versions are immutable. Never edit a file under
  `data/datasets/` or `configs/versions/`; commit a new version instead.
- A run is reproducible from `run.yaml`, `config.yaml` and the dataset refs it
  names. Restore the config before re-running.
- Calibrate and conformalize on a split that was never used for fitting.
- Keep every chart reproducible from a logged run or a committed dataset.
