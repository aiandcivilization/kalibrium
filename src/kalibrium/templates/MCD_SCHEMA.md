# Conceptual data model — {{project_name}}

The MCD names the entities, their business keys and the lineage links that the
project store records. It is the reference for the SQL extraction queries and
for the dataset versions.

## Entities

| Entity | Business key | Main attributes | Source |
|---|---|---|---|
| Row / observation | `id` | target, date, features | `data/raw/` |
| Dataset | `name` | key columns, target, date column | `datasets` |
| Dataset version | `(name, digest)` | version, rows, columns, profile | `dataset_versions` |
| Config version | `(name, sha256)` | version, YAML text | `configs` |
| Run | `run_id` | kind, status, seed, git sha, argv | `runs` |
| Metric | `(run_id, key, split, group, step)` | value | `metrics` |
| Checkpoint | `path` | step, monitor, score, sha256 | `checkpoints` |
| Alias | `name` (`exp:best`) | checkpoint | `aliases` |
| Artifact | `(run_id, path)` | kind, sha256 | `artifacts` |
| Result | `(run_id, split)` | metrics, calibration, conformal | `metrics` rows |

## Relations

```
Dataset 1 --- n DatasetVersion
DatasetVersion n --- m Run        (run_datasets, role: train/valid/test/calib)
ConfigVersion 1 --- n Run
Run 1 --- n Checkpoint
Run 1 --- n Metric
Run 1 --- n Artifact
Checkpoint 1 --- n Alias           (experiment:best, experiment:last)
Checkpoint 1 --- n Run             (parent_checkpoint: evaluate runs)
```

## Invariants

- A dataset version is immutable and content-addressed by `(schema + sorted row
  hashes)`. Identical rows in another order reuse the existing version.
- A config version is immutable and deduplicated by the SHA-256 of its exact text.
- A run stores the resolved config, the dataset versions per role and the git sha.
- A checkpoint folder is created with `exist_ok=False` and never overwritten.
- `experiment:best` follows one monitor; changing the monitor starts a new best.

## Extraction queries

List the SQL files under `sql/` and the source tables they read.

| Query | Source | Grain | Output |
|---|---|---|---|
| `sql/01_extract.sql` | | | `data/raw/extract.csv` |
