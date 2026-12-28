-- kalibrium project store, schema version 1.
-- Design: MLflow-style normalised params/metrics + latest_metrics shortcut,
-- trackio-style content-addressed versions (UNIQUE digest) + aliases table.
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    key_columns TEXT,
    target_column TEXT,
    date_column TEXT,
    description TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_versions (
    id INTEGER PRIMARY KEY,
    dataset_id INTEGER NOT NULL REFERENCES datasets(id),
    version INTEGER NOT NULL,
    digest TEXT NOT NULL,
    file_sha256 TEXT NOT NULL,
    n_rows INTEGER NOT NULL,
    n_cols INTEGER NOT NULL,
    schema_json TEXT NOT NULL,
    profile_json TEXT,
    path TEXT NOT NULL,
    source_path TEXT,
    parent_id INTEGER REFERENCES dataset_versions(id),
    message TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (dataset_id, version),
    UNIQUE (dataset_id, digest)
);

CREATE TABLE IF NOT EXISTS configs (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    version INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    yaml TEXT NOT NULL,
    source_path TEXT,
    message TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (name, version),
    UNIQUE (name, sha256)
);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    experiment TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'train',
    status TEXT NOT NULL CHECK (status IN ('running', 'finished', 'failed', 'killed')),
    started_at TEXT NOT NULL,
    ended_at TEXT,
    config_id INTEGER REFERENCES configs(id),
    parent_checkpoint_id INTEGER REFERENCES checkpoints(id),
    git_sha TEXT,
    git_dirty INTEGER,
    argv TEXT,
    host TEXT,
    seed INTEGER,
    run_dir TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS run_datasets (
    run_id TEXT NOT NULL REFERENCES runs(id),
    dataset_version_id INTEGER NOT NULL REFERENCES dataset_versions(id),
    role TEXT NOT NULL,
    PRIMARY KEY (run_id, role)
);

CREATE TABLE IF NOT EXISTS params (
    run_id TEXT NOT NULL REFERENCES runs(id),
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (run_id, key)
);

CREATE TABLE IF NOT EXISTS metrics (
    run_id TEXT NOT NULL REFERENCES runs(id),
    key TEXT NOT NULL,
    split TEXT NOT NULL DEFAULT '',
    grp TEXT NOT NULL DEFAULT '',
    step INTEGER NOT NULL DEFAULT 0,
    value REAL,
    ts TEXT NOT NULL,
    PRIMARY KEY (run_id, key, split, grp, step)
);

CREATE TABLE IF NOT EXISTS latest_metrics (
    run_id TEXT NOT NULL REFERENCES runs(id),
    key TEXT NOT NULL,
    split TEXT NOT NULL DEFAULT '',
    grp TEXT NOT NULL DEFAULT '',
    step INTEGER NOT NULL,
    value REAL,
    PRIMARY KEY (run_id, key, split, grp)
);

CREATE TABLE IF NOT EXISTS checkpoints (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    path TEXT UNIQUE NOT NULL,
    step INTEGER,
    monitor TEXT,
    score REAL,
    sha256 TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS aliases (
    name TEXT PRIMARY KEY,
    checkpoint_id INTEGER NOT NULL REFERENCES checkpoints(id),
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tags (
    run_id TEXT NOT NULL REFERENCES runs(id),
    key TEXT NOT NULL,
    value TEXT,
    PRIMARY KEY (run_id, key)
);

CREATE INDEX IF NOT EXISTS ix_metrics_key ON metrics (key, split);
CREATE INDEX IF NOT EXISTS ix_runs_experiment ON runs (experiment, started_at);
