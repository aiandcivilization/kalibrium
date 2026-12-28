"""SQLite store of an ML project (``.ml/ml.sqlite``) and project root discovery."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any

from kalibrium.ontology import (
    Checkpoint,
    ColumnSchema,
    ConfigVersion,
    Dataset,
    DatasetVersion,
    MetricValue,
    Run,
)

MARKER_DIR = ".ml"
DB_NAME = "ml.sqlite"
SCHEMA_VERSION = "1"


class ProjectNotFound(RuntimeError):
    pass


def now_iso() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def find_root(start: Path | None = None) -> Path:
    """Walk up from ``start`` until a folder holding ``.ml/`` is found."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / MARKER_DIR / DB_NAME).exists():
            return candidate
    raise ProjectNotFound(
        f"no kalibrium project above {current} (missing {MARKER_DIR}/{DB_NAME}); run `kalibrium init <dir>`"
    )


def _load_schema_sql() -> str:
    return (
        resources.files("kalibrium")
        .joinpath("sql/001_init.sql")
        .read_text(encoding="utf-8")
    )


class Store:
    """Typed access to the project database. Every reader returns ontology objects."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self.db_path = self.root / MARKER_DIR / DB_NAME

    # -- connection -------------------------------------------------------
    @classmethod
    def create(cls, root: Path) -> Store:
        store = cls(root)
        store.db_path.parent.mkdir(parents=True, exist_ok=True)
        with store.connect() as con:
            con.executescript(_load_schema_sql())
            con.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
                (SCHEMA_VERSION,),
            )
            con.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('created_at', ?)",
                (now_iso(),),
            )
        return store

    @classmethod
    def open(cls, start: Path | None = None) -> Store:
        return cls(find_root(start))

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.db_path, timeout=30)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("PRAGMA journal_mode=WAL")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def rel(self, path: Path | str) -> str:
        """Store paths relative to the project root so the project can move."""
        p = Path(path).resolve()
        try:
            return str(p.relative_to(self.root))
        except ValueError:
            return str(p)

    def abs(self, path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else self.root / p

    # -- datasets -----------------------------------------------------------
    def get_or_create_dataset(
        self,
        name: str,
        key_columns: list[str] | None = None,
        target_column: str | None = None,
        date_column: str | None = None,
        description: str | None = None,
    ) -> Dataset:
        with self.connect() as con:
            row = con.execute(
                "SELECT * FROM datasets WHERE name = ?", (name,)
            ).fetchone()
            if row is None:
                con.execute(
                    "INSERT INTO datasets(name, key_columns, target_column, date_column, description, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        name,
                        json.dumps(key_columns or []),
                        target_column,
                        date_column,
                        description,
                        now_iso(),
                    ),
                )
            else:
                updates = {
                    "key_columns": json.dumps(key_columns) if key_columns else None,
                    "target_column": target_column,
                    "date_column": date_column,
                    "description": description,
                }
                for column, value in updates.items():
                    if value is not None:
                        con.execute(
                            f"UPDATE datasets SET {column} = ? WHERE name = ?",
                            (value, name),
                        )
            row = con.execute(
                "SELECT * FROM datasets WHERE name = ?", (name,)
            ).fetchone()
        return self._dataset(row)

    def get_dataset(self, name: str) -> Dataset:
        with self.connect() as con:
            row = con.execute(
                "SELECT * FROM datasets WHERE name = ?", (name,)
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown dataset {name!r}; run `kalibrium data list`")
        return self._dataset(row)

    def list_datasets(self) -> list[dict[str, Any]]:
        with self.connect() as con:
            rows = con.execute(
                "SELECT d.name, d.key_columns, d.target_column, d.date_column, COUNT(v.id) AS versions,"
                " MAX(v.version) AS latest, (SELECT n_rows FROM dataset_versions x WHERE x.dataset_id = d.id"
                " ORDER BY version DESC LIMIT 1) AS latest_rows"
                " FROM datasets d LEFT JOIN dataset_versions v ON v.dataset_id = d.id GROUP BY d.id ORDER BY d.name"
            ).fetchall()
        return [dict(r) for r in rows]

    def insert_dataset_version(self, values: dict[str, Any]) -> DatasetVersion:
        with self.connect() as con:
            cur = con.execute(
                "INSERT INTO dataset_versions(dataset_id, version, digest, file_sha256, n_rows, n_cols, schema_json,"
                " profile_json, path, source_path, parent_id, message, created_at)"
                " VALUES (:dataset_id, :version, :digest, :file_sha256, :n_rows, :n_cols, :schema_json,"
                " :profile_json, :path, :source_path, :parent_id, :message, :created_at)",
                {**values, "created_at": now_iso()},
            )
            version_id = cur.lastrowid
        return self.get_dataset_version_by_id(int(version_id))

    def find_dataset_version_by_digest(
        self, dataset_id: int, digest: str
    ) -> DatasetVersion | None:
        with self.connect() as con:
            row = con.execute(
                "SELECT v.*, d.name AS dataset_name FROM dataset_versions v JOIN datasets d ON d.id = v.dataset_id"
                " WHERE v.dataset_id = ? AND v.digest = ?",
                (dataset_id, digest),
            ).fetchone()
        return self._dataset_version(row) if row else None

    def get_dataset_version_by_id(self, version_id: int) -> DatasetVersion:
        with self.connect() as con:
            row = con.execute(
                "SELECT v.*, d.name AS dataset_name FROM dataset_versions v JOIN datasets d ON d.id = v.dataset_id"
                " WHERE v.id = ?",
                (version_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown dataset version id {version_id}")
        return self._dataset_version(row)

    def resolve_dataset_ref(self, ref: str) -> DatasetVersion:
        """``name`` (latest), ``name@v3``, ``name@3``, ``name@<digest prefix>``, ``name@latest``."""
        name, _, selector = ref.partition("@")
        dataset = self.get_dataset(name)
        with self.connect() as con:
            base = (
                "SELECT v.*, d.name AS dataset_name FROM dataset_versions v JOIN datasets d ON d.id = v.dataset_id"
                " WHERE v.dataset_id = ?"
            )
            if selector in ("", "latest"):
                row = con.execute(
                    base + " ORDER BY v.version DESC LIMIT 1", (dataset.id,)
                ).fetchone()
            elif selector.lstrip("v").isdigit():
                row = con.execute(
                    base + " AND v.version = ?", (dataset.id, int(selector.lstrip("v")))
                ).fetchone()
            else:
                row = con.execute(
                    base + " AND v.digest LIKE ?", (dataset.id, selector + "%")
                ).fetchone()
        if row is None:
            raise KeyError(f"no version {ref!r}; run `kalibrium data log {name}`")
        return self._dataset_version(row)

    def list_dataset_versions(self, name: str) -> list[DatasetVersion]:
        dataset = self.get_dataset(name)
        with self.connect() as con:
            rows = con.execute(
                "SELECT v.*, d.name AS dataset_name FROM dataset_versions v JOIN datasets d ON d.id = v.dataset_id"
                " WHERE v.dataset_id = ? ORDER BY v.version",
                (dataset.id,),
            ).fetchall()
        return [self._dataset_version(r) for r in rows]

    # -- configs ------------------------------------------------------------
    def insert_config(
        self,
        name: str,
        sha256: str,
        yaml_text: str,
        source_path: str | None,
        message: str | None,
    ) -> tuple[ConfigVersion, bool]:
        with self.connect() as con:
            row = con.execute(
                "SELECT * FROM configs WHERE name = ? AND sha256 = ?", (name, sha256)
            ).fetchone()
            if row is not None:
                return self._config(row), False
            version = con.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 FROM configs WHERE name = ?",
                (name,),
            ).fetchone()[0]
            cur = con.execute(
                "INSERT INTO configs(name, version, sha256, yaml, source_path, message, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (name, version, sha256, yaml_text, source_path, message, now_iso()),
            )
            row = con.execute(
                "SELECT * FROM configs WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
        return self._config(row), True

    def resolve_config_ref(self, ref: str) -> ConfigVersion:
        name, _, selector = ref.partition("@")
        with self.connect() as con:
            if selector in ("", "latest"):
                row = con.execute(
                    "SELECT * FROM configs WHERE name = ? ORDER BY version DESC LIMIT 1",
                    (name,),
                ).fetchone()
            elif selector.lstrip("v").isdigit():
                row = con.execute(
                    "SELECT * FROM configs WHERE name = ? AND version = ?",
                    (name, int(selector.lstrip("v"))),
                ).fetchone()
            else:
                row = con.execute(
                    "SELECT * FROM configs WHERE name = ? AND sha256 LIKE ?",
                    (name, selector + "%"),
                ).fetchone()
        if row is None:
            raise KeyError(f"no config {ref!r}; run `kalibrium config list`")
        return self._config(row)

    def get_config(self, config_id: int) -> ConfigVersion:
        with self.connect() as con:
            row = con.execute(
                "SELECT * FROM configs WHERE id = ?", (config_id,)
            ).fetchone()
        return self._config(row)

    def list_configs(self) -> list[dict[str, Any]]:
        with self.connect() as con:
            rows = con.execute(
                "SELECT c.name, c.version, substr(c.sha256, 1, 12) AS sha, c.source_path, c.message, c.created_at,"
                " (SELECT COUNT(*) FROM runs r WHERE r.config_id = c.id) AS runs"
                " FROM configs c ORDER BY c.name, c.version"
            ).fetchall()
        return [dict(r) for r in rows]

    # -- runs -----------------------------------------------------------------
    def insert_run(self, values: dict[str, Any]) -> None:
        with self.connect() as con:
            con.execute(
                "INSERT INTO runs(id, name, experiment, kind, status, started_at, config_id, parent_checkpoint_id,"
                " git_sha, git_dirty, argv, host, seed, run_dir, notes)"
                " VALUES (:id, :name, :experiment, :kind, 'running', :started_at, :config_id, :parent_checkpoint_id,"
                " :git_sha, :git_dirty, :argv, :host, :seed, :run_dir, :notes)",
                values,
            )

    def set_run_status(
        self, run_id: str, status: str, ended_at: str | None = None
    ) -> None:
        """Close a run; ``ended_at`` keeps the remote timestamp when importing a bundle."""
        with self.connect() as con:
            con.execute(
                "UPDATE runs SET status = ?, ended_at = ? WHERE id = ?",
                (status, ended_at or now_iso(), run_id),
            )

    def link_dataset(self, run_id: str, role: str, dataset_version_id: int) -> None:
        with self.connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO run_datasets(run_id, dataset_version_id, role) VALUES (?, ?, ?)",
                (run_id, dataset_version_id, role),
            )

    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        with self.connect() as con:
            con.executemany(
                "INSERT OR REPLACE INTO params(run_id, key, value) VALUES (?, ?, ?)",
                [
                    (run_id, k, json.dumps(v) if not isinstance(v, str) else v)
                    for k, v in params.items()
                ],
            )

    def log_metrics(self, run_id: str, values: list[MetricValue]) -> None:
        ts = now_iso()
        with self.connect() as con:
            for m in values:
                con.execute(
                    "INSERT OR REPLACE INTO metrics(run_id, key, split, grp, step, value, ts)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (run_id, m.key, m.split, m.group, m.step, m.value, ts),
                )
                con.execute(
                    "INSERT INTO latest_metrics(run_id, key, split, grp, step, value) VALUES (?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT(run_id, key, split, grp) DO UPDATE SET value = excluded.value, step = excluded.step"
                    " WHERE excluded.step >= latest_metrics.step",
                    (run_id, m.key, m.split, m.group, m.step, m.value),
                )

    def set_tag(self, run_id: str, key: str, value: str) -> None:
        with self.connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO tags(run_id, key, value) VALUES (?, ?, ?)",
                (run_id, key, value),
            )

    def system_run(self, experiment: str = "hub") -> str:
        """Return the synthetic run that anchors artifacts no training run owns.

        ``artifacts.run_id`` is NOT NULL and references ``runs``, so a hub push
        needs a run row. One stable row per experiment keeps the lineage visible
        without inventing a folder under ``runs/``.
        """
        run_id = f"{experiment}-system"
        with self.connect() as con:
            row = con.execute("SELECT id FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                con.execute(
                    "INSERT INTO runs(id, name, experiment, kind, status, started_at, notes)"
                    " VALUES (?, ?, ?, 'inference', 'finished', ?, ?)",
                    (
                        run_id,
                        "hub artifacts",
                        experiment,
                        now_iso(),
                        "synthetic anchor for artifacts that no training run owns",
                    ),
                )
        return run_id

    def add_artifact(
        self, run_id: str, kind: str, path: str, sha256: str | None
    ) -> None:
        with self.connect() as con:
            con.execute(
                "INSERT INTO artifacts(run_id, kind, path, sha256, created_at) VALUES (?, ?, ?, ?, ?)",
                (run_id, kind, path, sha256, now_iso()),
            )

    def add_checkpoint(
        self,
        run_id: str,
        path: str,
        step: int | None,
        monitor: str | None,
        score: float | None,
        sha256: str | None,
    ) -> int:
        with self.connect() as con:
            cur = con.execute(
                "INSERT INTO checkpoints(run_id, path, step, monitor, score, sha256, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, path, step, monitor, score, sha256, now_iso()),
            )
            return int(cur.lastrowid)

    def set_alias(self, name: str, checkpoint_id: int) -> None:
        with self.connect() as con:
            con.execute(
                "INSERT INTO aliases(name, checkpoint_id, updated_at) VALUES (?, ?, ?)"
                " ON CONFLICT(name) DO UPDATE SET checkpoint_id = excluded.checkpoint_id, updated_at = excluded.updated_at",
                (name, checkpoint_id, now_iso()),
            )

    def resolve_checkpoint(self, ref: str) -> Checkpoint:
        """An alias (``best``, ``prod``, ``<experiment>:best``), a numeric id, a run id or a path."""
        with self.connect() as con:
            row = con.execute(
                "SELECT c.* FROM aliases a JOIN checkpoints c ON c.id = a.checkpoint_id WHERE a.name = ?",
                (ref,),
            ).fetchone()
            if row is None and ref.isdigit():
                row = con.execute(
                    "SELECT * FROM checkpoints WHERE id = ?", (int(ref),)
                ).fetchone()
            if row is None:
                row = con.execute(
                    "SELECT * FROM checkpoints WHERE run_id LIKE ? ORDER BY id DESC LIMIT 1",
                    (ref + "%",),
                ).fetchone()
            if row is None:
                row = con.execute(
                    "SELECT * FROM checkpoints WHERE path = ? OR path LIKE ?",
                    (ref, "%" + ref.rstrip("/")),
                ).fetchone()
        if row is None:
            raise KeyError(f"no checkpoint {ref!r}; run `kalibrium ckpt list`")
        return self._checkpoint(row)

    def checkpoint_by_path(self, path: str) -> Checkpoint | None:
        """Return the checkpoint registered for a folder path, if any."""
        with self.connect() as con:
            row = con.execute(
                "SELECT * FROM checkpoints WHERE path = ?", (path,)
            ).fetchone()
        return None if row is None else self._checkpoint(row)

    def list_checkpoints(self, experiment: str | None = None) -> list[Checkpoint]:
        query = "SELECT c.* FROM checkpoints c JOIN runs r ON r.id = c.run_id"
        params: tuple[Any, ...] = ()
        if experiment:
            query += " WHERE r.experiment = ?"
            params = (experiment,)
        with self.connect() as con:
            rows = con.execute(query + " ORDER BY c.id", params).fetchall()
        return [self._checkpoint(r) for r in rows]

    def checkpoint_rows(self, experiment: str | None = None) -> list[dict[str, Any]]:
        """Checkpoint rows joined with their run, for the CLI tables."""
        query = (
            "SELECT c.id, c.run_id, c.path, c.step, c.monitor, c.score, c.created_at,"
            " r.experiment, r.name AS run_name,"
            " (SELECT group_concat(a.name, ',') FROM aliases a WHERE a.checkpoint_id = c.id) AS aliases"
            " FROM checkpoints c JOIN runs r ON r.id = c.run_id"
        )
        params: list[Any] = []
        if experiment:
            query += " WHERE r.experiment = ?"
            params.append(experiment)
        with self.connect() as con:
            return [
                dict(row)
                for row in con.execute(query + " ORDER BY c.id", params).fetchall()
            ]

    def list_aliases(self) -> list[dict[str, Any]]:
        """Alias names with the checkpoint and run they point at."""
        with self.connect() as con:
            rows = con.execute(
                "SELECT a.name, a.checkpoint_id, a.updated_at, c.run_id, c.path, c.score"
                " FROM aliases a JOIN checkpoints c ON c.id = a.checkpoint_id ORDER BY a.name"
            ).fetchall()
        return [dict(row) for row in rows]

    def counts(self) -> dict[str, int]:
        """Return the size of every table the ``status`` command reports."""
        tables = (
            "datasets",
            "dataset_versions",
            "configs",
            "runs",
            "checkpoints",
            "aliases",
            "metrics",
            "artifacts",
        )
        with self.connect() as con:
            return {
                table: int(con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                for table in tables
            }

    def list_runs(
        self, experiment: str | None = None, kind: str | None = None, limit: int = 25
    ) -> list[dict]:
        query = (
            "SELECT r.id, r.name, r.experiment, r.kind, r.status, r.started_at, r.ended_at,"
            " (SELECT name || '@v' || version FROM configs c WHERE c.id = r.config_id) AS config,"
            " (SELECT group_concat(rd.role || '=' || d.name || '@v' || v.version, ' ') FROM run_datasets rd"
            "   JOIN dataset_versions v ON v.id = rd.dataset_version_id JOIN datasets d ON d.id = v.dataset_id"
            "   WHERE rd.run_id = r.id) AS datasets,"
            " (SELECT COUNT(*) FROM checkpoints c WHERE c.run_id = r.id) AS checkpoints"
            " FROM runs r WHERE 1 = 1"
        )
        params: list[Any] = []
        if experiment:
            query += " AND r.experiment = ?"
            params.append(experiment)
        if kind:
            query += " AND r.kind = ?"
            params.append(kind)
        query += " ORDER BY r.started_at DESC LIMIT ?"
        params.append(limit)
        with self.connect() as con:
            return [dict(r) for r in con.execute(query, params).fetchall()]

    def run_exists(self, run_id: str) -> bool:
        """Return whether a run id exists exactly (no prefix matching)."""
        with self.connect() as con:
            return (
                con.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone()
                is not None
            )

    def resolve_run_id(self, ref: str) -> str:
        with self.connect() as con:
            rows = con.execute(
                "SELECT id FROM runs WHERE id LIKE ? OR name = ?", (ref + "%", ref)
            ).fetchall()
        if not rows:
            raise KeyError(f"no run {ref!r}; run `kalibrium run list`")
        if len(rows) > 1:
            raise KeyError(f"ambiguous run ref {ref!r}: {[r['id'] for r in rows][:5]}")
        return rows[0]["id"]

    def get_run(self, ref: str) -> Run:
        run_id = self.resolve_run_id(ref)
        with self.connect() as con:
            r = con.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            ds_rows = con.execute(
                "SELECT role, dataset_version_id FROM run_datasets WHERE run_id = ?",
                (run_id,),
            )
            ds = {row["role"]: row["dataset_version_id"] for row in ds_rows}
            params = {
                row["key"]: row["value"]
                for row in con.execute(
                    "SELECT key, value FROM params WHERE run_id = ?", (run_id,)
                )
            }
            metrics = [
                MetricValue(
                    key=m["key"],
                    value=m["value"],
                    split=m["split"],
                    group=m["grp"],
                    step=m["step"],
                )
                for m in con.execute(
                    "SELECT * FROM latest_metrics WHERE run_id = ? ORDER BY key, split, grp",
                    (run_id,),
                )
            ]
            tags = {
                t["key"]: t["value"]
                for t in con.execute(
                    "SELECT key, value FROM tags WHERE run_id = ?", (run_id,)
                )
            }
            ckpt_rows = con.execute(
                "SELECT * FROM checkpoints WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
        return Run(
            id=r["id"],
            name=r["name"],
            experiment=r["experiment"],
            kind=r["kind"],
            status=r["status"],
            started_at=r["started_at"],
            ended_at=r["ended_at"],
            config=self.get_config(r["config_id"]) if r["config_id"] else None,
            parent_checkpoint_id=r["parent_checkpoint_id"],
            datasets={
                role: self.get_dataset_version_by_id(vid) for role, vid in ds.items()
            },
            params=params,
            metrics=metrics,
            checkpoints=[self._checkpoint(c) for c in ckpt_rows],
            tags=tags,
            git_sha=r["git_sha"],
            git_dirty=None if r["git_dirty"] is None else bool(r["git_dirty"]),
            argv=r["argv"],
            host=r["host"],
            seed=r["seed"],
            run_dir=r["run_dir"],
            notes=r["notes"],
        )

    def metric_table(
        self, keys: list[str] | None, split: str | None, experiment: str | None
    ) -> list[dict]:
        query = (
            "SELECT r.id AS run_id, r.name, r.experiment, r.kind, m.key, m.split, m.grp, m.value"
            " FROM latest_metrics m JOIN runs r ON r.id = m.run_id WHERE 1 = 1"
        )
        params: list[Any] = []
        if keys:
            query += f" AND m.key IN ({','.join('?' * len(keys))})"
            params.extend(keys)
        if split is not None:
            query += " AND m.split = ?"
            params.append(split)
        if experiment:
            query += " AND r.experiment = ?"
            params.append(experiment)
        with self.connect() as con:
            return [
                dict(r)
                for r in con.execute(
                    query + " ORDER BY r.started_at, m.key, m.grp", params
                )
            ]

    def metric_history(self, run_id: str, key: str, split: str = "") -> list[dict]:
        with self.connect() as con:
            return [
                dict(r)
                for r in con.execute(
                    "SELECT step, value FROM metrics WHERE run_id = ? AND key = ? AND split = ? AND grp = ''"
                    " ORDER BY step",
                    (run_id, key, split),
                )
            ]

    def all_metrics(self, run_id: str) -> list[dict[str, Any]]:
        """Every logged metric value of a run, including the full step history."""
        with self.connect() as con:
            return [
                dict(row)
                for row in con.execute(
                    "SELECT key, split, grp, step, value FROM metrics WHERE run_id = ?"
                    " ORDER BY key, split, grp, step",
                    (run_id,),
                )
            ]

    def artifact_rows(self, run_id: str) -> list[dict[str, Any]]:
        """Artifacts registered against a run, oldest first."""
        with self.connect() as con:
            return [
                dict(row)
                for row in con.execute(
                    "SELECT kind, path, sha256 FROM artifacts WHERE run_id = ? ORDER BY id",
                    (run_id,),
                )
            ]

    # -- layout migration ---------------------------------------------------
    def migration_runs(self) -> list[dict[str, Any]]:
        """Every run with the folder it currently points at."""
        with self.connect() as con:
            return [
                dict(row)
                for row in con.execute(
                    "SELECT id, experiment, run_dir FROM runs ORDER BY started_at"
                )
            ]

    def update_run_dir(self, run_id: str, run_dir: str) -> None:
        """Repoint a run at its new folder after a layout migration."""
        with self.connect() as con:
            con.execute("UPDATE runs SET run_dir = ? WHERE id = ?", (run_dir, run_id))

    def update_checkpoint_path(self, checkpoint_id: int, path: str) -> None:
        """Repoint a checkpoint at its new folder after a layout migration."""
        with self.connect() as con:
            con.execute(
                "UPDATE checkpoints SET path = ? WHERE id = ?", (path, checkpoint_id)
            )

    def rewrite_artifact_paths(self, old_prefix: str, new_prefix: str) -> int:
        """Rewrite every artifact path that starts with ``old_prefix``."""
        with self.connect() as con:
            rows = [
                dict(row)
                for row in con.execute(
                    "SELECT id, path FROM artifacts WHERE path LIKE ?",
                    (f"{old_prefix}%",),
                ).fetchall()
            ]
            for row in rows:
                replacement = f"{new_prefix}{row['path'][len(old_prefix) :]}"
                con.execute(
                    "UPDATE artifacts SET path = ? WHERE id = ?",
                    (replacement, row["id"]),
                )
            return len(rows)

    # -- row mappers --------------------------------------------------------
    @staticmethod
    def _dataset(row: sqlite3.Row) -> Dataset:
        return Dataset(
            id=row["id"],
            name=row["name"],
            key_columns=json.loads(row["key_columns"] or "[]"),
            target_column=row["target_column"],
            date_column=row["date_column"],
            description=row["description"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _dataset_version(row: sqlite3.Row) -> DatasetVersion:
        return DatasetVersion(
            id=row["id"],
            dataset_name=row["dataset_name"],
            version=row["version"],
            digest=row["digest"],
            file_sha256=row["file_sha256"],
            n_rows=row["n_rows"],
            n_cols=row["n_cols"],
            columns=[ColumnSchema(**c) for c in json.loads(row["schema_json"])],
            profile=json.loads(row["profile_json"] or "{}"),
            path=row["path"],
            source_path=row["source_path"],
            parent_id=row["parent_id"],
            message=row["message"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _config(row: sqlite3.Row) -> ConfigVersion:
        return ConfigVersion(
            id=row["id"],
            name=row["name"],
            version=row["version"],
            sha256=row["sha256"],
            yaml_text=row["yaml"],
            source_path=row["source_path"],
            message=row["message"],
            created_at=row["created_at"],
        )

    def _checkpoint(self, row: sqlite3.Row) -> Checkpoint:
        with self.connect() as con:
            aliases = [
                a["name"]
                for a in con.execute(
                    "SELECT name FROM aliases WHERE checkpoint_id = ?", (row["id"],)
                )
            ]
        return Checkpoint(
            id=row["id"],
            run_id=row["run_id"],
            path=row["path"],
            step=row["step"],
            monitor=row["monitor"],
            score=row["score"],
            sha256=row["sha256"],
            aliases=aliases,
            created_at=row["created_at"],
        )
