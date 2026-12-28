"""Run tracking: runs, metrics, artifacts and checkpoints in a project store.

A run is a context manager. It records the resolved config, dataset versions,
git state, argv and host at start, then writes a human-readable ``run.yaml`` and
``metrics.json`` inside ``experiments/<experiment>/results/``.
``save_checkpoint`` copies model files into an immutable folder under
``experiments/<experiment>/checkpoints/`` and maintains the
``<experiment>:last`` / ``<experiment>:best`` aliases plus relative symlinks in
the same folder.  An experiment owns several runs and several checkpoints; no
artefact is written to a project-wide ``runs/`` or ``checkpoints/`` folder.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from kalibrium import configs, layout
from kalibrium.hashing import file_sha256
from kalibrium.ontology import (
    Checkpoint,
    ConfigVersion,
    DatasetVersion,
    MetricValue,
    Result,
    RunKind,
    RunStatus,
)
from kalibrium.store import Store, find_root, now_iso

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import TracebackType

_STAMP_FORMAT = "%Y%m%d-%H%M%S"
_METADATA_NAMES = {"config.yaml", "run.yaml", "metrics.json"}


def _stamp() -> str:
    """Return the UTC timestamp used in run and checkpoint folder names."""
    return datetime.now(tz=UTC).strftime(_STAMP_FORMAT)


def _safe_name(value: str) -> str:
    """Make an experiment name safe for a file or folder name."""
    return layout.safe_name(value)


def _jsonable(value: Any) -> Any:
    """Convert values recursively to JSON/YAML-friendly Python objects."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return str(value)


def _param_text(value: Any) -> str:
    """Render a parameter as the text stored in SQLite."""
    return (
        value
        if isinstance(value, str)
        else json.dumps(_jsonable(value), sort_keys=True)
    )


def _read_yaml_dict(path: Path) -> dict[str, Any]:
    """Read a metadata YAML file, returning ``{}`` when absent or invalid."""
    if not path.exists():
        return {}
    try:
        return configs.loads_yaml(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _git_output(root: Path, *args: str) -> str | None:
    """Run a read-only git command in the project; ``None`` on any failure."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout if completed.returncode == 0 else None


def _git_state(root: Path) -> tuple[str | None, bool | None]:
    """Return ``(HEAD sha, dirty)`` or ``(None, None)`` outside a git repo."""
    sha = _git_output(root, "rev-parse", "HEAD")
    if sha is None:
        return None, None
    status = _git_output(root, "status", "--porcelain")
    return sha.strip(), bool(status and status.strip())


def _tree_sha256(directory: Path) -> str:
    """Hash the relative path and bytes of every file in a folder."""
    digest = hashlib.sha256()
    for path in sorted(item for item in directory.rglob("*") if item.is_file()):
        relative = path.relative_to(directory).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


class RunHandle:
    """Live handle on a run started by :class:`Tracker`."""

    def __init__(
        self,
        tracker: Tracker,
        run_id: str,
        directory: Path,
        name: str,
        experiment: str,
        kind: str,
        config: ConfigVersion | None,
        dataset_versions: dict[str, DatasetVersion],
        params: dict[str, str],
        seed: int | None,
        started_at: str,
        git_sha: str | None,
        git_dirty: bool | None,
        argv: str,
        host: str,
    ) -> None:
        self.store = tracker.store
        self.root = tracker.root
        self.id = run_id
        self.dir = directory
        self.name = name
        self.experiment = experiment
        self.kind = kind
        self.config = config
        self.dataset_versions = dataset_versions
        self.params = dict(params)
        self.seed = seed
        self.started_at = started_at
        self.ended_at: str | None = None
        self.git_sha = git_sha
        self.git_dirty = git_dirty
        self.argv = argv
        self.host = host
        self.tags: dict[str, str] = {}
        self.evaluated_splits: set[str] = set()
        self._toon_reports: dict[str, Any] = {}
        self._status = RunStatus.RUNNING.value
        self._finished = False

    # -- context manager ---------------------------------------------------
    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        if not self._finished:
            self.finish("failed" if exc_type is not None else "finished")
        return False

    # -- metadata ----------------------------------------------------------
    def _dataset_payload(self) -> dict[str, dict[str, Any]]:
        return {
            role: {"ref": version.ref, "digest": version.digest, "path": version.path}
            for role, version in self.dataset_versions.items()
        }

    def _run_payload(self) -> dict[str, Any]:
        return {
            "run_id": self.id,
            "name": self.name,
            "experiment": self.experiment,
            "kind": self.kind,
            "status": self._status,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "seed": self.seed,
            "git_sha": self.git_sha,
            "git_dirty": self.git_dirty,
            "argv": self.argv,
            "host": self.host,
            "config": None
            if self.config is None
            else {"ref": self.config.ref, "sha256": self.config.sha256},
            "datasets": self._dataset_payload(),
            "params": self.params,
            "tags": self.tags,
        }

    def _write_metadata(self, directory: Path, overwrite: bool = True) -> None:
        """Write ``run.yaml`` and ``config.yaml`` into a run or checkpoint folder."""
        run_file = directory / "run.yaml"
        config_file = directory / "config.yaml"
        if overwrite or not run_file.exists():
            run_file.write_text(
                configs.dump_yaml(self._run_payload()), encoding="utf-8"
            )
        if self.config is not None:
            if overwrite or not config_file.exists():
                config_file.write_text(self.config.yaml_text, encoding="utf-8")
        elif not config_file.exists():
            config_file.write_text(
                "# no config recorded for this run\n{}\n", encoding="utf-8"
            )

    def _metrics_payload(
        self,
        step: int | None = None,
        monitor: str | None = None,
        score: float | None = None,
    ) -> dict[str, Any]:
        run = self.store.get_run(self.id)
        metrics: dict[str, dict[str, Any]] = {}
        for metric in run.metrics:
            label = metric.key
            if metric.split:
                label = f"{metric.split}/{label}"
            if metric.group:
                label = f"{label}@{metric.group}"
            metrics[label] = {
                "value": metric.value,
                "step": metric.step,
                "split": metric.split,
                "group": metric.group,
            }
        return {
            "run_id": self.id,
            "updated_at": now_iso(),
            "step": step,
            "monitor": monitor,
            "score": score,
            "metrics": metrics,
        }

    def _write_metrics_json(
        self, directory: Path, overwrite: bool = True, **checkpoint: Any
    ) -> None:
        target = directory / "metrics.json"
        if not overwrite and target.exists():
            return
        payload = self._metrics_payload(
            step=checkpoint.get("step"),
            monitor=checkpoint.get("monitor"),
            score=checkpoint.get("score"),
        )
        target.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    # -- logging -----------------------------------------------------------
    def log_params(self, params: dict[str, Any]) -> None:
        """Merge parameters into the run."""
        text = {str(key): _param_text(value) for key, value in params.items()}
        if text:
            self.store.log_params(self.id, text)
            self.params.update(text)

    def log_metric(
        self, key: str, value: Any, step: int = 0, split: str = "", group: str = ""
    ) -> None:
        """Log one metric value at one step."""
        self.log_metrics({key: value}, step=step, split=split, group=group)

    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int = 0,
        split: str = "",
        group: str = "",
    ) -> None:
        """Log several metrics at the same step, split and group."""
        values = [
            MetricValue(
                key=str(key),
                value=None if value is None else float(value),
                split=split,
                group=group,
                step=int(step),
            )
            for key, value in metrics.items()
        ]
        if values:
            self.store.log_metrics(self.id, values)

    def log_evaluation(
        self,
        split: str,
        y_true: Any,
        y_pred: Any,
        *,
        proba: Any = None,
        classes: Sequence[Any] | None = None,
        proba_classes: Sequence[Any] | None = None,
        group: Sequence[Any] | None = None,
        task: str = "classification",
        n_bins: int = 15,
        figures: bool = True,
        rows: Any = None,
        carry_columns: Sequence[str] | None = None,
        abstain_label: str = "ND",
    ) -> dict[str, Any]:
        """Score one split, write its folder and its figures.

        ``train`` and ``test`` never share a folder: the metrics, the confusion
        matrices and the reliability curve of the split land in
        ``results/<run>/<split>/`` and ``graphs/<split>/``.  The test split is
        the generalisation story the study reports; it is evaluated on the test
        rows only, never on the training rows.
        """
        from kalibrium import evaluation

        summary = evaluation.evaluate_split(
            self.dir / split,
            split=split,
            y_true=y_true,
            y_pred=y_pred,
            proba=proba,
            classes=classes,
            proba_classes=proba_classes,
            group=group,
            task=task,
            n_bins=n_bins,
            rows=rows,
            carry_columns=carry_columns,
            abstain_label=abstain_label,
        )
        values = [
            MetricValue(key=str(key), value=float(value), split=split)
            for key, value in summary["metrics"].items()
            if isinstance(value, (int, float))
        ]
        if values:
            self.store.log_metrics(self.id, values)
        self.evaluated_splits.add(split)
        report = summary.get("toon")
        if report is not None:
            from kalibrium import evaluation

            self._toon_reports[split] = report
            toon_dir = self.dir / "toon"
            toon_dir.mkdir(parents=True, exist_ok=True)
            (toon_dir / f"{split}.toon").write_text(
                evaluation.toon_text(report), encoding="utf-8"
            )
        if figures and task == "classification":
            try:
                summary["figures"] = self._evaluation_figures(
                    split, y_true, y_pred, classes
                )
            except ImportError:
                summary["figures"] = []
        return summary

    def _evaluation_figures(
        self,
        split: str,
        y_true: Any,
        y_pred: Any,
        classes: Sequence[Any] | None,
    ) -> list[str]:
        """Render the confusion pair and the reliability curve of one split."""
        import matplotlib.pyplot as plt
        from kalibrium import metrics as metric_ops
        from kalibrium import plots

        labels = [str(value) for value in (classes or sorted({*y_true, *y_pred}))]
        target = layout.graphs_dir(self.root, self.experiment) / split
        target.mkdir(parents=True, exist_ok=True)
        written: list[str] = []
        matrix = metric_ops.confusion(list(y_true), list(y_pred), labels=labels)
        figure = plots.plot_confusion_pair(matrix, labels)
        path = plots.save_figure(figure, target / "confusion_pair.png")
        plt.close(figure)
        written.append(str(path))
        curve_path = self.dir / split / "reliability.csv"
        if curve_path.exists():
            import polars as pl

            curve = pl.read_csv(curve_path)
            figure = plots.plot_reliability_diagram(curve)
            path = plots.save_figure(figure, target / "reliability.png")
            plt.close(figure)
            written.append(str(path))
        for path in written:
            self.store.add_artifact(
                self.id, "figure", self.store.rel(path), file_sha256(Path(path))
            )
        return written

    def log_result(self, result: Result) -> None:
        """Log an evaluation result: metrics, per-group metrics, calibration and conformal blocks."""
        if result.run_id != self.id:
            raise ValueError(
                f"result belongs to run {result.run_id!r}, not {self.id!r}"
            )
        values: list[MetricValue] = []
        for key, value in result.metrics.items():
            values.append(MetricValue(key=key, value=value, split=result.split))
        for group, block in result.by_group.items():
            for key, value in block.items():
                values.append(
                    MetricValue(key=key, value=value, split=result.split, group=group)
                )
        for prefix, block in (
            ("calibration", result.calibration),
            ("conformal", result.conformal),
        ):
            for key, value in block.items():
                values.append(
                    MetricValue(key=f"{prefix}.{key}", value=value, split=result.split)
                )
        if values:
            self.store.log_metrics(self.id, values)

    def log_artifact(self, path: str | Path, kind: str = "figure") -> Path:
        """Copy an artifact into the run folder and register it; return the stored path."""
        source = Path(path).resolve()
        if not source.exists():
            raise FileNotFoundError(f"artifact not found: {source}")
        if source.is_dir():
            raise IsADirectoryError(
                f"artifact must be a file, got a directory: {source}"
            )
        inside = source == self.dir or self.dir in source.parents
        if inside:
            target = source
        else:
            target = self.dir / source.name
            if target.exists():
                target = (
                    self.dir / f"{source.stem}_{uuid.uuid4().hex[:6]}{source.suffix}"
                )
            shutil.copy2(source, target)
        self.store.add_artifact(
            self.id, kind, self.store.rel(target), file_sha256(target)
        )
        return target

    def set_tag(self, key: str, value: str) -> None:
        """Set a run tag."""
        self.store.set_tag(self.id, str(key), str(value))
        self.tags[str(key)] = str(value)

    # -- checkpoints -------------------------------------------------------
    def save_checkpoint(
        self,
        files: dict[str, Path] | Path,
        step: int | None = None,
        monitor: str | None = None,
        score: float | None = None,
        mode: str = "max",
        extra: dict[str, Any] | None = None,
    ) -> Checkpoint:
        """Copy model files into a new checkpoint folder and register it.

        Args:
            files: One path, or a mapping of destination name to source path.
            step: Training step or epoch.
            monitor: Metric name compared for the ``best`` alias.
            score: Value of ``monitor``; required for best tracking.
            mode: ``"max"`` or ``"min"``.
            extra: Additional metadata stored in ``run.yaml``.

        Returns:
            The registered checkpoint.
        """
        if mode not in {"max", "min"}:
            raise ValueError(f"mode must be 'max' or 'min', got {mode!r}")
        suffix = f"_s{step}" if step is not None else ""
        folder = f"{_stamp()}_{self.id[:6]}{suffix}"
        directory = _unique_directory(
            layout.checkpoints_dir(self.root, self.experiment), folder
        )
        try:
            self._populate_checkpoint(
                directory, files, step, monitor, score, mode, extra
            )
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise

        checkpoint_id = self.store.add_checkpoint(
            self.id,
            self.store.rel(directory),
            step,
            monitor,
            score,
            _tree_sha256(directory),
        )
        self.store.set_alias(f"{self.experiment}:last", checkpoint_id)
        self._update_link("last", directory)
        if self._is_best(score, monitor, mode):
            self.store.set_alias(f"{self.experiment}:best", checkpoint_id)
            self._update_link("best", directory)
        return self.store.resolve_checkpoint(str(checkpoint_id))

    def _populate_checkpoint(
        self,
        directory: Path,
        files: dict[str, Path] | Path,
        step: int | None,
        monitor: str | None,
        score: float | None,
        mode: str,
        extra: dict[str, Any] | None,
    ) -> None:
        """Copy model files and write the three metadata files."""
        for name, source in _checkpoint_files(files).items():
            if name in _METADATA_NAMES:
                raise ValueError(
                    f"checkpoint file name {name!r} collides with kalibrium metadata"
                )
            destination = directory / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, destination)
            else:
                shutil.copy2(source, destination)

        self._write_metadata(directory)
        self._write_metrics_json(directory, step=step, monitor=monitor, score=score)
        run_payload = _read_yaml_dict(directory / "run.yaml")
        run_payload["checkpoint"] = {
            "step": step,
            "monitor": monitor,
            "score": score,
            "mode": mode,
            "extra": _jsonable(extra or {}),
        }
        (directory / "run.yaml").write_text(
            configs.dump_yaml(run_payload), encoding="utf-8"
        )

    def _is_best(self, score: float | None, monitor: str | None, mode: str) -> bool:
        """Return whether ``score`` beats the current best of the experiment."""
        if score is None:
            return False
        try:
            current = self.store.resolve_checkpoint(f"{self.experiment}:best")
        except KeyError:
            return True
        if current.score is None:
            return True
        if monitor != current.monitor:
            # Two different monitors are not comparable; never let a run with a
            # different monitor name steal the experiment's best alias.
            return False
        return score > current.score if mode == "max" else score < current.score

    def _update_link(self, name: str, target: Path) -> None:
        """Point ``experiments/<experiment>/checkpoints/<name>`` at ``target``."""
        link = layout.checkpoints_dir(self.root, self.experiment) / name
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.is_dir():
            shutil.rmtree(link)
        try:
            link.symlink_to(
                os.path.relpath(target, link.parent), target_is_directory=True
            )
        except OSError:
            shutil.copytree(target, link)

    # -- lifecycle ---------------------------------------------------------
    def finish(self, status: str = "finished") -> None:
        """Close the run with a terminal status and write its summary files."""
        value = RunStatus(status).value
        if self._finished:
            if value == self._status:
                return
            raise RuntimeError(f"run {self.id} is already closed as {self._status}")
        if value == RunStatus.FINISHED.value and "test" not in self.evaluated_splits:
            # Do not fail a training run that only fits: mark the gap so the
            # study cannot claim test numbers it never computed.
            self.set_tag("evaluation_gap", "no test split evaluated")
        self._status = value
        self.ended_at = now_iso()
        self.store.set_run_status(self.id, value)
        self._write_metadata(self.dir)
        self._write_metrics_json(self.dir)
        self._write_toon_report()
        self._finished = True

    def _write_toon_report(self) -> None:
        """Write ``toon/run.toon``: the whole run in one agent-readable file."""
        from kalibrium import evaluation

        payload = {
            "run": self._run_payload(),
            "splits": dict(self._toon_reports),
        }
        toon_dir = self.dir / "toon"
        toon_dir.mkdir(parents=True, exist_ok=True)
        (toon_dir / "run.toon").write_text(
            evaluation.toon_text(payload), encoding="utf-8"
        )


def _unique_directory(parent: Path, stem: str) -> Path:
    """Create ``parent/stem`` or the first free ``stem_N``; never reuse a folder."""
    counter = 1
    while True:
        name = stem if counter == 1 else f"{stem}_{counter}"
        candidate = parent / name
        try:
            candidate.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            counter += 1
            continue
        return candidate


def _checkpoint_files(files: dict[str, Path] | Path) -> dict[str, Path]:
    """Normalise the ``files`` argument of ``save_checkpoint`` to name -> path."""
    if isinstance(files, (str, Path)):
        source = Path(files)
        return {source.name: source}
    normalised: dict[str, Path] = {}
    for name, source in files.items():
        path = Path(source)
        normalised[str(name) or path.name] = path
    return normalised


class Tracker:
    """Entry point for recording runs and checkpoints in a project."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = find_root(root)
        self.store = Store(self.root)

    def start_run(
        self,
        name: str,
        experiment: str,
        kind: str = "train",
        config: str | Path | dict[str, Any] | ConfigVersion | None = None,
        datasets: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        seed: int | None = None,
        parent_checkpoint: str | None = None,
        notes: str | None = None,
    ) -> RunHandle:
        """Open a new run and return its live handle.

        Args:
            name: Human run name.
            experiment: Experiment group; used by aliases and symlinks.
            kind: ``train``, ``evaluate``, ``benchmark`` or ``inference``.
            config: YAML path, mapping, config ref or existing version.
            datasets: Role -> dataset reference mapping.
            params: Arbitrary run parameters.
            seed: Random seed.
            parent_checkpoint: Checkpoint evaluated by an evaluate run.
            notes: Free-text note.

        Returns:
            The open :class:`RunHandle`.
        """
        if not experiment.strip():
            raise ValueError("experiment must not be empty")
        kind_value = RunKind(kind).value
        config_version = (
            configs.resolve_config(self.store, config, name=_safe_name(experiment))
            if config is not None
            else None
        )
        dataset_versions = {
            role: self.store.resolve_dataset_ref(str(ref))
            for role, ref in (datasets or {}).items()
        }
        parent_id = None
        if parent_checkpoint is not None:
            parent_id = self.store.resolve_checkpoint(str(parent_checkpoint)).id

        run_id = uuid.uuid4().hex
        started_at = now_iso()
        directory = _unique_directory(
            layout.results_dir(self.root, experiment),
            f"{_stamp()}_{run_id[:6]}",
        )
        git_sha, git_dirty = _git_state(self.root)
        param_text = {
            str(key): _param_text(value) for key, value in (params or {}).items()
        }

        self.store.insert_run(
            {
                "id": run_id,
                "name": name,
                "experiment": experiment,
                "kind": kind_value,
                "started_at": started_at,
                "config_id": config_version.id if config_version else None,
                "parent_checkpoint_id": parent_id,
                "git_sha": git_sha,
                "git_dirty": git_dirty,
                "argv": " ".join(sys.argv),
                "host": socket.gethostname(),
                "seed": seed,
                "run_dir": self.store.rel(directory),
                "notes": notes,
            }
        )
        for role, version in dataset_versions.items():
            self.store.link_dataset(run_id, role, version.id)
        if param_text:
            self.store.log_params(run_id, param_text)

        handle = RunHandle(
            tracker=self,
            run_id=run_id,
            directory=directory,
            name=name,
            experiment=experiment,
            kind=kind_value,
            config=config_version,
            dataset_versions=dataset_versions,
            params=param_text,
            seed=seed,
            started_at=started_at,
            git_sha=git_sha,
            git_dirty=git_dirty,
            argv=" ".join(sys.argv),
            host=socket.gethostname(),
        )
        handle._write_metadata(directory)
        return handle

    def import_checkpoint(
        self,
        path: str | Path,
        experiment: str,
        alias: str | None = None,
        config_path: str | Path | None = None,
        notes: str | None = None,
    ) -> Checkpoint:
        """Register an existing legacy checkpoint folder as a finished run.

        Missing ``config.yaml``, ``run.yaml`` and ``metrics.json`` metadata files
        are created in the folder; existing files are never overwritten.

        Args:
            path: Legacy checkpoint folder.
            experiment: Experiment group to attach it to.
            alias: Optional alias to point at the imported checkpoint.
            config_path: Config used by the legacy run; defaults to the folder's
                ``config.yaml``.
            notes: Free-text note.

        Returns:
            The registered checkpoint.
        """
        folder = Path(path)
        if not folder.is_absolute() and not folder.exists():
            folder = self.root / folder
        folder = folder.resolve()
        if not folder.is_dir():
            raise FileNotFoundError(f"legacy checkpoint folder not found: {folder}")
        existing = self.store.checkpoint_by_path(self.store.rel(folder))
        if existing is not None:
            # Re-importing the same folder is a no-op, not a new failed run.
            return existing

        config_source = (
            Path(config_path) if config_path is not None else folder / "config.yaml"
        )
        if not config_source.is_absolute() and not config_source.exists():
            config_source = self.root / config_source
        config = config_source if config_source.exists() else None
        legacy = _read_yaml_dict(folder / "run.yaml")
        legacy_params = (
            legacy.get("params") if isinstance(legacy.get("params"), dict) else {}
        )

        run = self.start_run(
            name=folder.name,
            experiment=experiment,
            kind="train",
            config=config,
            params=legacy_params,
            notes=notes or f"imported legacy checkpoint {self.store.rel(folder)}",
        )
        try:
            run._write_metadata(folder, overwrite=False)
            run._write_metrics_json(folder, overwrite=False)
            step, monitor, score = _read_checkpoint_meta(folder / "metrics.json")
            checkpoint_id = self.store.add_checkpoint(
                run.id,
                self.store.rel(folder),
                step,
                monitor,
                score,
                _tree_sha256(folder),
            )
            if alias:
                self.store.set_alias(alias, checkpoint_id)
                run.set_tag("import_alias", alias)
            run.set_tag("imported_from", self.store.rel(folder))
            checkpoint = self.store.resolve_checkpoint(str(checkpoint_id))
        except Exception:
            run.finish("failed")
            raise
        run.finish("finished")
        return checkpoint


def _read_checkpoint_meta(path: Path) -> tuple[int | None, str | None, float | None]:
    """Read step, monitor and score from a checkpoint ``metrics.json``."""
    if not path.exists():
        return None, None, None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None, None
    if not isinstance(payload, dict):
        return None, None, None
    step = payload.get("step")
    score = payload.get("score")
    monitor = payload.get("monitor")
    return (
        int(step) if isinstance(step, (int, float)) else None,
        str(monitor) if isinstance(monitor, str) else None,
        float(score) if isinstance(score, (int, float)) else None,
    )
