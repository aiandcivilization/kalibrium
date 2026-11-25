"""Canonical experiment-centric project layout.

Every artefact of an experiment lives in one folder::

    experiments/<experiment>/
      config.yaml               # the config this experiment runs
      README.md                 # what it tests + what sets it apart
      results/<run>/            # one folder per run: config.yaml, run.yaml, metrics.json
      checkpoints/<ckpt>/       # one folder per checkpoint (several per experiment)
      graphs/                   # every figure of this experiment
      exports/                  # portable run bundles

An experiment is *one method being tested* ("CatBoost with ordinal weights"),
not a project and not a single training run: it owns several runs and several
checkpoints.  Nothing is written to a project-wide ``runs/``, ``checkpoints/``
or ``reports/figures`` folder any more.
"""

from __future__ import annotations

import re
from pathlib import Path

EXPERIMENTS_DIRNAME = "experiments"
RESULTS_DIRNAME = "results"
CHECKPOINTS_DIRNAME = "checkpoints"
GRAPHS_DIRNAME = "graphs"
EXPORTS_DIRNAME = "exports"

SUBDIRS = (
    RESULTS_DIRNAME,
    CHECKPOINTS_DIRNAME,
    GRAPHS_DIRNAME,
    EXPORTS_DIRNAME,
)

__all__ = [
    "CHECKPOINTS_DIRNAME",
    "EXPERIMENTS_DIRNAME",
    "EXPORTS_DIRNAME",
    "GRAPHS_DIRNAME",
    "RESULTS_DIRNAME",
    "SUBDIRS",
    "checkpoints_dir",
    "ensure_experiment",
    "experiment_dir",
    "experiment_of",
    "exports_dir",
    "graphs_dir",
    "results_dir",
    "safe_name",
]


def safe_name(value: str) -> str:
    """Make an experiment name safe for a file or folder name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-")
    return cleaned or "experiment"


def _folders(root: Path) -> list[Path]:
    """Return the experiment folders that exist, sorted by name."""
    base = root / EXPERIMENTS_DIRNAME
    if not base.is_dir():
        return []
    return sorted(
        path
        for path in base.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )


def _same_experiment(folder: str, key: str) -> bool:
    """Match ``catboost`` to ``01_catboost`` but not to ``01_baseline``."""
    if folder == key:
        return True
    stripped = re.sub(r"^\d+[_-]", "", folder)
    return stripped == key or folder.endswith((f"_{key}", f"-{key}"))


def experiment_dir(root: str | Path, experiment: str) -> Path:
    """Return the folder of one experiment without creating it.

    The existing ``experiments/01_catboost`` wins over a new
    ``experiments/catboost`` when the experiment is named ``catboost``.
    """
    base = Path(root) / EXPERIMENTS_DIRNAME
    key = experiment.strip()
    if not key:
        raise ValueError("experiment must not be empty")
    for folder in _folders(Path(root)):
        if _same_experiment(folder.name, key):
            return folder
    return base / safe_name(key)


def ensure_experiment(root: str | Path, experiment: str) -> Path:
    """Create the experiment folder and its four sub-folders; idempotent."""
    target = experiment_dir(root, experiment)
    target.mkdir(parents=True, exist_ok=True)
    for name in SUBDIRS:
        directory = target / name
        directory.mkdir(parents=True, exist_ok=True)
        keep = directory / ".gitkeep"
        if not keep.exists():
            keep.write_text("", encoding="utf-8")
    return target


def _subdir(root: str | Path, experiment: str, name: str, create: bool) -> Path:
    folder = experiment_dir(root, experiment)
    if create:
        ensure_experiment(root, experiment)
    return folder / name


def results_dir(root: str | Path, experiment: str, create: bool = True) -> Path:
    """Return ``experiments/<experiment>/results``."""
    return _subdir(root, experiment, RESULTS_DIRNAME, create)


def checkpoints_dir(root: str | Path, experiment: str, create: bool = True) -> Path:
    """Return ``experiments/<experiment>/checkpoints``."""
    return _subdir(root, experiment, CHECKPOINTS_DIRNAME, create)


def graphs_dir(root: str | Path, experiment: str, create: bool = True) -> Path:
    """Return ``experiments/<experiment>/graphs``."""
    return _subdir(root, experiment, GRAPHS_DIRNAME, create)


def exports_dir(root: str | Path, experiment: str, create: bool = True) -> Path:
    """Return ``experiments/<experiment>/exports``."""
    return _subdir(root, experiment, EXPORTS_DIRNAME, create)


def experiment_of(root: str | Path, path: str | Path) -> str | None:
    """Return the experiment owning ``path``, or ``None`` outside the tree."""
    root_path = Path(root)
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = root_path / candidate
    try:
        relative = candidate.resolve().relative_to(
            (root_path / EXPERIMENTS_DIRNAME).resolve()
        )
    except ValueError:
        return None
    parts = relative.parts
    return parts[0] if parts else None
