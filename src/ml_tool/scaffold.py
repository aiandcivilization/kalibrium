"""Project scaffolding: canonical layout, study files and starter source.

``init_project`` is idempotent: an existing file is never overwritten, and the
result lists what was created versus kept.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

from ml_tool import layout
from ml_tool.store import Store

PROJECT_DIRS = (
    "configs/versions",
    "data/raw",
    "data/labels",
    "data/datasets",
    "experiments",
    "sql",
    "src",
    "graphs",
)

TEMPLATE_FILES: dict[str, str] = {
    "configs/base.yaml": "configs/base.yaml",
    "README.md": "README.md",
    "TASK.md": "TASK.md",
    "MCD_SCHEMA.md": "MCD_SCHEMA.md",
    "CONCLUSION.html": "CONCLUSION.html",
    ".gitignore": ".gitignore",
    "src/train.py": "src/train.py",
    "src/evaluate.py": "src/evaluate.py",
    "experiments/01_baseline/config.yaml": "experiments/01_baseline/config.yaml",
    "experiments/01_baseline/README.md": "experiments/01_baseline/README.md",
    "experiments/01_baseline/train.py": "experiments/01_baseline/train.py",
    "experiments/01_baseline/evaluate.py": "experiments/01_baseline/evaluate.py",
}


def _template_root() -> Any:
    """Return the package resource folder holding the project templates."""
    return resources.files("ml_tool").joinpath("templates")


def _dataset_roles(datasets: Iterable[str]) -> str:
    """Render the ``data:`` role block of ``base.yaml``."""
    return "\n".join(f"  {role}: {role}@latest" for role in datasets)


def _render(
    text: str,
    name: str,
    datasets: Iterable[str],
    task: str,
    experiment_name: str = "01_baseline",
) -> str:
    """Substitute the template placeholders."""
    return (
        text.replace("{{project_name}}", name)
        .replace("{{task}}", task)
        .replace("{{dataset_roles}}", _dataset_roles(datasets))
        .replace("{{experiment_name}}", experiment_name)
    )


def init_project(
    path: str | Path,
    name: str,
    datasets: tuple[str, ...] = ("train", "valid", "test"),
    task: str = "classification",
) -> dict[str, Any]:
    """Create the canonical ml-cli project layout.

    Args:
        path: Destination project folder (created when missing).
        name: Project name written into ``base.yaml`` and the README.
        datasets: Dataset roles written into the ``data:`` config block.
        task: ``classification``, ``ordinal`` or ``regression``.

    Returns:
        A summary dict with ``root``, ``name``, ``task``, ``datasets``, ``db``,
        ``created``, ``kept`` and ``created_dirs``.
    """
    root = Path(path).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    created: list[str] = []
    kept: list[str] = []
    created_dirs: list[str] = []
    for relative in PROJECT_DIRS:
        directory = root / relative
        if not directory.exists():
            directory.mkdir(parents=True, exist_ok=True)
            created_dirs.append(relative)

    db_path = root / ".ml" / "ml.sqlite"
    db_existed = db_path.exists()
    store = Store.create(root)
    if not db_existed:
        created.append(".ml/ml.sqlite")

    experiment_root = layout.experiment_dir(root, "01_baseline")
    experiment_existed = experiment_root.is_dir()
    experiment = layout.ensure_experiment(root, "01_baseline")
    if not experiment_existed:
        relative_experiment = experiment.relative_to(root)
        created_dirs.append(str(relative_experiment))
        created_dirs.extend(
            str(relative_experiment / name) for name in layout.SUBDIRS
        )

    templates = _template_root()
    for template_name, destination in TEMPLATE_FILES.items():
        source = templates.joinpath(template_name)
        text = _render(source.read_text(encoding="utf-8"), name, datasets, task)
        target = root / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            kept.append(destination)
            continue
        target.write_text(text, encoding="utf-8")
        created.append(destination)

    return {
        "root": str(root),
        "name": name,
        "task": task,
        "datasets": list(datasets),
        "db": store.rel(store.db_path),
        "created": created,
        "kept": kept,
        "created_dirs": created_dirs,
    }
