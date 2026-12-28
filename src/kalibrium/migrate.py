"""One-shot migration into the experiment-centric layout.

Legacy projects keep every run in ``runs/``, every checkpoint in
``checkpoints/`` and every figure in ``reports/figures/``.  That layout cannot
say which checkpoint belongs to which method, and an experiment ends up with
its proof scattered across three trees.  ``migrate_layout`` moves each artefact
into its experiment folder and rewrites the store paths in the same
transaction-like pass:

* ``runs/<run>`` -> ``experiments/<experiment>/results/<run>``
* ``checkpoints/<ckpt>`` -> ``experiments/<experiment>/checkpoints/<ckpt>``
* ``reports/figures/<section>/*.png`` -> ``experiments/<experiment>/graphs/``

The call is idempotent: a project already on the new layout reports no move.
Pass ``apply=False`` (the default) to print the plan first.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kalibrium import layout

if TYPE_CHECKING:
    from kalibrium.store import Store

__all__ = ["migrate_layout", "parse_graph_map"]


def parse_graph_map(values: list[str] | tuple[str, ...]) -> dict[str, str]:
    """Parse ``section=experiment`` pairs for the figures migration."""
    mapping: dict[str, str] = {}
    for value in values:
        section, separator, experiment = str(value).partition("=")
        if not separator or not section.strip() or not experiment.strip():
            raise ValueError(
                f"graph mapping must look like section=experiment, got {value!r}"
            )
        mapping[section.strip().strip("/")] = experiment.strip()
    return mapping


def _free_path(parent: Path, name: str) -> Path:
    """Return a free ``parent/name`` without creating it (``name_2`` on collision)."""
    counter = 2
    candidate = parent / name
    while candidate.exists():
        candidate = parent / f"{name}_{counter}"
        counter += 1
    return candidate


def _unique_file(parent: Path, name: str, prefix: str = "") -> Path:
    """Return a free file path, prefixing the stem before adding a counter."""
    candidate = parent / name
    if not candidate.exists():
        return candidate
    stem = Path(name).stem
    suffix = Path(name).suffix
    if prefix and not stem.startswith(prefix):
        stem = f"{prefix}{stem}"
    counter = 2
    candidate = parent / f"{stem}{suffix}"
    while candidate.exists():
        candidate = parent / f"{stem}_{counter}{suffix}"
        counter += 1
    return candidate


def migrate_layout(
    store: Store,
    *,
    graph_map: dict[str, str] | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Move legacy runs, checkpoints and figures into experiment folders.

    Args:
        store: Open project store.
        graph_map: ``section -> experiment`` for ``reports/figures/<section>``.
        apply: Move the files and rewrite the store.  When false, only plan.

    Returns:
        ``{"applied", "moves", "experiments", "configs", "graphs", "legacy"}``.
    """
    root = store.root
    moves: list[dict[str, Any]] = []
    legacy_runs = root / "runs"
    legacy_checkpoints = root / "checkpoints"
    experiments: set[str] = set()

    for row in store.migration_runs():
        if not row.get("run_dir"):
            continue
        source = store.abs(str(row["run_dir"]))
        if not source.is_dir() or source.resolve().parent != legacy_runs.resolve():
            continue
        experiment = str(row["experiment"])
        experiments.add(experiment)
        target = layout.results_dir(root, experiment) / source.name
        moves.append(
            {
                "kind": "run",
                "id": row["id"],
                "experiment": experiment,
                "from": str(source),
                "to": str(target),
            }
        )

    for row in store.checkpoint_rows():
        source = store.abs(str(row["path"]))
        if (
            not source.is_dir()
            or source.resolve().parent != legacy_checkpoints.resolve()
        ):
            continue
        experiment = str(row["experiment"])
        experiments.add(experiment)
        target = layout.checkpoints_dir(root, experiment) / source.name
        moves.append(
            {
                "kind": "checkpoint",
                "id": row["id"],
                "experiment": experiment,
                "from": str(source),
                "to": str(target),
            }
        )

    figures = root / "reports" / "figures"
    graph_moves: list[dict[str, Any]] = []
    for section, experiment in (graph_map or {}).items():
        source_dir = figures / section
        if not source_dir.is_dir():
            continue
        experiments.add(experiment)
        target_dir = layout.graphs_dir(root, experiment)
        for source in sorted(source_dir.rglob("*.png")):
            target = _unique_file(target_dir, source.name, prefix=f"{section}_")
            graph_moves.append(
                {
                    "kind": "graph",
                    "section": section,
                    "experiment": experiment,
                    "from": str(source),
                    "to": str(target),
                }
            )

    applied: list[dict[str, Any]] = []
    if apply:
        for move in moves:
            source = Path(move["from"])
            target_dir = Path(move["to"]).parent
            target_dir.mkdir(parents=True, exist_ok=True)
            target = _free_path(target_dir, source.name)
            shutil.move(str(source), str(target))
            move["to"] = str(target)
            relative_old = store.rel(source)
            relative_new = store.rel(target)
            if move["kind"] == "run":
                store.update_run_dir(str(move["id"]), relative_new)
                store.rewrite_artifact_paths(f"{relative_old}/", f"{relative_new}/")
            else:
                store.update_checkpoint_path(int(move["id"]), relative_new)
            applied.append(move)

        moved_graphs: list[dict[str, Any]] = []
        for move in graph_moves:
            source = Path(move["from"])
            target_dir = Path(move["to"]).parent
            target_dir.mkdir(parents=True, exist_ok=True)
            target = _unique_file(target_dir, source.name, prefix=f"{move['section']}_")
            shutil.move(str(source), str(target))
            move["to"] = str(target)
            moved_graphs.append(move)
            applied.append(move)
        graph_moves = moved_graphs

    configs: list[dict[str, Any]] = []
    readmes: list[dict[str, Any]] = []
    for experiment in sorted(experiments):
        folder = layout.experiment_dir(root, experiment)
        config_path = folder / "config.yaml"
        if not config_path.exists():
            chosen = None
            for row in reversed(store.migration_runs()):
                if str(row["experiment"]) != experiment:
                    continue
                run = store.get_run(str(row["id"]))
                if run.config is not None:
                    chosen = run.config.yaml_text
                    break
            if chosen is not None:
                if apply:
                    config_path.write_text(chosen, encoding="utf-8")
                configs.append({"experiment": experiment, "path": str(config_path)})
        readme_path = folder / "README.md"
        if not readme_path.exists():
            if apply:
                readme_path.write_text(_readme_stub(folder.name), encoding="utf-8")
            readmes.append({"experiment": experiment, "path": str(readme_path)})

    aliases: list[dict[str, Any]] = []
    if apply:
        for row in store.list_aliases():
            name = str(row["name"])
            experiment, _, kind = name.partition(":")
            if kind not in {"best", "last"}:
                continue
            target = store.abs(str(row["path"]))
            if not target.is_dir():
                continue
            link = layout.checkpoints_dir(root, experiment) / kind
            if link.is_symlink() or link.is_file():
                link.unlink()
            elif link.is_dir():
                shutil.rmtree(link)
            link.symlink_to(
                os.path.relpath(target, link.parent), target_is_directory=True
            )
            aliases.append({"alias": name, "link": str(link), "target": str(target)})

    if apply:
        # The legacy roots are empty once every child moved; remove the shells
        # and their stale experiment-wide symlinks.
        for stale in legacy_checkpoints.glob("*"):
            if stale.is_symlink():
                stale.unlink()
        if legacy_runs.is_dir() and not any(legacy_runs.iterdir()):
            legacy_runs.rmdir()
        if legacy_checkpoints.is_dir() and not any(legacy_checkpoints.iterdir()):
            legacy_checkpoints.rmdir()

    return {
        "applied": apply,
        "moves": applied if apply else moves,
        "graphs": graph_moves,
        "experiments": sorted(experiments),
        "configs": configs,
        "readmes": readmes,
        "aliases": aliases,
        "legacy": {
            "runs_left": len(list(legacy_runs.iterdir()))
            if legacy_runs.is_dir()
            else 0,
            "checkpoints_left": metadata_count(legacy_checkpoints),
            "figures_left": len(list(figures.rglob("*.png")))
            if figures.is_dir()
            else 0,
        },
    }


def metadata_count(directory: Path) -> int:
    """Count real directories (never symlinks) in a legacy checkpoint root."""
    if not directory.is_dir():
        return 0
    return len(
        [
            path
            for path in directory.iterdir()
            if path.is_dir() and not path.is_symlink()
        ]
    )


def _readme_stub(name: str) -> str:
    """Minimal README written when a migration finds an undocumented experiment."""
    return (
        f"# Experiment {name}\n\n"
        "## What this experiment tests\n\n"
        "TODO: one sentence. This folder was migrated by `kalibrium migrate layout`.\n\n"
        "## What makes it different from the other experiments\n\n"
        "TODO: name the model, feature, weight, split or technique this experiment "
        "changes. An experiment that cannot name its difference is a duplicate.\n\n"
        "## Data\n\n"
        "TODO: train/valid/test sources or `data.split`, row counts, target.\n\n"
        "## Method\n\n"
        "TODO: entry point, model, technique, optimised metric.\n\n"
        "## Result (test only)\n\n"
        "Read `kalibrium run report <run> --split test`.\n"
    )
