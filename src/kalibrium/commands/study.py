"""Project lifecycle, experiment folders, dataset splits, migration and suggest."""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from kalibrium import configs, layout, scaffold
from kalibrium.commands.shared import (
    _emit,
    _fail,
    _json_list,
    _optional_store,
    _split_list,
    _store,
    _table,
)

experiment_app = typer.Typer(
    help="Experiments: one folder per method, with results/, checkpoints/ and graphs/.",
    no_args_is_help=True,
)
migrate_app = typer.Typer(
    help="Migrate a legacy project (runs/, checkpoints/, reports/figures/) to experiments/.",
    no_args_is_help=True,
)
split_app = typer.Typer(
    help="Dataset splits: explicit train/test sources, random or temporal holdout.",
    no_args_is_help=True,
)


def _experiment_rows(root: Path) -> list[dict[str, Any]]:
    """Summarise every experiment folder of the project."""
    base = root / layout.EXPERIMENTS_DIRNAME
    if not base.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for folder in sorted(path for path in base.iterdir() if path.is_dir()):
        results = folder / layout.RESULTS_DIRNAME
        checkpoints = folder / layout.CHECKPOINTS_DIRNAME
        graphs = folder / layout.GRAPHS_DIRNAME
        checkpoint_folders = (
            [
                path
                for path in checkpoints.iterdir()
                if path.is_dir() and not path.is_symlink()
            ]
            if checkpoints.is_dir()
            else []
        )
        rows.append(
            {
                "experiment": folder.name,
                "config": (folder / "config.yaml").is_file(),
                "runs": len([path for path in results.iterdir() if path.is_dir()])
                if results.is_dir()
                else 0,
                "checkpoints": len(checkpoint_folders),
                "graphs": len(list(graphs.glob("*.png"))) if graphs.is_dir() else 0,
            }
        )
    return rows


def _experiment_config_text(
    name: str, extends: str, hypothesis: str, primary_metric: str
) -> str:
    """Render the config of a new experiment."""
    return (
        f"# Experiment {name}.\n"
        "# One folder per method: this config, its results, its checkpoints and\n"
        "# its graphs stay together.\n\n"
        f"extends: {extends}\n\n"
        "experiment:\n"
        f"  name: {name}\n"
        f"  hypothesis: {hypothesis!r}\n"
        f"  primary_metric: {primary_metric}\n"
        "  mode: max\n"
    )


def _experiment_readme_text(name: str, hypothesis: str, primary_metric: str) -> str:
    """Render the README that explains what this experiment tests."""
    return (
        f"# Experiment {name}\n\n"
        "## What this experiment tests\n\n"
        f"{hypothesis}\n\n"
        "## What makes it different from the other experiments\n\n"
        "| Compared with | Difference |\n"
        "|---|---|\n"
        "| `experiments/<other>` | name the model, feature, weight, split or technique "
        "this experiment changes |\n\n"
        "This section is mandatory: an experiment that cannot name its difference is a "
        "duplicate, not an experiment.\n\n"
        "## Data\n\n"
        "- Sources: `<train ref or file>`, `<valid>`, `<test>`.\n"
        "- Split: explicit sources, or `data.split` (`method`, `test_size`, "
        "`stratify`, `group`, `key`).\n"
        "- Rows and target: fill from `kalibrium split show experiments/"
        f"{name}/config.yaml`.\n\n"
        "## Method\n\n"
        "- Entry point: `<src/script.py>`.\n"
        "- Model and technique: `<family>`, `<loss>`, `<weights>`, "
        "`<regularization>`, `<thresholds>`, `<calibration>`, `<conformal>`.\n"
        f"- Optimised metric: `{primary_metric}` on the test split.\n\n"
        "## Result (test only)\n\n"
        "Read `kalibrium run report <run> --split test`; never quote a train or "
        "validation number as the result.\n\n"
        "## Figures\n\n"
        "`graphs/test/confusion_pair.png`, `graphs/test/reliability.png`, "
        "`graphs/test/conformal_coverage_*.png`.\n\n"
        "## Reproduce\n\n"
        "```bash\n"
        f"kalibrium split show experiments/{name}/config.yaml\n"
        f"python src/train.py --config experiments/{name}/config.yaml "
        f"--experiment {name}\n"
        "kalibrium run report <run> --split test\n"
        "```\n"
    )


@experiment_app.command("new")
def experiment_new(
    name: Annotated[
        str, typer.Argument(help="Experiment name, e.g. 02_catboost_ordinal")
    ],
    hypothesis: str = typer.Option(
        "Test one method on the current dataset versions.",
        "--hypothesis",
        help="What this experiment asserts",
    ),
    primary_metric: str = typer.Option(
        "f1_macro", "--primary-metric", help="Metric the experiment optimises"
    ),
    extends: str = typer.Option(
        "configs/base.yaml", "--extends", help="Shared config the experiment inherits"
    ),
) -> None:
    """Create one experiment folder: config, README, results, checkpoints, graphs.

    Outputs: status,experiment,folder,created,config,readme,results,checkpoints,graphs
    """
    store = _store()
    folder = layout.experiment_dir(store.root, name)
    created_folder = not folder.is_dir()
    folder = layout.ensure_experiment(store.root, name)
    config_path = folder / "config.yaml"
    if config_path.exists():
        status = "unchanged"
    else:
        base = store.root / extends
        relative = os.path.relpath(base, folder).replace(os.sep, "/")
        config_path.write_text(
            _experiment_config_text(folder.name, relative, hypothesis, primary_metric),
            encoding="utf-8",
        )
        status = "created"
    description = folder / "README.md"
    if not description.exists():
        description.write_text(
            _experiment_readme_text(folder.name, hypothesis, primary_metric),
            encoding="utf-8",
        )
    _emit(
        {
            "status": status,
            "experiment": folder.name,
            "folder": str(folder),
            "created": created_folder,
            "config": str(config_path),
            "readme": str(description),
            "results": str(folder / layout.RESULTS_DIRNAME),
            "checkpoints": str(folder / layout.CHECKPOINTS_DIRNAME),
            "graphs": str(folder / layout.GRAPHS_DIRNAME),
        }
    )


@experiment_app.command("list")
def experiment_list() -> None:
    """List the experiment folders with run, checkpoint and graph counts.

    Outputs: rows[]{experiment,config,runs,checkpoints,graphs}
    """
    store = _store()
    rows = _experiment_rows(store.root)
    _table(["experiment", "config", "runs", "checkpoints", "graphs"], rows)


@experiment_app.command("show")
def experiment_show(
    name: Annotated[str, typer.Argument(help="Experiment name")],
) -> None:
    """Paths and counts of one experiment folder.

    Outputs: experiment,folder,config,results,checkpoints,graphs,runs,aliases
    """
    store = _store()
    folder = layout.experiment_dir(store.root, name)
    if not folder.is_dir():
        _fail(
            f"no experiment folder {name!r} under {store.root / layout.EXPERIMENTS_DIRNAME}",
            next_command="kalibrium experiment new <name>",
        )
    runs = (
        [
            {"folder": path.name, "has_metrics": (path / "metrics.json").is_file()}
            for path in sorted((folder / layout.RESULTS_DIRNAME).iterdir())
            if path.is_dir()
        ]
        if (folder / layout.RESULTS_DIRNAME).is_dir()
        else []
    )
    aliases = [
        {
            "alias": row["name"],
            "checkpoint_id": row["checkpoint_id"],
            "path": row["path"],
        }
        for row in store.list_aliases()
        if str(row["name"]).split(":", 1)[0] == folder.name
        or str(row["name"]).startswith(f"{name}:")
    ]
    _emit(
        {
            "experiment": folder.name,
            "folder": str(folder),
            "config": str(folder / "config.yaml"),
            "results": str(folder / layout.RESULTS_DIRNAME),
            "checkpoints": str(folder / layout.CHECKPOINTS_DIRNAME),
            "graphs": str(folder / layout.GRAPHS_DIRNAME),
            "runs": runs,
            "aliases": aliases,
        }
    )


@experiment_app.command("clone")
def experiment_clone(
    src: Annotated[str, typer.Argument(help="Source experiment folder name")],
    dst: Annotated[
        str,
        typer.Argument(help="New experiment folder name (e.g. 02_de50hz_wind_blend)"),
    ],
    hypothesis: str = typer.Option(
        "", "--hypothesis", help="Hypothesis for the new experiment"
    ),
    idea: list[str] = typer.Option(
        [], "--idea", help="ML ontology idea ID(s), e.g. I02"
    ),
    arxiv: list[str] = typer.Option(
        [], "--arxiv", help="arXiv ID(s) inspiring this clone"
    ),
    set_override: list[str] = typer.Option(
        [], "--set", help="Dotted YAML override, e.g. model.params.depth=8"
    ),
) -> None:
    """Clone an experiment's config.yaml into a new canonical folder without modifying the source."""
    from kalibrium.exp_schema import clone_experiment_folder

    store = _store()
    try:
        out = clone_experiment_folder(
            store.root,
            src,
            dst,
            hypothesis=hypothesis,
            idea_ids=idea or None,
            arxiv_ids=arxiv or None,
            overrides=set_override or None,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        _fail(str(exc), next_command="kalibrium experiment list")
    _emit(out)


@experiment_app.command("validate")
def experiment_validate(
    config_path: Annotated[Path, typer.Argument(help="Path to experiment config.yaml")],
) -> None:
    """Resolve ``extends:`` chains and validate an experiment config against the typed contract."""
    from pydantic import ValidationError

    from kalibrium.exp_schema import load_and_validate_experiment_config

    target = config_path if config_path.is_absolute() else Path.cwd() / config_path
    try:
        parsed = load_and_validate_experiment_config(target)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        _fail(str(exc), next_command="check extends: paths and required sections")
    _emit(
        {
            "status": "ok",
            "experiment": parsed.experiment.name,
            "domain": parsed.experiment.domain,
            "primary_metric": parsed.experiment.primary_metric,
            "model_family": parsed.model.family,
            "target_column": parsed.data.target_column,
            "forbidden_cols": parsed.data.forbidden_cols,
            "walk_forward": parsed.walk_forward.enabled,
            "conformal_asym": parsed.conformal.asymmetric,
        }
    )


@split_app.command("show")
def split_show(
    config: Annotated[
        Path, typer.Argument(help="Resolved config holding the data: block")
    ],
) -> None:
    """Resolve the split of a config and print the size of each role.

    Outputs: config,plan,roles[]{role,n_rows,share,n_cols,digest}
    """
    from kalibrium import splits

    store = _optional_store()
    try:
        resolved = configs.resolve_inheritance(config)
        parts = splits.resolve_splits(store, resolved)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        _fail(
            str(exc).strip("'\""),
            origin="tool",
            next_command="kalibrium split show --help",
        )
    plan = resolved.get("data", {}).get("split", {})
    _emit(
        {
            "config": str(config),
            "plan": plan if isinstance(plan, dict) else {"method": "explicit"},
            "roles": splits.describe_splits(parts),
        }
    )


@split_app.command("folds")
def split_folds(
    source: Annotated[
        str, typer.Argument(help="Dataset ref (all@v1) or CSV/parquet path")
    ],
    n_splits: int = typer.Option(5, "--folds", help="Number of folds (>= 2)"),
    key_col: str = typer.Option(
        None, "--key-col", help="Key that must never repeat across folds"
    ),
    target: str = typer.Option(
        None, "--target", help="Target column, used to stratify the folds"
    ),
    group_col: str = typer.Option(
        None, "--group-col", help="Group column: whole groups stay in one fold"
    ),
    stratify: bool = typer.Option(
        True, "--stratify/--no-stratify", help="Stratify on --target when given"
    ),
    shuffle: bool = typer.Option(
        True, "--shuffle/--no-shuffle", help="Shuffle before folding"
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
) -> None:
    """Draw K train/validation folds and print their sizes and class mix.

    Outputs: source,dataset,folds[]{fold,n_train,n_valid,target_share}
    """
    from pathlib import Path as _Path

    from kalibrium.dataset import Dataset

    store = _optional_store()
    wanted_cols = [col for col in (key_col, target, group_col) if col]
    try:
        path = _Path(source).expanduser()
        if path.suffix.lower() in {".csv", ".tsv", ".parquet"} and path.exists():
            dataset = Dataset.from_file(
                path,
                columns=wanted_cols,
                key=key_col,
                target=target,
                group=group_col,
            )
        else:
            if store is None:
                raise ValueError(
                    f"{source!r} is not a file and no kalibrium store was found here"
                )
            dataset = Dataset.from_store(
                store,
                source,
                columns=wanted_cols,
                key=key_col,
                target=target,
                group=group_col,
            )
        rows = dataset.kfold_summaries(
            n_splits=n_splits,
            shuffle=shuffle,
            seed=seed,
            stratify=stratify and bool(target),
            group=bool(group_col),
        )
    except (ValueError, KeyError, FileNotFoundError) as exc:
        _fail(
            str(exc).strip("'\""),
            origin="tool",
            next_command="kalibrium split folds --help",
        )

    _emit({"source": source, "dataset": dataset.summary(), "folds": rows})


@split_app.command("make")
def split_make(
    source: Annotated[
        str, typer.Argument(help="Dataset ref (train@v2) or CSV/parquet path")
    ],
    test_size: float = typer.Option(0.2, "--test-size", help="Test share, e.g. 0.2"),
    valid_size: float = typer.Option(0.0, "--valid-size", help="Validation share"),
    calib_size: float = typer.Option(
        0.0, "--calib-size", help="Isolated calibration share (temporal)"
    ),
    method: str = typer.Option("random", "--method", help="random | temporal"),
    time_col: str = typer.Option(None, "--time-col", help="Date column (temporal)"),
    group_col: str = typer.Option(
        None, "--group-col", help="Group column: whole groups move"
    ),
    stratify: str = typer.Option(None, "--stratify", help="Column kept proportional"),
    key_col: str = typer.Option(
        None, "--key-col", help="Key that must never repeat across roles"
    ),
    gap: int = typer.Option(
        0, "--gap", help="Units dropped between temporal roles (use horizon)"
    ),
    embargo: int = typer.Option(
        0, "--embargo", help="Extra units dropped at each temporal boundary"
    ),
    by_timestamp: bool = typer.Option(
        True,
        "--by-timestamp/--by-rows",
        help="Cut temporal splits on unique timestamps instead of row count",
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    out: Annotated[Path | None, typer.Option("--out", help="Output folder")] = None,
) -> None:
    """Split one source and write one parquet per role, leak-free for temporal.

    Outputs: source,plan,roles,directory,files
    """
    from kalibrium import splits

    store = _optional_store()
    try:
        frame = splits.read_source(store, source)
        parts = splits.split_frame(
            frame,
            method=method,
            test_size=test_size,
            valid_size=valid_size,
            calib_size=calib_size,
            seed=seed,
            stratify=stratify,
            group_col=group_col,
            time_col=time_col,
            key_col=key_col,
            gap=gap,
            embargo=embargo,
            by_timestamp=by_timestamp,
        )
    except (ValueError, KeyError, FileNotFoundError) as exc:
        _fail(
            str(exc).strip("'\""),
            origin="tool",
            next_command="kalibrium split make --help",
        )
    stem = (
        Path(source).stem
        if Path(source).suffix
        else source.replace("@", "_").replace("/", "_")
    )
    target = out or Path("data/splits") / f"{stem}_{datetime.now(UTC):%Y%m%d-%H%M%S}"
    plan = splits.SplitPlan(
        method=method,
        test_size=test_size,
        valid_size=valid_size,
        calib_size=calib_size,
        seed=seed,
        stratify=stratify,
        group_col=group_col,
        time_col=time_col,
        key_col=key_col,
        gap=gap,
        embargo=embargo,
        by_timestamp=by_timestamp,
        role_sources={"source": source},
    )
    written = splits.write_splits(parts, target, plan)
    _emit(
        {
            "source": source,
            "plan": plan.to_dict(),
            "roles": written["roles"],
            "directory": written["directory"],
            "files": written["files"],
        }
    )


@split_app.command("walk-forward")
def split_walk_forward(
    source: Annotated[
        str, typer.Argument(help="Dataset ref (all@v1) or CSV/parquet path")
    ],
    time_col: str = typer.Option(..., "--time-col", help="Chronological time column"),
    n_splits: int = typer.Option(5, "--folds", help="Number of walk-forward folds"),
    gap: int = typer.Option(0, "--gap", help="Units dropped before each validation"),
    embargo: int = typer.Option(0, "--embargo", help="Extra boundary units dropped"),
    horizon: int = typer.Option(
        0, "--horizon", help="Label horizon to purge when no --label-end-col"
    ),
    label_end_col: str = typer.Option(
        None, "--label-end-col", help="Column holding each row's label window end"
    ),
    train_window: int = typer.Option(
        None,
        "--train-window",
        help="Rolling training window in units (default expanding)",
    ),
    key_col: str = typer.Option(
        None, "--key-col", help="Key that must never repeat across roles"
    ),
) -> None:
    """Draw leak-free walk-forward or purged time-series folds.

    Outputs: source,plan,folds[]{fold,n_train,n_valid,train_min,train_max,valid_min,valid_max}
    """
    from kalibrium import splits

    store = _optional_store()
    try:
        frame = splits.read_source(store, source)
        if label_end_col or horizon > 0:
            splitter: Any = splits.PurgedTimeSeriesSplitter(
                time_col,
                n_splits=n_splits,
                label_end_col=label_end_col,
                horizon=horizon,
                embargo=embargo,
                train_window=train_window,
                key_col=key_col,
            )
            method = "purged_time_series"
        else:
            splitter = splits.WalkForwardSplitter(
                time_col,
                n_splits=n_splits,
                gap=gap,
                embargo=embargo,
                train_window=train_window,
                key_col=key_col,
            )
            method = "walk_forward"
        folds = splitter.folds(frame)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        _fail(
            str(exc).strip("'\""),
            origin="tool",
            next_command="kalibrium split walk-forward --help",
        )
    rows = [
        {
            "fold": int(fold["fold"]),
            "n_train": int(fold["train"].height),
            "n_valid": int(fold["valid"].height),
            "train_min": str(fold["train"][time_col].min()),
            "train_max": str(fold["train"][time_col].max()),
            "valid_min": str(fold["valid"][time_col].min()),
            "valid_max": str(fold["valid"][time_col].max()),
        }
        for fold in folds
    ]
    _emit(
        {
            "source": source,
            "plan": {
                "method": method,
                "time_col": time_col,
                "folds": n_splits,
                "gap": gap,
                "embargo": embargo,
                "horizon": horizon,
                "label_end_col": label_end_col,
                "train_window": train_window,
            },
            "folds": rows,
        }
    )


@split_app.command("audit")
def split_audit(
    config: Annotated[
        Path, typer.Argument(help="Resolved config holding the data: block")
    ],
    time_col: str = typer.Option(
        None, "--time-col", help="Override the chronological time column"
    ),
    min_gap: int = typer.Option(
        None,
        "--min-gap",
        help="Minimum skipped units between roles (default: split gap + embargo)",
    ),
) -> None:
    """Check split chronology, timestamps and purge gap for leakage.

    Outputs: config,ok,time_col,min_gap,roles,boundaries
    """
    from kalibrium import splits

    store = _optional_store()
    try:
        resolved = configs.resolve_inheritance(config)
        parts = splits.resolve_splits(store, resolved)
        data = resolved.get("data", {}) if isinstance(resolved, dict) else {}
        spec = data.get("split", {}) if isinstance(data, dict) else {}
        spec_time = None
        if isinstance(spec, dict):
            spec_time = spec.get("time") or spec.get("time_col")
        data_time = None
        if isinstance(data, dict):
            data_time = data.get("date_column") or data.get("time_column")
        resolved_time = time_col or spec_time or data_time
        if not resolved_time:
            raise ValueError("no time column found; pass --time-col")
        required_gap = (
            min_gap
            if min_gap is not None
            else int(spec.get("gap", 0) if isinstance(spec, dict) else 0)
            + int(spec.get("embargo", 0) if isinstance(spec, dict) else 0)
        )
        frame: Any = None
        single = None
        if isinstance(data, dict):
            single = data.get("dataset") or data.get("source")
            if single is None:
                for key in ("sources", "files", "datasets"):
                    block = data.get(key)
                    if isinstance(block, dict) and len(block) == 1:
                        single = next(iter(block.values()))
                        break
        if single is not None and store is not None:
            try:
                frame = splits.read_source(store, str(single))
            except (ValueError, KeyError, FileNotFoundError):
                frame = None
        elif single is not None:
            try:
                frame = splits.read_source(None, str(single))
            except (ValueError, KeyError, FileNotFoundError):
                frame = None
        report = splits.audit_temporal_split(
            parts,
            time_col=str(resolved_time),
            frame=frame,
            min_gap=required_gap,
            by_timestamp=bool(spec.get("by_timestamp", True))
            if isinstance(spec, dict)
            else True,
        )
    except (ValueError, KeyError, FileNotFoundError) as exc:
        _fail(
            str(exc).strip("'\""),
            origin="tool",
            next_command="kalibrium split audit --help",
        )
    _emit({"config": str(config), **report})


@migrate_app.command("layout")
def migrate_layout_command(
    graphs: Annotated[
        list[str] | None,
        typer.Option(
            "--graphs",
            help="Figures mapping section=experiment, repeatable (e.g. benchmark=02_robot)",
        ),
    ] = None,
    apply: bool = typer.Option(
        False, "--apply", help="Move the files and rewrite the store"
    ),
) -> None:
    """Move legacy runs, checkpoints and figures into experiment folders.

    Outputs: status,applied,moves,graphs,experiments,configs,readmes,aliases,legacy
    """
    from kalibrium import migrate as migration

    store = _store()
    try:
        mapping = migration.parse_graph_map(graphs or [])
        summary = migration.migrate_layout(store, graph_map=mapping, apply=apply)
    except (ValueError, OSError) as exc:
        _fail(str(exc), origin="io", next_command="kalibrium migrate layout --help")
    _emit({"status": "ok" if apply else "plan", **summary})


def _score_goal(
    goal: str, entries: list[dict[str, str]]
) -> list[tuple[float, dict[str, str]]]:
    """Rank entries with rapidfuzz when present, else difflib."""
    lowered = goal.lower().strip()
    try:
        from rapidfuzz import fuzz

        def score(text: str) -> float:
            return max(
                fuzz.token_set_ratio(lowered, text.lower()),
                fuzz.partial_ratio(lowered, text.lower()),
            )
    except ImportError:
        from difflib import SequenceMatcher

        def score(text: str) -> float:
            return SequenceMatcher(None, lowered, text.lower()).ratio() * 100.0

    ranked = []
    for entry in entries:
        haystack = f"{entry['command']} {entry['group']} {entry['description']}"
        ranked.append((score(haystack), entry))
    return sorted(ranked, key=lambda pair: pair[0], reverse=True)


def register_study_root(
    app: typer.Typer, catalog_fn: Callable[[], list[dict[str, str]]]
) -> None:
    """Register root study commands (``init``, ``status``, ``suggest``) on ``app``."""

    @app.command()
    def init(
        directory: Annotated[
            Path, typer.Argument(help="Project folder to create or reuse")
        ],
        name: str = typer.Option(
            None, "--name", help="Project name (default: folder name)"
        ),
        datasets: str = typer.Option(
            "train,valid,test", "--datasets", help="Dataset roles, comma separated"
        ),
        task: str = typer.Option(
            "classification", "--task", help="classification | ordinal | regression"
        ),
    ) -> None:
        """Create the canonical ML project layout.

        Outputs: root,name,task,datasets,db,created,kept,created_dirs
        """
        roles = tuple(_split_list(datasets))
        if not roles:
            _fail(
                "--datasets must name at least one role",
                next_command="kalibrium init --help",
            )
        if task not in {"classification", "ordinal", "regression"}:
            _fail(
                f"unknown task {task!r}; expected classification, ordinal or regression",
                next_command="kalibrium init --help",
            )
        summary = scaffold.init_project(
            directory, name or Path(directory).name, datasets=roles, task=task
        )
        _emit({"status": "ok", **summary})

    @app.command()
    def status() -> None:
        """Project root, table counts, experiment folders and checkpoint aliases.

        Outputs: root,db,counts,datasets,experiments,aliases
        """
        store = _store()
        counts = store.counts()
        datasets_rows = [
            {
                "name": row["name"],
                "versions": row["versions"],
                "latest": row["latest"],
                "latest_rows": row["latest_rows"],
                "target_column": row["target_column"],
                "date_column": row["date_column"],
                "key_columns": _json_list(row["key_columns"]),
            }
            for row in store.list_datasets()
        ]
        aliases = [
            {
                "alias": row["name"],
                "checkpoint_id": row["checkpoint_id"],
                "run_id": row["run_id"],
                "score": row["score"],
                "path": row["path"],
            }
            for row in store.list_aliases()
        ]
        _emit(
            {
                "root": str(store.root),
                "db": store.rel(store.db_path),
                "counts": counts,
                "datasets": datasets_rows,
                "experiments": _experiment_rows(store.root),
                "aliases": aliases,
            }
        )

    @app.command()
    def suggest(
        goal: Annotated[
            str, typer.Argument(help="What you want to do, in plain words")
        ],
        limit: int = typer.Option(5, "--limit", help="Maximum rows"),
    ) -> None:
        """Rank the commands that match a goal.

        Outputs: rows[]{command,group,score,description}
        """
        ranked = _score_goal(goal, catalog_fn())
        rows = [
            {
                "command": entry["command"],
                "group": entry["group"],
                "score": round(score, 1),
                "description": entry["description"],
            }
            for score, entry in ranked[: max(1, limit)]
        ]
        _table(["command", "group", "score", "description"], rows)
