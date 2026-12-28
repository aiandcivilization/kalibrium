"""Dataset version and YAML config version commands."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from kalibrium import configs
from kalibrium.commands.shared import (
    _cell,
    _emit,
    _fail,
    _json_list,
    _split_list,
    _store,
    _table,
)

data_app = typer.Typer(
    help="Dataset versions: add, list, log, show, diff, checkout.", no_args_is_help=True
)
config_app = typer.Typer(
    help="Config versions: add, list, show, diff, restore.", no_args_is_help=True
)


@data_app.command("add")
def data_add(
    name: Annotated[str, typer.Argument(help="Dataset name, e.g. train")],
    file: Annotated[Path, typer.Argument(help="CSV or parquet file to commit")],
    key: str = typer.Option(
        None, "--key", help="Business key columns, comma separated"
    ),
    target: str = typer.Option(None, "--target", help="Target column"),
    date: str = typer.Option(None, "--date", help="Date column"),
    message: str = typer.Option(None, "--message", help="Note stored on the version"),
) -> None:
    """Commit a table as a new immutable dataset version.

    Outputs: ref,version,digest,n_rows,n_cols,path,file_sha256,created
    """
    from kalibrium import datasets as dataset_ops

    store = _store()
    key_columns = _split_list(key) or None
    try:
        version, created = dataset_ops.add_version(
            store,
            name,
            file,
            key_columns=key_columns,
            target_column=target,
            date_column=date,
            message=message,
        )
    except FileNotFoundError as exc:
        _fail(
            str(exc),
            origin="io",
            next_command=f"kalibrium data add {name} <file> --key <cols>",
        )
    except FileExistsError as exc:
        _fail(str(exc), origin="io", next_command=f"kalibrium data log {name}")
    except (ValueError, KeyError) as exc:
        _fail(
            str(exc).strip("'\""), origin="tool", next_command="kalibrium data add --help"
        )
    _emit(
        {
            "status": "ok" if created else "unchanged",
            "ref": version.ref,
            "version": version.version,
            "digest": version.digest,
            "n_rows": version.n_rows,
            "n_cols": version.n_cols,
            "path": str(store.abs(version.path)),
            "file_sha256": version.file_sha256,
            "source_path": version.source_path,
            "message": version.message,
            "created": created,
            "command": f"kalibrium data show {version.ref}",
        }
    )


@data_app.command("list")
def data_list() -> None:
    """List every dataset with its version count.

    Outputs: rows[]{name,versions,latest,latest_rows,target_column,date_column,key_columns}
    """
    store = _store()
    rows = [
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
    _table(
        [
            "name",
            "versions",
            "latest",
            "latest_rows",
            "target_column",
            "date_column",
            "key_columns",
        ],
        rows,
    )


@data_app.command("log")
def data_log(name: str = typer.Argument(..., help="Dataset name")) -> None:
    """Version history of one dataset.

    Outputs: rows[]{version,ref,digest,rows,cols,created_at,message,path}
    """
    store = _store()
    try:
        versions = store.list_dataset_versions(name)
    except KeyError as exc:
        _fail(str(exc).strip("'\""), next_command="kalibrium data list")
    rows = [
        {
            "version": version.version,
            "ref": version.ref,
            "digest": version.digest,
            "rows": version.n_rows,
            "cols": version.n_cols,
            "created_at": version.created_at,
            "message": version.message,
            "path": version.path,
        }
        for version in versions
    ]
    _table(
        ["version", "ref", "digest", "rows", "cols", "created_at", "message", "path"],
        rows,
    )


@data_app.command("show")
def data_show(
    ref: str = typer.Argument(..., help="Dataset ref: name, name@v2, name@digest"),
) -> None:
    """Schema and profile of one dataset version.

    Outputs: ref,digest,n_rows,n_cols,columns,profile,path,source_path
    """
    store = _store()
    try:
        version = store.resolve_dataset_ref(ref)
    except KeyError as exc:
        _fail(str(exc).strip("'\""), next_command="kalibrium data list")
    _emit(
        {
            "ref": version.ref,
            "dataset": version.dataset_name,
            "version": version.version,
            "digest": version.digest,
            "n_rows": version.n_rows,
            "n_cols": version.n_cols,
            "path": str(store.abs(version.path)),
            "source_path": version.source_path,
            "file_sha256": version.file_sha256,
            "created_at": version.created_at,
            "message": version.message,
            "columns": [
                {"name": column.name, "dtype": column.dtype}
                for column in version.columns
            ],
            "profile": version.profile,
        }
    )


@data_app.command("diff")
def data_diff(
    base_ref: Annotated[str, typer.Argument(help="Old version ref")],
    head_ref: Annotated[str, typer.Argument(help="New version ref")],
    rows: int = typer.Option(10, "--rows", help="Maximum sample rows"),
) -> None:
    """Compare two versions, git style, with a ``+``/``-``/``~`` sample.

    Outputs: summary,added,removed,changed,columns_added,columns_removed,sample
    """
    from kalibrium import datasets as dataset_ops

    store = _store()
    try:
        summary, sample = dataset_ops.diff(store, base_ref, head_ref, sample_rows=rows)
    except (KeyError, ValueError) as exc:
        _fail(str(exc).strip("'\""), next_command="kalibrium data log <name>")
    ordered = ["_change", "_changed_columns"] + [
        column
        for column in sample.columns
        if column not in {"_change", "_changed_columns"}
    ]
    sample_rows = [
        {column: _cell(row.get(column)) for column in ordered}
        for row in sample.reindex(columns=ordered).to_dict("records")
    ]
    _emit(
        {
            "summary": summary.model_dump(mode="json"),
            "sample_rows": len(sample_rows),
            "sample": sample_rows,
        }
    )


@data_app.command("checkout")
def data_checkout(
    ref: Annotated[str, typer.Argument(help="Dataset ref")],
    out: Annotated[Path, typer.Argument(help="Destination .csv, .tsv or .parquet")],
) -> None:
    """Write one dataset version to a file.

    Outputs: ref,path,rows,bytes,format
    """
    from kalibrium import datasets as dataset_ops

    store = _store()
    try:
        version = store.resolve_dataset_ref(ref)
        target = dataset_ops.checkout(store, ref, out)
    except (KeyError, ValueError) as exc:
        _fail(str(exc).strip("'\""), next_command="kalibrium data list")
    _emit(
        {
            "status": "ok",
            "ref": version.ref,
            "path": str(target.resolve()),
            "rows": version.n_rows,
            "bytes": target.stat().st_size,
            "format": target.suffix.lstrip(".").lower(),
        }
    )


@config_app.command("add")
def config_add(
    file: Annotated[
        Path, typer.Argument(help="YAML config file (``extends`` is resolved)")
    ],
    name: str = typer.Option(None, "--name", help="Config name (default: file stem)"),
    message: str = typer.Option(None, "--message", help="Note stored on the version"),
) -> None:
    """Snapshot a YAML config as an immutable version.

    Outputs: ref,name,version,sha256,source_path,snapshot,created
    """
    store = _store()
    resolved_name = name or file.stem
    try:
        version, created = configs.add(store, file, name=resolved_name, message=message)
    except ValueError as exc:
        _fail(str(exc), origin="tool", next_command="kalibrium config add --help")
    except OSError as exc:
        _fail(str(exc), origin="io", next_command="kalibrium config add --help")
    snapshot = (
        store.root
        / "configs"
        / "versions"
        / version.name
        / f"v{version.version:03d}_{version.sha256[:8]}.yaml"
    )
    _emit(
        {
            "status": "ok" if created else "unchanged",
            "ref": version.ref,
            "name": version.name,
            "version": version.version,
            "sha256": version.sha256,
            "source_path": version.source_path,
            "snapshot": str(snapshot),
            "message": version.message,
            "created": created,
            "command": f"kalibrium config show {version.ref}",
        }
    )


@config_app.command("list")
def config_list() -> None:
    """List every config version.

    Outputs: rows[]{name,version,sha,source_path,message,runs,created_at}
    """
    store = _store()
    rows = [
        {
            "name": row["name"],
            "version": row["version"],
            "sha": row["sha"],
            "source_path": row["source_path"],
            "message": row["message"],
            "runs": row["runs"],
            "created_at": row["created_at"],
        }
        for row in store.list_configs()
    ]
    _table(
        ["name", "version", "sha", "source_path", "message", "runs", "created_at"], rows
    )


@config_app.command("show")
def config_show(
    ref: str = typer.Argument(..., help="Config ref: name, name@v2"),
) -> None:
    """Print one resolved config version.

    Outputs: ref,name,version,sha256,source_path,message,config
    """
    store = _store()
    try:
        version = store.resolve_config_ref(ref)
        parsed = configs.loads_yaml(version.yaml_text)
    except (KeyError, ValueError) as exc:
        _fail(str(exc).strip("'\""), next_command="kalibrium config list")
    _emit(
        {
            "ref": version.ref,
            "name": version.name,
            "version": version.version,
            "sha256": version.sha256,
            "source_path": version.source_path,
            "message": version.message,
            "created_at": version.created_at,
            "config": parsed,
        }
    )


@config_app.command("diff")
def config_diff(
    a_ref: Annotated[str, typer.Argument(help="Base config ref")],
    b_ref: Annotated[str, typer.Argument(help="Head config ref")],
) -> None:
    """Diff two configs on their flattened keys.

    Outputs: count,rows[]{key,old,new}
    """
    store = _store()
    try:
        changes = configs.diff(store, a_ref, b_ref)
    except KeyError as exc:
        _fail(str(exc).strip("'\""), next_command="kalibrium config list")
    _emit({"count": len(changes), "rows": changes})


@config_app.command("restore")
def config_restore(
    checkpoint_ref: Annotated[
        str, typer.Argument(help="Checkpoint id, path, run prefix or alias")
    ],
    out: Annotated[
        Path | None, typer.Option("--out", help="Destination YAML path")
    ] = None,
) -> None:
    """Write the config that produced a checkpoint.

    Outputs: config_path,config_ref,run_id,datasets,bytes
    """
    store = _store()
    try:
        result = configs.restore(store, checkpoint_ref, out)
    except (KeyError, FileNotFoundError) as exc:
        _fail(str(exc).strip("'\""), next_command="kalibrium ckpt list")
    target = store.abs(result["config_path"])
    _emit(
        {"status": "ok", **result, "path": str(target), "bytes": target.stat().st_size}
    )
