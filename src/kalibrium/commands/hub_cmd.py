"""Hugging Face Hub dataset and checkpoint publishing commands."""

from __future__ import annotations

from typing import Annotated

import typer
from kalibrium.commands.shared import _emit, _fail, _hub_call, _store

hub_app = typer.Typer(
    help="Hugging Face Hub: whoami, probe, push/pull datasets and checkpoints, list.",
    no_args_is_help=True,
)


@hub_app.command("whoami")
def hub_whoami() -> None:
    """Show the authenticated Hugging Face account, never the token.

    Outputs: status,user,fullname,type,pro,orgs,endpoint
    """
    from kalibrium import hub as hub_ops

    payload = _hub_call(hub_ops.whoami)
    _emit({"status": "ok", **payload})


@hub_app.command("probe")
def hub_probe() -> None:
    """Check Hub API reachability and token status without printing the token.

    Outputs: endpoint,reachable,authenticated,token_present,token_source,user,error
    """
    from kalibrium import hub as hub_ops

    payload = _hub_call(hub_ops.probe)
    _emit(payload)


@hub_app.command("push-dataset")
def hub_push_dataset(
    dataset_ref: Annotated[
        str, typer.Argument(help="Dataset ref: name, name@v2 or name@digest")
    ],
    repo: str = typer.Option(
        None,
        "--repo",
        help="Repo id <user>/<project>-datasets (default from project name)",
    ),
    private: bool = typer.Option(
        True, "--private/--public", help="Private is mandatory; --public is refused"
    ),
    message: str = typer.Option(None, "--message", help="Commit message"),
    confirm_no_client_data: bool = typer.Option(
        False,
        "--confirm-no-client-data",
        help="Required when the project path is client-facing or the dataset has text columns",
    ),
) -> None:
    """Upload one immutable dataset version, its YAML sidecar and the dataset card.

    Refuses a public repo. Requires --confirm-no-client-data when the project
    path contains etudes/flux or the dataset has text columns.

    Outputs: status,repo,repo_url,private,commit_sha,commit_url,tag,ref,version,digest,files
    """
    from kalibrium import hub as hub_ops

    store = _store()
    payload = _hub_call(
        hub_ops.push_dataset,
        store,
        dataset_ref,
        repo=repo,
        private=private,
        message=message,
        confirm_no_client_data=confirm_no_client_data,
    )
    _emit(payload)


@hub_app.command("push-ckpt")
def hub_push_ckpt(
    checkpoint_ref: Annotated[
        str, typer.Argument(help="Checkpoint ref: alias, id, run prefix or path")
    ],
    repo: str = typer.Option(
        None,
        "--repo",
        help="Repo id <user>/<project>-models (default from project name)",
    ),
    private: bool = typer.Option(
        True, "--private/--public", help="Private is mandatory; --public is refused"
    ),
    message: str = typer.Option(None, "--message", help="Commit message"),
    confirm_no_client_data: bool = typer.Option(
        False,
        "--confirm-no-client-data",
        help="Required when the project path is client-facing or a linked dataset has text columns",
    ),
    alias_branch: str = typer.Option(
        None,
        "--alias-branch",
        help="Also point a model-repo branch (best, prod) at this commit",
    ),
    include_resume_state: bool = typer.Option(
        False,
        "--include-resume-state",
        help=(
            "Upload optimizer/scheduler/RNG/scaler state for resume; "
            "trainer_state.json is always included as provenance."
        ),
    ),
    prune_superseded: bool = typer.Option(
        True,
        "--prune-superseded/--keep-superseded",
        help=(
            "Delete older checkpoint folders from the same run in the Hub repo "
            "(default); --keep-superseded opts out."
        ),
    ),
    squash_history: bool = typer.Option(
        True,
        "--squash-history/--keep-history",
        help=(
            "Compact Hub history with super_squash_history after publishing "
            "(default); --keep-history opts out."
        ),
    ),
) -> None:
    """Upload one checkpoint folder, its metadata, a manifest and the model card.

    Refuses a public repo. Requires --confirm-no-client-data when the project
    path contains etudes/flux or a linked dataset has text columns.

    Outputs: status,repo,repo_url,private,commit_sha,commit_url,tag,folder,experiment,run,files
    """
    from kalibrium import hub as hub_ops

    store = _store()
    payload = _hub_call(
        hub_ops.push_checkpoint,
        store,
        checkpoint_ref,
        repo=repo,
        private=private,
        message=message,
        confirm_no_client_data=confirm_no_client_data,
        alias_branch=alias_branch,
        include_resume_state=include_resume_state,
        prune_superseded=prune_superseded,
        squash_history=squash_history,
    )
    _emit(payload)


@hub_app.command("pull-dataset")
def hub_pull_dataset(
    repo: Annotated[str, typer.Argument(help="Repo id <user>/<name>-datasets")],
    name: Annotated[str, typer.Argument(help="Dataset name inside the repo")],
    version: int = typer.Option(
        None, "--version", help="Version number (default: latest)"
    ),
    register: bool = typer.Option(
        False, "--register", help="Register the verified version in the local store"
    ),
) -> None:
    """Download one dataset version, verify digest and file sha, optionally register it.

    Outputs: status,repo,repo_url,dataset,version,file,path,digest,digest_match,sha_match,registered
    """
    from kalibrium import hub as hub_ops

    store = _store()
    payload = _hub_call(
        hub_ops.pull_dataset, store, repo, name, version=version, register=register
    )
    _emit(payload)


@hub_app.command("pull-ckpt")
def hub_pull_ckpt(
    repo: Annotated[str, typer.Argument(help="Repo id <user>/<name>-models")],
    folder: Annotated[str, typer.Argument(help="Checkpoint folder inside the repo")],
    import_it: bool = typer.Option(
        False, "--import", help="Register the folder as a finished run"
    ),
    experiment: str = typer.Option(
        None, "--experiment", help="Experiment name for --import"
    ),
    alias: str = typer.Option(
        None, "--alias", help="Alias to point at the imported checkpoint"
    ),
) -> None:
    """Download one checkpoint folder, verify its manifest, optionally import it.

    Outputs: status,repo,repo_url,folder,path,files,bytes,manifest,sha_verified,imported
    """
    from kalibrium import hub as hub_ops

    store = _store()
    payload = _hub_call(
        hub_ops.pull_checkpoint,
        store,
        repo,
        folder,
        import_it=import_it,
        experiment=experiment,
        alias=alias,
    )
    _emit(payload)


@hub_app.command("list")
def hub_list(
    repo: Annotated[
        str,
        typer.Argument(help="Repo id <user>/<name>-datasets or <user>/<name>-models"),
    ],
    repo_type: str = typer.Option("auto", "--type", help="auto | dataset | model"),
) -> None:
    """List datasets or checkpoints of one repository, with versions and dates.

    Outputs: repo,repo_url,type,private,total,rows[]{kind,group,version,date,...}
    """
    from kalibrium import hub as hub_ops

    if repo_type not in {"auto", "dataset", "model"}:
        _fail(
            f"unknown --type {repo_type!r}; expected auto, dataset or model",
            next_command="kalibrium hub list --help",
        )
    payload = _hub_call(hub_ops.list_repo, repo, repo_type=repo_type)
    _emit(payload)


@hub_app.command("tags")
def hub_tags(
    repo: Annotated[
        str,
        typer.Argument(help="Repo id <user>/<name>-datasets or <user>/<name>-models"),
    ],
    repo_type: str = typer.Option("auto", "--type", help="auto | dataset | model"),
) -> None:
    """List tags and branches of one Hugging Face Hub repository.

    Outputs: repo,repo_url,type,total_tags,total_branches,tags[]{kind,name,ref,target_commit},branches[]{kind,name,ref,target_commit}
    """
    from kalibrium import hub as hub_ops

    if repo_type not in {"auto", "dataset", "model"}:
        _fail(
            f"unknown --type {repo_type!r}; expected auto, dataset or model",
            next_command="kalibrium hub tags --help",
        )
    payload = _hub_call(hub_ops.list_tags, repo, repo_type=repo_type)
    _emit(payload)
