"""Remote state tracking, job polling, execution orchestration, and CLI entrypoint."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kalibrium.remote.bundle import build_bundle, build_requirements, build_wheel
from kalibrium.remote.driver import (
    _stream,
    exec_shell,
    job_logs,
    job_start,
    job_status,
    job_stop,
    new_session,
    pull_file,
    push_file,
    require_auth,
    session_status,
    sessions,
    stop_safe,
    stop_session,
    usage_safe,
)
from kalibrium.remote.errors import *  # noqa: F403
from kalibrium.remote.guards import (
    config_dataset_refs,
    guard_datasets,
    parse_dataset_args,
    plan_entry,
    resolve_versions,
)
from kalibrium.remote.transfer import export_run, import_run

if TYPE_CHECKING:
    from collections.abc import Sequence


# ---------------------------------------------------------------------------
# remote session state (a detached run has no imported row yet)
# ---------------------------------------------------------------------------
def _state_dir(root: Path) -> Path:
    return root / ".ml" / "colab"


def write_state(root: Path, payload: dict[str, Any]) -> Path:
    """Record a remote session so a detached run can be found again."""
    directory = _state_dir(root)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{_slug(str(payload['session']), 40)}.json"
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def read_states(root: Path) -> list[dict[str, Any]]:
    """Read every recorded remote session."""
    directory = _state_dir(root)
    if not directory.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            records.append(payload)
    return records


def find_state(root: Path, ref: str) -> dict[str, Any] | None:
    """Find a remote session by session name, job name or imported run id."""
    for payload in read_states(root):
        if ref in {
            str(payload.get("session")),
            str(payload.get("job")),
            str(payload.get("run_id")),
        }:
            return payload
    return None


def _session_and_job(store: Store, ref: str) -> dict[str, Any]:
    """Resolve a run ref or a session name into session + job coordinates."""
    state = find_state(store.root, ref)
    if state is not None:
        return state
    try:
        run = store.get_run(ref)
    except KeyError:
        run = None
    if run is not None:
        session = run.tags.get("colab_session")
        job = run.tags.get("colab_job")
        if not session or not job:
            raise RemoteError(
                f"run {run.id} has no colab_session/colab_job tag: it did not run on Colab",
                origin="tool",
                next_command=f"kalibrium run show {run.id}",
            )
        return {
            "session": session,
            "job": job,
            "run_id": run.id,
            "experiment": run.experiment,
            "remote": run.tags.get("colab_project"),
        }
    raise RemoteError(
        f"no run or colab session matches {ref!r}",
        origin="tool",
        next_command="kalibrium run list",
    )


# ---------------------------------------------------------------------------
# remote orchestration
# ---------------------------------------------------------------------------
@dataclass
class RunOptions:
    """Options of ``kalibrium colab run``."""

    entry: str
    experiment: str | None = None
    config: str | None = None
    datasets: str | None = None
    gpu: str | None = None
    tpu: str | None = None
    high_mem: bool = False
    detach: bool = False
    keep: bool = False
    timeout: float = DEFAULT_TIMEOUT
    confirm: bool = False


def _session_name(project: str, experiment: str) -> str:
    token = uuid.uuid4().hex[:6]
    return f"ml-{_slug(project, 10)}-{_slug(experiment, 10)}-{token}"[:40].strip("-")


def _accelerator_label(live: dict[str, Any], requested: str) -> str:
    gpus = live.get("gpus") or []
    if isinstance(gpus, list) and gpus and isinstance(gpus[0], dict):
        return str(gpus[0].get("name") or requested or "GPU")
    if live.get("gpus") == [] and live.get("cpus"):
        return "CPU"
    return requested or str(live.get("accelerator") or "unknown")


def _remote_payload(text: str) -> Any:
    """Decode the marked TOON payload of the remote entry point."""
    start = text.find(PAYLOAD_MARKER)
    if start < 0:
        raise RemoteError(
            f"the runtime returned no payload marker; output was: {text.strip()[-2000:]}",
            origin="remote",
            next_command=f"{GPU_CLI_PREFIX} logs --help",
        )
    body = text[start + len(PAYLOAD_MARKER) :]
    end = body.find(PAYLOAD_END)
    document = body[:end] if end >= 0 else body
    try:
        return toon_query.loads(document.strip())
    except ValueError as exc:
        raise RemoteError(
            f"the runtime payload is not TOON: {exc}; body was: {document.strip()[:2000]}",
            origin="remote",
            next_command=f"{GPU_CLI_PREFIX} logs --help",
        ) from exc


def _remote_call(
    session: str, project: str, command: str, timeout: float = 300.0
) -> Any:
    """Run one ``python -m kalibrium.remote_colab`` subcommand and decode its payload."""
    line = f"cd {shlex.quote(project)} && python -m kalibrium.remote_colab {command}"
    return _remote_payload(exec_shell(session, line, timeout=timeout))


def latest_remote_run(session: str, project: str, experiment: str) -> dict[str, Any]:
    """Read the run the job just wrote, from the remote store."""
    payload = _remote_call(
        session,
        project,
        f"latest-run --experiment {shlex.quote(experiment)}",
    )
    if not isinstance(payload, dict) or not payload.get("run_id"):
        raise RemoteError(
            f"the remote store has no run for experiment {experiment!r}; the job "
            "may have failed before the Tracker opened a run",
            origin="remote",
            next_command=f"{GPU_CLI_PREFIX} job logs --help",
        )
    return payload


def wait_for_job(session: str, job: str, timeout: float) -> dict[str, Any]:
    """Poll the job until it ends; a stalled job is killed, never waited out."""
    deadline = time.monotonic() + timeout
    started = time.monotonic()
    misses = 0
    while True:
        payload = job_status(session, job)
        if not payload.get("exists"):
            misses += 1
            if misses > 12:
                raise RemoteError(
                    f"job {job} never appeared on the runtime; `{GPU_CLI_PREFIX} job start` "
                    "returned but the job directory does not exist",
                    origin="remote",
                    next_command=f"kalibrium colab logs {session} --lines 200",
                )
        elif not payload.get("running"):
            return payload
        elapsed = time.monotonic() - started
        if time.monotonic() > deadline:
            job_stop(session, job)
            raise RemoteError(
                f"the remote job exceeded --timeout {timeout:.0f}s and was killed",
                origin="remote",
                next_command=f"kalibrium colab run {session} --timeout <seconds>",
            )
        _note(f"job {job} running, {elapsed:.0f}s elapsed")
        time.sleep(POLL_SECONDS)


def remote_run(store: Store, options: RunOptions) -> dict[str, Any]:
    """Push the project, run it on Colab, pull the run back and merge it locally."""
    root = store.root
    plan = plan_entry(root, options.entry, options.experiment, options.config)
    refs = parse_dataset_args(options.datasets)
    config: dict[str, Any] = {}
    if plan.config_path is not None:
        try:
            config = configs.resolve_inheritance(plan.config_path)
        except (OSError, ValueError) as exc:
            raise RemoteError(
                f"cannot resolve {plan.config_rel}: {exc}",
                origin="io",
                next_command=f"kalibrium config add {plan.config_rel}",
            ) from exc
    if not refs:
        refs = config_dataset_refs(config)
    if not refs:
        raise RemoteError(
            "no dataset reference: pass --datasets role=ref or set data.<role> "
            "in the config",
            origin="tool",
            next_command="kalibrium colab run --help",
        )
    versions = resolve_versions(store, refs)
    next_command = f"kalibrium colab run {options.entry}"
    if plan.folder is None and options.experiment:
        next_command += f" --experiment {options.experiment}"
    next_command += f" {render_datasets_arg(refs)} --confirm-no-client-data"
    guard_reasons = guard_datasets(root, versions, options.confirm, next_command)
    require_auth()

    session = _session_name(root.name, plan.experiment)
    job = "train"
    remote = f"{REMOTE_ROOT}/{session}"
    project = f"{remote}/project"
    usage_before = usage_safe()
    workspace = Path(tempfile.mkdtemp(prefix="ml-colab-"))
    created = False
    released = False
    started_at = time.monotonic()
    try:
        bundle = build_bundle(store, plan, versions, workspace)
        _note(
            f"bundle {bundle.path.name}: {bundle.files} files, {_human_bytes(bundle.bytes)}"
        )
        new_session(session, options.gpu, options.tpu, options.high_mem)
        created = True
        # Credits are metered from the moment the runtime exists, not from the
        # local bundle build: the wall time must match what the balance shows.
        started_at = time.monotonic()
        _note(f"session {session} provisioned")
        live = session_status(session, live=True)
        accelerator = _accelerator_label(live, options.gpu or options.tpu or "CPU")
        push_file(bundle.path, f"{remote}/bundle.tar.gz", session)
        _note(f"bundle pushed to {remote}/bundle.tar.gz")

        bootstrap = (
            f"mkdir -p {shlex.quote(remote)} && "
            f"tar -xzf {shlex.quote(remote)}/bundle.tar.gz -C {shlex.quote(remote)} && "
            f"cd {shlex.quote(project)} && "
            "(command -v uv >/dev/null 2>&1 || python -m pip install -q uv) && "
            f"uv pip install --system --no-deps {shlex.quote(remote)}/dist/{bundle.wheel.name} && "
            f"uv pip install --system -r {shlex.quote(remote)}/requirements.txt"
        )
        exec_shell(session, bootstrap, timeout=1800)
        _note("kalibrium wheel installed on the runtime")

        invocation = " ".join(
            shlex.quote(part)
            for part in ["python", plan.remote_script, *plan.remote_args]
        )
        command = f"ML_EXECUTOR=colab ML_REMOTE_RUN=1 PYTHONUNBUFFERED=1 {invocation}"
        job_start(session, job, command, cwd=project)
        _note(f"job {job} started in {project}")

        state = {
            "session": session,
            "job": job,
            "experiment": plan.experiment,
            "entry": plan.entry,
            "remote": remote,
            "project": project,
            "run_id": None,
            "created_at": now_iso(),
            "gpu": options.gpu,
            "tpu": options.tpu,
            "high_mem": options.high_mem,
            "detached": bool(options.detach),
        }
        write_state(root, state)

        if options.detach:
            return {
                "status": "detached",
                "session": session,
                "job": job,
                "experiment": plan.experiment,
                "entry": plan.entry,
                "accelerator": accelerator,
                "session_released": False,
                "compute_units_before": usage_before.get("balance_units"),
                "next": [
                    f"kalibrium colab status {session}",
                    f"kalibrium colab logs {session} --follow",
                    f"kalibrium colab pull {session}",
                    f"kalibrium colab stop {session}",
                ],
            }

        outcome = wait_for_job(session, job, options.timeout)
        wall_seconds = round(time.monotonic() - started_at, 1)
        exit_code = outcome.get("exit_code")
        if exit_code not in (0, None):
            tail = job_logs(session, job, lines=60)
            raise RemoteError(
                f"the remote job exited {exit_code}; last log lines:\n{tail}",
                origin="remote",
                next_command=f"kalibrium colab logs {session} --lines 200",
            )

        remote_run_info = latest_remote_run(session, project, plan.experiment)
        remote_run_id = str(remote_run_info["run_id"])
        incomplete = str(remote_run_info.get("status") or "") == "running"
        if incomplete:
            _note(
                f"the remote run {remote_run_id} is still 'running': the script did not "
                "close its Tracker; the bundle is imported as it stands"
            )
        export_path = f"{remote}/artifacts/run_bundle.tar.gz"
        _remote_call(
            session,
            project,
            f"export --run {shlex.quote(remote_run_id)} --out {shlex.quote(export_path)}",
            timeout=900,
        )
        local_bundle = workspace / "run_bundle.tar.gz"
        pull_file(export_path, local_bundle, session)
        _note(f"run bundle pulled ({_human_bytes(local_bundle.stat().st_size)})")
        merged = import_run(store, local_bundle)
        local_run_id = merged["run"]["id"]

        usage_after = usage_safe()
        units = _units_used(usage_before, usage_after)
        tags = {
            "executor": "colab",
            "accelerator": accelerator,
            "colab_session": session,
            "colab_job": job,
            "colab_project": project,
            "colab_entry": plan.entry,
            "colab_remote_run": remote_run_id,
            "colab_bundle_sha256": str(merged.get("sha256") or ""),
            "wall_seconds": f"{wall_seconds:.1f}",
            "compute_units": "unknown" if units is None else f"{units:.4f}",
            "compute_units_before": str(usage_before.get("balance_units")),
            "compute_units_after": str(usage_after.get("balance_units")),
        }
        if incomplete:
            tags["colab_incomplete"] = "true"
        for key, value in tags.items():
            store.set_tag(local_run_id, key, value)
        state["run_id"] = local_run_id
        write_state(root, state)

        if not options.keep:
            try:
                released = bool(stop_session(session).get("released"))
            except RemoteError as exc:
                raise RemoteError(
                    f"the run {local_run_id} was imported, but the runtime could not "
                    f"be released ({exc.message}); it may still bill",
                    origin="driver",
                    next_command=f"{GPU_CLI_PREFIX} purge  # then kalibrium colab stop {session}",
                ) from exc
            _note(f"session {session} released: {released}")
    except Exception:
        if created and not options.detach and not options.keep:
            stop_safe(session)
        raise
    finally:
        shutil.rmtree(workspace, ignore_errors=True)

    return {
        "status": "ok",
        "run": merged["run"],
        "local_run": local_run_id,
        "remote_run": remote_run_id,
        "session": session,
        "job": job,
        "accelerator": accelerator,
        "entry": plan.entry,
        "experiment": plan.experiment,
        "datasets": merged["datasets"],
        "config": merged["config"],
        "checkpoints": merged["checkpoints"],
        "aliases_set": merged["aliases_set"],
        "aliases_skipped": merged["aliases_skipped"],
        "wall_seconds": wall_seconds,
        "compute_units_used": units,
        "compute_units_before": usage_before.get("balance_units"),
        "compute_units_after": usage_after.get("balance_units"),
        "session_released": released,
        "kept": bool(options.keep),
        "guard": guard_reasons,
        "bundle": {
            "files": bundle.files,
            "bytes": bundle.bytes,
            "wheel": bundle.wheel.name,
            "requirements": bundle.requirements,
        },
        "imported_run_bundle": merged["bundle"],
        "next": f"kalibrium run show {local_run_id}",
    }


def render_datasets_arg(refs: dict[str, str]) -> str:
    """Render dataset refs back into the exact ``--datasets`` argument."""
    return "--datasets " + ",".join(f"{role}={ref}" for role, ref in refs.items())


def _units_used(before: dict[str, Any], after: dict[str, Any]) -> float | None:
    start = before.get("balance_units")
    end = after.get("balance_units")
    if start is None or end is None:
        return None
    return round(max(0.0, float(start) - float(end)), 4)


# ---------------------------------------------------------------------------
# follow-up commands
# ---------------------------------------------------------------------------
def status(store: Store, ref: str, live: bool = True) -> dict[str, Any]:
    """Report a local run and the state of the Colab runtime that produced it."""
    coordinates = _session_and_job(store, ref)
    session = str(coordinates["session"])
    payload: dict[str, Any] = {
        "session": session,
        "job": coordinates.get("job"),
        "experiment": coordinates.get("experiment"),
        "remote_project": coordinates.get("remote") or coordinates.get("project"),
    }
    if coordinates.get("run_id"):
        run = store.get_run(str(coordinates["run_id"]))
        payload["run"] = {
            "id": run.id,
            "experiment": run.experiment,
            "status": str(run.status),
            "run_dir": run.run_dir,
            "tags": run.tags,
        }
        payload["metrics"] = len(run.metrics)
        payload["checkpoints"] = len(run.checkpoints)
    try:
        payload["session_status"] = session_status(session, live=live)
    except RemoteError as exc:
        payload["session_status"] = {"error": exc.message}
    if coordinates.get("job"):
        try:
            payload["job_status"] = job_status(session, str(coordinates["job"]))
        except RemoteError as exc:
            payload["job_status"] = {"error": exc.message}
    return payload


def logs(
    store: Store, ref: str, follow: bool = False, lines: int = 200
) -> dict[str, Any] | int:
    """Read a run's remote log; ``follow`` streams until the job ends."""
    coordinates = _session_and_job(store, ref)
    session = str(coordinates["session"])
    job = str(coordinates["job"])
    if follow:
        return _stream(
            [
                "job",
                "logs",
                "--session",
                session,
                "--name",
                job,
                "--follow",
                "--lines",
                str(lines),
            ]
        )
    return {
        "session": session,
        "job": job,
        "text": job_logs(session, job, lines=lines),
    }


def pull(store: Store, ref: str, keep: bool = False) -> dict[str, Any]:
    """Collect a detached run: wait, export on the runtime, pull, import, release."""
    coordinates = _session_and_job(store, ref)
    session = str(coordinates["session"])
    job = str(coordinates["job"])
    remote = str(coordinates.get("remote") or "")
    project = str(coordinates.get("project") or f"{remote}/project")
    experiment = str(coordinates.get("experiment") or "")
    if not remote or not experiment:
        raise RemoteError(
            "this session record has no remote project path or experiment; it was "
            "not written by `kalibrium colab run`",
            origin="tool",
            next_command="kalibrium colab status --help",
        )
    outcome = job_status(session, job)
    if outcome.get("running"):
        raise RemoteError(
            f"job {job} is still running; follow it with `kalibrium colab logs {session} --follow`",
            origin="remote",
            next_command=f"kalibrium colab logs {session} --follow",
        )
    if outcome.get("exit_code") not in (0, None):
        tail = job_logs(session, job, lines=60)
        raise RemoteError(
            f"job {job} exited {outcome.get('exit_code')}; last log lines:\n{tail}",
            origin="remote",
            next_command=f"kalibrium colab stop {session}",
        )
    remote_run_info = latest_remote_run(session, project, experiment)
    remote_run_id = str(remote_run_info["run_id"])
    incomplete = str(remote_run_info.get("status") or "") == "running"
    if incomplete:
        _note(
            f"the remote run {remote_run_id} is still 'running'; importing it as it stands"
        )
    export_path = f"{remote}/artifacts/run_bundle.tar.gz"
    workspace = Path(tempfile.mkdtemp(prefix="ml-colab-pull-"))
    released = False
    try:
        _remote_call(
            session,
            project,
            f"export --run {shlex.quote(remote_run_id)} --out {shlex.quote(export_path)}",
            timeout=900,
        )
        local_bundle = workspace / "run_bundle.tar.gz"
        pull_file(export_path, local_bundle, session)
        merged = import_run(store, local_bundle)
        local_run_id = merged["run"]["id"]
        usage_after = usage_safe()
        tags = {
            "executor": "colab",
            "colab_session": session,
            "colab_job": job,
            "colab_project": project,
            "colab_remote_run": remote_run_id,
        }
        if incomplete:
            tags["colab_incomplete"] = "true"
        for key, value in tags.items():
            store.set_tag(local_run_id, key, value)
        coordinates["run_id"] = local_run_id
        write_state(store.root, coordinates)
        if not keep:
            released = bool(stop_session(session).get("released"))
    except Exception:
        if not keep:
            stop_safe(session)
        raise
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    return {
        "status": "ok",
        "run": merged["run"],
        "remote_run": remote_run_id,
        "session": session,
        "session_released": released,
        "checkpoints": merged["checkpoints"],
        "compute_units_after": usage_after.get("balance_units"),
        "next": f"kalibrium run show {local_run_id}",
    }


def stop(store: Store, session: str) -> dict[str, Any]:
    """Release a runtime by session name, and say whether the server let it go."""
    payload = stop_session(session)
    state = find_state(store.root, session)
    if state is not None:
        state["released"] = bool(payload.get("released"))
        write_state(store.root, state)
    return {"status": "ok", **payload}


# ---------------------------------------------------------------------------
# remote entry point (runs on the Colab VM)
# ---------------------------------------------------------------------------
def _print_payload(payload: dict[str, Any]) -> None:
    print(PAYLOAD_MARKER)
    print(toon_encode(payload))
    print(PAYLOAD_END)


def latest_run_payload(store: Store, experiment: str) -> dict[str, Any]:
    """Return the newest run of one experiment, whatever its status.

    The newest row is the run the job just wrote. Preferring an older *finished*
    row would export the wrong run when the script failed to close its Tracker,
    so the status is reported as-is and the caller decides what to warn about.
    """
    rows = store.list_runs(experiment=experiment, limit=10)
    chosen = (rows or [None])[0]
    if chosen is None:
        return {
            "run_id": None,
            "experiment": experiment,
            "reason": "no run in this store",
        }
    return {
        "run_id": chosen["id"],
        "experiment": chosen["experiment"],
        "name": chosen["name"],
        "status": chosen["status"],
        "started_at": chosen["started_at"],
    }


def _remote_main(argv: Sequence[str]) -> int:
    """Entry point executed on the runtime: ``python -m kalibrium.remote_colab``."""
    parser = argparse.ArgumentParser(prog="python -m kalibrium.remote_colab")
    parser.add_argument(
        "--project", default=".", help="Project root (default: current folder)"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    latest = sub.add_parser("latest-run", help="Newest run of one experiment")
    latest.add_argument("--experiment", required=True)
    export = sub.add_parser("export", help="Export one run as a bundle")
    export.add_argument("--run", required=True)
    export.add_argument("--out", required=True)
    args = parser.parse_args(list(argv))

    store = Store.open(Path(args.project))
    if args.command == "latest-run":
        _print_payload(latest_run_payload(store, args.experiment))
        return 0
    payload = export_run(store, args.run, args.out)
    _print_payload(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(_remote_main(sys.argv[1:]))
