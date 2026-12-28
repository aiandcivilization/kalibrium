"""Subprocess wrapper around ``gpu-cli --provider colab``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kalibrium.remote.errors import *  # noqa: F403

if TYPE_CHECKING:
    from collections.abc import Sequence


# ---------------------------------------------------------------------------
def colab_binary() -> str:
    """Return the absolute path of ``gpu-cli``, or refuse with the fix.

    Purpose: Route all Colab transport through the canonical ``gpu-cli``
    entrypoint instead of the deprecated ``colab-cli`` alias.
    """
    found = shutil.which(GPU_CLI)
    if found:
        return found
    raise RemoteError(
        f"{GPU_CLI} is not on PATH; it ships with the fleet CLI",
        origin="driver",
        next_command="harness tool update gpu-cli",
    )


def _gpu_cli_cmd(args: Sequence[str]) -> list[str]:
    """Build the full ``gpu-cli --provider colab <args>`` command vector."""
    return [colab_binary(), *PROVIDER_ARGS, *args]


def _run(
    args: Sequence[str], timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
    """Run one ``gpu-cli --provider colab`` command and capture its output."""
    command = _gpu_cli_cmd(args)
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RemoteError(
            f"`{' '.join(args)}` did not answer within {timeout:.0f}s",
            origin="driver",
            next_command=f"{GPU_CLI_PREFIX} {args[0]} --help",
        ) from exc
    except OSError as exc:
        raise RemoteError(
            f"cannot spawn {GPU_CLI}: {exc}",
            origin="driver",
            next_command="harness tool update gpu-cli",
        ) from exc


def _decode(text: str) -> Any:
    """Decode a TOON payload, tolerating the plain sentences gpu-cli prints."""
    stripped = text.strip()
    if not stripped:
        return {}
    if stripped.startswith("no session"):
        return []
    try:
        return toon_query.loads(stripped)
    except ValueError:
        return {"text": stripped}


def _payload(
    args: Sequence[str],
    timeout: float | None = None,
    next_command: str | None = None,
) -> Any:
    """Run ``gpu-cli --provider colab`` and decode its TOON answer; keep the full error body."""
    completed = _run(args, timeout=timeout)
    if completed.returncode != 0:
        body = "\n".join(
            part for part in (completed.stdout, completed.stderr) if part.strip()
        )
        raise RemoteError(
            f"`{GPU_CLI_PREFIX} {' '.join(args)}` exited {completed.returncode}: {body.strip()}",
            origin="driver",
            next_command=next_command or f"{GPU_CLI_PREFIX} {args[0]} --help",
        )
    return _decode(completed.stdout)


def _stream(args: Sequence[str]) -> int:
    """Run ``gpu-cli --provider colab`` attached to this terminal (used by ``--follow``)."""
    try:
        return subprocess.call(_gpu_cli_cmd(args))
    except OSError as exc:
        raise RemoteError(
            f"cannot spawn {GPU_CLI}: {exc}",
            origin="driver",
            next_command="harness tool update gpu-cli",
        ) from exc


def token_path() -> Path:
    """Location of the OAuth token cached by the official client."""
    return Path.home() / ".config" / "colab-cli" / "token.json"


def auth_state() -> dict[str, Any]:
    """Report whether an OAuth token is cached; the token value is never read."""
    path = token_path()
    present = path.is_file() and path.stat().st_size > 0
    return {
        "authenticated": present,
        "token_path": str(path),
        "next_command": None if present else "colab --auth=oauth2 usage",
    }


def require_auth() -> None:
    """Refuse before provisioning anything when the account is not authorized."""
    state = auth_state()
    if not state["authenticated"]:
        raise RemoteError(
            "no OAuth token cached for the official Colab client; a browser "
            "authorization is required once",
            origin="driver",
            next_command="colab --auth=oauth2 usage",
        )


def usage() -> dict[str, Any]:
    """Read the compute-unit balance and the live burn rate."""
    payload = _payload(["usage"], timeout=180, next_command="colab --auth=oauth2 usage")
    return {
        "available": payload.get("balance_units") is not None,
        "balance_units": payload.get("balance_units"),
        "rate_units_per_hour": payload.get("rate_units_per_hour"),
        "raw": payload.get("raw"),
    }


def usage_safe() -> dict[str, Any]:
    """Read the balance without aborting the run when the meter is unreachable."""
    try:
        return usage()
    except RemoteError as exc:
        return {"available": False, "balance_units": None, "error": exc.message}


def sessions() -> list[dict[str, Any]]:
    """List the sessions the account still holds."""
    payload = _payload(
        ["sessions"], timeout=180, next_command="colab --auth=oauth2 usage"
    )
    return payload if isinstance(payload, list) else []


def session_status(session: str, live: bool = False) -> dict[str, Any]:
    """Read one session; ``live`` probes the real hardware on the VM."""
    args = ["status", "--session", session]
    if live:
        args.append("--live")
    payload = _payload(args, timeout=600 if live else 180)
    return (
        payload if isinstance(payload, dict) else {"session": session, "text": payload}
    )


def stop_session(session: str) -> dict[str, Any]:
    """Release a runtime and verify the server let it go."""
    payload = _payload(
        ["stop", "--session", session],
        timeout=300,
        next_command=f"{GPU_CLI_PREFIX} purge",
    )
    return (
        payload
        if isinstance(payload, dict)
        else {"session": session, "released": False}
    )


def stop_safe(session: str) -> dict[str, Any]:
    """Release a runtime without masking the failure that triggered the release."""
    try:
        return stop_session(session)
    except RemoteError as exc:
        _note(f"could not release session {session}: {exc.message}")
        return {"session": session, "released": False, "error": exc.message}


def new_session(
    session: str,
    gpu: str | None = None,
    tpu: str | None = None,
    high_mem: bool = False,
) -> dict[str, Any]:
    """Provision a runtime; it meters credits until it is released."""
    args = ["new", "--session", session]
    if gpu:
        args += ["--gpu", gpu]
    if tpu:
        args += ["--tpu", tpu]
    if high_mem:
        args += ["--high-mem"]
    # No driver timeout: the Colab assignment endpoint can take a long time to
    # answer, and killing the request only makes the next attempt start over.
    args += ["--timeout", "0"]
    payload = _payload(args, timeout=None, next_command=f"{GPU_CLI_PREFIX} gpus")
    return payload if isinstance(payload, dict) else {"session": session}


def push_file(local: Path, remote: str, session: str) -> dict[str, Any]:
    """Upload one local file to the runtime."""
    payload = _payload(
        [
            "push",
            "--local-path",
            str(local),
            "--remote-path",
            remote,
            "--session",
            session,
        ],
        timeout=3600,
        next_command=f"{GPU_CLI_PREFIX} push --help",
    )
    return payload if isinstance(payload, dict) else {"remote": remote}


def pull_file(remote: str, local: Path, session: str) -> dict[str, Any]:
    """Download one remote file to the local path."""
    local.parent.mkdir(parents=True, exist_ok=True)
    payload = _payload(
        [
            "pull",
            "--remote-path",
            remote,
            "--local-path",
            str(local),
            "--session",
            session,
        ],
        timeout=3600,
        next_command=f"{GPU_CLI_PREFIX} pull --help",
    )
    return payload if isinstance(payload, dict) else {"local": str(local)}


def exec_shell(session: str, command: str, timeout: float = 600.0) -> str:
    """Run a shell command on the runtime and return its stdout."""
    completed = _run(
        [
            "exec",
            "--session",
            session,
            "--cmd",
            command,
            "--timeout",
            str(int(timeout)),
        ],
        timeout=timeout + 120,
    )
    if completed.returncode != 0:
        body = "\n".join(
            part for part in (completed.stdout, completed.stderr) if part.strip()
        )
        raise RemoteError(
            f"the remote command exited {completed.returncode}: {body.strip()}",
            origin="remote",
            next_command=f"{GPU_CLI_PREFIX} logs --help",
        )
    return completed.stdout


def job_start(session: str, name: str, command: str, cwd: str) -> dict[str, Any]:
    """Launch the training as a background job that outlives the cell."""
    payload = _payload(
        [
            "job",
            "start",
            "--session",
            session,
            "--name",
            name,
            "--cmd",
            command,
            "--cwd",
            cwd,
        ],
        timeout=600,
        next_command=f"{GPU_CLI_PREFIX} job --help",
    )
    return payload if isinstance(payload, dict) else {"job": name}


def job_status(session: str, name: str) -> dict[str, Any]:
    """Read a job's state without its log (the log is a separate call)."""
    payload = _payload(
        ["job", "status", "--session", session, "--name", name, "--tail", "0"],
        timeout=180,
        next_command=f"{GPU_CLI_PREFIX} job --help",
    )
    return payload if isinstance(payload, dict) else {"job": name}


def job_logs(session: str, name: str, lines: int = 60) -> str:
    """Return the last lines of a job's log."""
    completed = _run(
        [
            "job",
            "logs",
            "--session",
            session,
            "--name",
            name,
            "--lines",
            str(int(lines)),
        ],
        timeout=180,
    )
    if completed.returncode != 0:
        body = "\n".join(
            part for part in (completed.stdout, completed.stderr) if part.strip()
        )
        raise RemoteError(
            f"cannot read the log of job {name}: {body.strip()}",
            origin="driver",
            next_command=f"{GPU_CLI_PREFIX} job logs --name {name} --session {session} --lines {lines}",
        )
    return completed.stdout.strip()


def job_stop(session: str, name: str) -> None:
    """Kill a background job that overran its deadline."""
    _payload(
        ["job", "stop", "--session", session, "--name", name],
        timeout=180,
        next_command=f"{GPU_CLI_PREFIX} job --help",
    )
