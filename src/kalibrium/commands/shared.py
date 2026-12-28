"""Shared CLI helpers: TOON output, error classification, path and table validation."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn

from kalibrium import layout
from kalibrium._toon import render_data_as_toon, toon_encode
from kalibrium.store import ProjectNotFound, Store, find_root

_LOWER_IS_BETTER = {
    "mae",
    "mape",
    "mare",
    "rmse",
    "loss",
    "log_loss",
    "brier",
    "ece",
    "ece_top",
    "ece_classwise",
    "mce",
    "winkler",
    "pinball",
    "pinball_mean",
    "crps",
    "bias",
}


class CliError(RuntimeError):
    """A failure with a known origin and a known next command."""

    def __init__(
        self, message: str, origin: str = "tool", next_command: str = "kalibrium --help"
    ) -> None:
        super().__init__(message)
        self.message = message
        self.origin = origin
        self.next_command = next_command


def _fail(
    message: str, origin: str = "tool", next_command: str = "kalibrium --help"
) -> NoReturn:
    """Raise a CLI error that the entry point renders in the fleet format."""
    raise CliError(message, origin=origin, next_command=next_command)


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def _origin_of(exc: BaseException) -> str:
    """Classify an exception on the layer that raised it."""
    if isinstance(exc, CliError):
        return exc.origin
    if isinstance(exc, sqlite3.Error):
        return "db"
    if isinstance(exc, ProjectNotFound):
        return "tool"
    if isinstance(
        exc, (FileNotFoundError, PermissionError, IsADirectoryError, OSError)
    ):
        return "io"
    return "tool"


def _next_for(exc: BaseException) -> str:
    if isinstance(exc, CliError):
        return exc.next_command
    if isinstance(exc, ProjectNotFound):
        return "kalibrium init <dir>"
    return "kalibrium --help"


def _clean(value: Any) -> Any:
    """Convert numpy/polars scalars to TOON-friendly Python values."""
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bool):
        return value
    try:
        import numpy as np

        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            number = float(value)
            return number if math.isfinite(number) else None
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        pass
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None:
        return None
    if isinstance(value, (int, str)):
        return value
    try:
        if value is not None and value != value:  # NaN
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "model_dump"):
        return _clean(value.model_dump(mode="json"))
    return str(value)


def _emit(obj: dict[str, Any]) -> None:
    """Print one TOON document."""
    print(toon_encode(_clean(obj)))


def _metric_lower_is_better(name: str) -> bool:
    """Heuristic direction for a metric name: losses down, scores up."""
    lowered = name.lower()
    if lowered in _LOWER_IS_BETTER:
        return True
    return any(
        token in lowered
        for token in (
            "loss",
            "error",
            "winkler",
            "pinball",
            "ece",
            "mce",
            "brier",
            "crps",
        )
    )


def _json_list(value: Any) -> Any:
    """Decode a JSON list stored in SQLite for display."""
    import json

    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return value
        return parsed if isinstance(parsed, list) else value
    return value


def _cell(value: Any) -> Any:
    """Render a table cell: lists join, NaN and None become empty."""
    cleaned = _clean(value)
    if cleaned is None:
        return ""
    if isinstance(cleaned, list):
        return ",".join(str(item) for item in cleaned)
    if isinstance(cleaned, dict):
        return str(cleaned)
    return cleaned


def _table(columns: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    """Print one TOON table."""
    safe_rows = [{column: _cell(row.get(column)) for column in columns} for row in rows]
    print(render_data_as_toon(list(columns), safe_rows))


def _split_list(value: str | None) -> list[str]:
    return [part.strip() for part in (value or "").split(",") if part.strip()]


def _parse_labels(value: str | None) -> list[Any] | None:
    """Parse ``1,2,3`` as ints and ``a,b`` as strings."""
    tokens = _split_list(value)
    if not tokens:
        return None
    try:
        return [int(token) for token in tokens]
    except ValueError:
        return tokens


def _float_list(value: str | None, name: str) -> list[float]:
    tokens = _split_list(value)
    if not tokens:
        _fail(f"--{name} must list at least one number", next_command="kalibrium --help")
    try:
        return [float(token) for token in tokens]
    except ValueError as exc:
        _fail(
            f"--{name} must be a comma-separated list of numbers: {exc}",
            next_command="kalibrium --help",
        )


def _store() -> Store:
    try:
        return Store.open()
    except ProjectNotFound as exc:
        _fail(str(exc), origin="tool", next_command="kalibrium init <dir> && cd <dir>")


def _optional_store() -> Store | None:
    try:
        return _store()
    except (CliError, ProjectNotFound):
        return None


def _read_csv(path: Path) -> Any:
    from kalibrium import datasets

    if not path.exists():
        _fail(f"file not found: {path}", origin="io", next_command="kalibrium data list")
    try:
        return datasets.read_table(path)
    except (ValueError, OSError) as exc:
        _fail(str(exc), origin="io", next_command=f"kalibrium data add <name> {path}")


def _require_columns(
    frame: Any, columns: Sequence[str | None], command: str
) -> list[str]:
    wanted = [column for column in columns if column]
    missing = [column for column in wanted if column not in frame.columns]
    if missing:
        _fail(
            f"missing column(s) {missing}; file has {list(frame.columns)}",
            next_command=f"{command} --help",
        )
    return wanted


def _matrix(
    frame: Any, columns: Sequence[str], command: str, *, allow_nan: bool = False
) -> Any:
    import numpy as np

    _require_columns(frame, columns, command)
    try:
        matrix = frame.select(list(columns)).to_numpy().astype(float)
    except (TypeError, ValueError) as exc:
        _fail(
            f"probability columns must be numeric: {exc}",
            next_command=f"{command} --help",
        )
    if allow_nan:
        if np.isinf(matrix).any():
            _fail(
                "probability columns contain infinite values",
                next_command=f"{command} --help",
            )
    elif not np.all(np.isfinite(matrix)):
        _fail(
            "probability columns contain NaN or infinite values",
            next_command=f"{command} --help",
        )
    return matrix


def _figure_path(kind: str, out: Path | None, experiment: str | None = None) -> Path:
    if out is not None:
        return Path(out).expanduser().resolve()
    try:
        root = find_root()
    except ProjectNotFound:
        root = Path.cwd()
    if experiment:
        base = layout.graphs_dir(root, experiment)
    else:
        base = root / "graphs"
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return (base / f"{kind}_{stamp}.png").resolve()


def _save_figure(
    fig: Any, kind: str, out: Path | None, experiment: str | None = None
) -> None:
    from kalibrium import plots

    target = _figure_path(kind, out, experiment)
    try:
        written = plots.save_figure(fig, target)
    except OSError as exc:
        _fail(
            f"cannot write figure: {exc}",
            origin="io",
            next_command="kalibrium plot --help",
        )
    finally:
        try:
            import matplotlib.pyplot as plt

            plt.close(fig)
        except Exception:  # pragma: no cover - closing must never mask the result
            pass
    _emit(
        {
            "status": "ok",
            "kind": kind,
            "experiment": experiment,
            "path": str(written),
            "bytes": written.stat().st_size,
        }
    )


def _plots() -> Any:
    """Import matplotlib lazily with the Agg backend, then the chart module."""
    import matplotlib as mpl

    mpl.use("Agg")
    from kalibrium import plots

    return plots


def _hub_call(func: Any, *args: Any, **kwargs: Any) -> Any:
    """Run one hub function and map its failure onto the fleet error contract."""
    from kalibrium import hub as hub_ops

    try:
        return func(*args, **kwargs)
    except hub_ops.HubUnavailableError as exc:
        _fail(str(exc), origin="tool", next_command=hub_ops.ENABLE_EXTRA)
    except hub_ops.GuardRefusedError as exc:
        _fail(str(exc), origin="tool", next_command=exc.next_command)
    except hub_ops.HubError as exc:
        _fail(str(exc), origin="api", next_command=exc.next_command)
    except KeyError as exc:
        _fail(str(exc).strip("'\""), origin="tool", next_command="kalibrium data list")
    except Exception as exc:
        # A missing token is a LOCAL configuration problem, not a Hub API
        # failure. `vault-cli run` only injects a binding, it does not create
        # one, so the hint checks for the binding first: no binding -> bind
        # step; binding present -> the run line. Never echo a token.
        if type(exc).__name__ == "LocalTokenNotFoundError":
            hint, next_command = hub_ops.token_setup()
            _fail(
                "no Hugging Face token found: kalibrium reads it from HF_TOKEN / "
                f"HUGGING_FACE_HUB_TOKEN or ~/.cache/huggingface/token; {hint}",
                origin="tool",
                next_command=next_command,
            )
        module = type(exc).__module__ or ""
        origin = "api" if module.startswith("huggingface_hub") else _origin_of(exc)
        next_command = "kalibrium hub probe" if origin == "api" else _next_for(exc)
        _fail(str(exc), origin=origin, next_command=next_command)


def _remote_call(func: Any, *args: Any, **kwargs: Any) -> Any:
    """Run one remote_colab function and map its failure onto the fleet contract."""
    from kalibrium import remote_colab

    try:
        return func(*args, **kwargs)
    except remote_colab.GuardRefusedError as exc:
        _fail(exc.message, origin=exc.origin, next_command=exc.next_command)
    except remote_colab.RemoteError as exc:
        _fail(exc.message, origin=exc.origin, next_command=exc.next_command)
    except KeyError as exc:
        _fail(str(exc).strip("'\""), origin="tool", next_command="kalibrium run list")
    except Exception as exc:
        _fail(str(exc), origin=_origin_of(exc), next_command=_next_for(exc))
