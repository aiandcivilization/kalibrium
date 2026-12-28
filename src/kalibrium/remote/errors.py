"""Shared imports, constants, and exception helpers for remote Colab runs."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kalibrium import _toon as toon_query
from kalibrium import configs, layout
from kalibrium._toon import toon_encode
from kalibrium.hashing import file_sha256
from kalibrium.ontology import MetricValue
from kalibrium.store import Store, now_iso

if TYPE_CHECKING:
    from collections.abc import Sequence

    from kalibrium.ontology import DatasetVersion

GPU_CLI = "gpu-cli"
PROVIDER_ARGS: tuple[str, ...] = ("--provider", "colab")
GPU_CLI_PREFIX = "gpu-cli --provider colab"
DEFAULT_TIMEOUT = 7200.0
POLL_SECONDS = 5.0
REMOTE_ROOT = "/content/ml_remote"
PAYLOAD_MARKER = "__ML_CLI_PAYLOAD__"
PAYLOAD_END = "__ML_CLI_END__"

BUNDLE_FORMAT = "kalibrium-run-bundle"
COLAB_BUNDLE_FORMAT = "kalibrium-colab-bundle"
BUNDLE_VERSION = 1

SENSITIVE_PATH_TOKENS = ("etudes", "flux")
TEXT_DTYPES = {"object", "string", "str", "text"}
ROLES = ("train", "valid", "test", "calib")

#: The wheel must be installed with ``--no-deps``: its metadata requires the
#: fleet's path-installed ``cli-common``, which no registry can resolve. The
#: training path never imports ``cli_common``, so an explicit requirement list
#: is both sufficient and deterministic.
CORE_REQUIREMENTS = (
    "numpy",
    "polars",
    "pyarrow",
    "pydantic>=2.7",
    "python-toon",
    "pyyaml",
    "scikit-learn",
    "scipy",
)
UNRESOLVABLE_REQUIREMENTS = {"cli-common", "kalibrium", "kalibrium"}

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "build",
    "dist",
    ".ruff_cache",
    ".mypy_cache",
}
SKIP_SUFFIXES = {".pyc", ".pyo"}

GPU_KEYS = ("T4", "L4", "G4", "A100", "H100")
TPU_KEYS = ("v5e1", "v6e1")


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------
class RemoteError(RuntimeError):
    """A remote operation failed, with the layer that raised it and the next move."""

    def __init__(
        self,
        message: str,
        origin: str = "tool",
        next_command: str = "kalibrium colab --help",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.origin = origin
        self.next_command = next_command


class GuardRefusedError(RemoteError):
    """The confidentiality guard refused to send client data to Google."""


def _note(text: str) -> None:
    """Write one progress line to stderr; stdout stays reserved for TOON."""
    print(f"[colab] {text}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _utc_stamp() -> str:
    return datetime.now(tz=UTC).strftime("%Y%m%d-%H%M%S")


def _slug(value: str, limit: int = 18) -> str:
    """Lower-case alphanumeric-dash slug usable in a Colab session name."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return (cleaned or "ml")[:limit].strip("-") or "ml"


def _safe_name(value: str) -> str:
    """Make an experiment name safe for the checkpoint symlink names."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")
    return cleaned or "experiment"


def _abs(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path)


def _rel(root: Path, path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _human_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}GB"


# ---------------------------------------------------------------------------
# gpu-cli (--provider colab) driver

__all__ = [
    "Any",
    "BUNDLE_FORMAT",
    "BUNDLE_VERSION",
    "COLAB_BUNDLE_FORMAT",
    "CORE_REQUIREMENTS",
    "DEFAULT_TIMEOUT",
    "GPU_CLI",
    "GPU_CLI_PREFIX",
    "GPU_KEYS",
    "GuardRefusedError",
    "MetricValue",
    "PAYLOAD_END",
    "PAYLOAD_MARKER",
    "POLL_SECONDS",
    "PROVIDER_ARGS",
    "Path",
    "REMOTE_ROOT",
    "ROLES",
    "RemoteError",
    "SENSITIVE_PATH_TOKENS",
    "SKIP_DIRS",
    "SKIP_SUFFIXES",
    "Store",
    "TEXT_DTYPES",
    "TPU_KEYS",
    "TYPE_CHECKING",
    "UNRESOLVABLE_REQUIREMENTS",
    "UTC",
    "_abs",
    "_human_bytes",
    "_note",
    "_rel",
    "_safe_name",
    "_slug",
    "_utc_stamp",
    "argparse",
    "configs",
    "dataclass",
    "datetime",
    "field",
    "file_sha256",
    "json",
    "layout",
    "now_iso",
    "os",
    "re",
    "shlex",
    "shutil",
    "sqlite3",
    "subprocess",
    "sys",
    "tarfile",
    "tempfile",
    "time",
    "tomllib",
    "toon_encode",
    "toon_query",
    "uuid",
]
