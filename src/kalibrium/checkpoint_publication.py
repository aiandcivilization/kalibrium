"""Release policy for publishing one ML checkpoint to the Hugging Face Hub.

The class is the single owner of checkpoint selection, resume-state file
filtering, manifest generation, superseded-folder pruning and history squashing.
The Hub client stays an outer adapter; no CLI or provider framework lives here.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kalibrium.hashing import file_sha256

if TYPE_CHECKING:
    from huggingface_hub import HfApi

MANIFEST_NAME = "MANIFEST.sha256"
RESUME_STATE_IGNORES: tuple[str, ...] = (
    "optimizer.pt",
    "optimizer.bin",
    "scheduler.pt",
    "rng_state*.pth",
    "scaler.pt",
    "zero_to_fp32.py",
)
_MODEL_WEIGHT_FILES: tuple[str, ...] = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "tf_model.h5",
    "flax_model.msgpack",
    "adapter_model.safetensors",
    "adapter_model.bin",
)


class CheckpointPublicationError(ValueError):
    """Raised when a checkpoint cannot be selected or published safely."""


def _is_complete_checkpoint(folder: Path) -> bool:
    """Return whether a folder contains both a model config and model weights."""
    return (folder / "config.json").is_file() and any(
        (folder / name).is_file() for name in _MODEL_WEIGHT_FILES
    )


def _select_checkpoint(source: Path) -> Path:
    """Select a standalone checkpoint or Trainer's best child checkpoint."""
    if not source.is_dir():
        raise CheckpointPublicationError(f"checkpoint folder not found: {source}")
    if _is_complete_checkpoint(source):
        return source.resolve()

    state_path = source / "trainer_state.json"
    if not state_path.is_file():
        raise CheckpointPublicationError(
            f"{source} has no config.json/model weights and no trainer_state.json; "
            "pass one checkpoint folder or a Trainer checkpoint parent"
        )
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckpointPublicationError(
            f"cannot read Trainer metadata {state_path}: {exc}"
        ) from exc
    if not isinstance(state, dict):
        raise CheckpointPublicationError(
            f"Trainer metadata {state_path} must be an object"
        )

    named = state.get("best_model_checkpoint")
    step = state.get("best_global_step")
    candidate: Path
    if named:
        if not isinstance(named, str):
            raise CheckpointPublicationError("best_model_checkpoint must be a path")
        candidate = Path(named.strip())
        if not candidate.is_absolute():
            candidate = source / candidate
    elif isinstance(step, int) and not isinstance(step, bool) and step >= 0:
        candidate = source / f"checkpoint-{step}"
    else:
        raise CheckpointPublicationError(
            "trainer_state.json has neither best_model_checkpoint nor best_global_step"
        )

    selected = candidate.resolve()
    try:
        selected.relative_to(source.resolve())
    except ValueError as exc:
        raise CheckpointPublicationError(
            f"selected checkpoint {selected} is outside supplied folder {source}"
        ) from exc
    if selected == source.resolve():
        raise CheckpointPublicationError(
            "selected checkpoint resolves to the parent folder"
        )
    if not _is_complete_checkpoint(selected):
        raise CheckpointPublicationError(
            f"selected checkpoint is missing config.json or model weights: {selected}"
        )
    return selected


def _is_resume_state(path: Path) -> bool:
    """Return whether a filename holds optimizer/scheduler/RNG/scaler state."""
    return any(
        fnmatch.fnmatchcase(path.name, pattern) for pattern in RESUME_STATE_IGNORES
    )


def _digest(payload: bytes | Path) -> str:
    """Return the SHA-256 digest used by the checkpoint manifest."""
    return (
        hashlib.sha256(payload).hexdigest()
        if isinstance(payload, bytes)
        else file_sha256(payload)
    )


@dataclass(frozen=True, slots=True)
class CheckpointPublication:
    """A validated checkpoint and its explicit Hub release policy.

    Attributes:
        folder: Selected complete checkpoint directory.
        destination: Checkpoint path prefix in the model repository.
        run_text: Generated ``run.yaml`` content.
        include_resume_state: Upload optimizer/scheduler/RNG/scaler state when True.
        prune_superseded: Delete older folders from the same run in the commit.
        squash_history: Compact repository history after the publish commit.
    """

    folder: Path
    destination: str
    run_text: str
    include_resume_state: bool = False
    prune_superseded: bool = True
    squash_history: bool = True

    @classmethod
    def from_folder(
        cls,
        source: Path,
        destination_prefix: str,
        run_text: str,
        *,
        include_resume_state: bool = False,
        prune_superseded: bool = True,
        squash_history: bool = True,
    ) -> CheckpointPublication:
        """Validate and select the checkpoint before any Hub mutation.

        Args:
            source: Standalone checkpoint or Trainer checkpoint parent.
            destination_prefix: Parent path in the model repository.
            run_text: Generated ``run.yaml`` content.
            include_resume_state: Include optimizer/scheduler/RNG/scaler state for resume.
            prune_superseded: Delete older folders from the same run.
            squash_history: Compact Hub history after publishing.

        Returns:
            A publication bound to one complete checkpoint.

        Raises:
            CheckpointPublicationError: Selection or validation failed.
        """
        folder = _select_checkpoint(source)
        prefix = destination_prefix.rstrip("/")
        destination = f"{prefix}/{folder.name}" if prefix else folder.name
        return cls(
            folder=folder,
            destination=destination,
            run_text=run_text,
            include_resume_state=include_resume_state,
            prune_superseded=prune_superseded,
            squash_history=squash_history,
        )

    def payloads(self) -> dict[str, bytes | Path]:
        """Return publishable files, keeping Trainer provenance metadata.

        Optimizer/scheduler/RNG/scaler state is excluded by default;
        ``trainer_state.json`` remains in the release.

        Returns:
            Relative checkpoint paths mapped to local files or generated bytes.
        """
        uploads: dict[str, bytes | Path] = {}
        for path in sorted(item for item in self.folder.rglob("*") if item.is_file()):
            relative = path.relative_to(self.folder).as_posix()
            if relative == MANIFEST_NAME:
                continue
            if not self.include_resume_state and _is_resume_state(path):
                continue
            uploads[relative] = (
                self.run_text.encode("utf-8") if relative == "run.yaml" else path
            )
        return uploads

    def manifest(self) -> str:
        """Return the deterministic SHA-256 manifest for publishable files.

        Returns:
            Newline-terminated ``<digest>  <relative path>`` records.
        """
        lines = [
            f"{_digest(payload)}  {relative}"
            for relative, payload in sorted(self.payloads().items())
        ]
        return "\n".join(lines) + "\n"

    def file_entries(self) -> list[dict[str, Any]]:
        """Return the existing CLI output rows for files in this publication.

        Returns:
            Repository path and byte-size mappings, including the manifest.
        """
        files: list[dict[str, Any]] = []
        for relative, payload in sorted(self.payloads().items()):
            size = (
                len(payload) if isinstance(payload, bytes) else payload.stat().st_size
            )
            files.append({"path": f"{self.destination}/{relative}", "bytes": size})
        manifest_size = len(self.manifest().encode("utf-8"))
        files.append(
            {"path": f"{self.destination}/{MANIFEST_NAME}", "bytes": manifest_size}
        )
        return files

    def superseded_folders(
        self,
        existing_entries: Sequence[Mapping[str, object]],
        run_id: str,
    ) -> tuple[str, ...]:
        """Return same-run checkpoint folders superseded by this publication.

        Args:
            existing_entries: Checkpoint entries already present in the Hub repo.
            run_id: Run identifier that owns the new checkpoint.

        Returns:
            Sorted folder names eligible for pruning.
        """
        if not self.prune_superseded:
            return ()
        folders = {
            str(entry["folder"])
            for entry in existing_entries
            if entry.get("run") == run_id
            and entry.get("folder")
            and str(entry["folder"]) != self.folder.name
        }
        return tuple(sorted(folders))

    def operations(
        self,
        hub_module: Any,
        existing_entries: Sequence[Mapping[str, object]],
        run_id: str,
    ) -> list[Any]:
        """Build Hub add/delete operations for files, manifest and optional prune.

        Args:
            hub_module: Imported ``huggingface_hub`` module carrying operation types.
            existing_entries: Checkpoint entries already present in the Hub repo.
            run_id: Run identifier that owns the new checkpoint.

        Returns:
            Commit operations in deterministic order.
        """
        operations: list[Any] = []
        for relative, payload in sorted(self.payloads().items()):
            operations.append(
                hub_module.CommitOperationAdd(
                    path_in_repo=f"{self.destination}/{relative}",
                    path_or_fileobj=payload
                    if isinstance(payload, bytes)
                    else str(payload),
                )
            )
        operations.append(
            hub_module.CommitOperationAdd(
                path_in_repo=f"{self.destination}/{MANIFEST_NAME}",
                path_or_fileobj=self.manifest().encode("utf-8"),
            )
        )
        for folder in self.superseded_folders(existing_entries, run_id):
            operations.append(
                hub_module.CommitOperationDelete(path_in_repo=f"checkpoints/{folder}")
            )
        return operations

    def finalize_commit(
        self,
        api: HfApi,
        repo_id: str,
        commit: Any,
    ) -> tuple[str, str]:
        """Optionally squash history and return the authoritative head commit.

        Args:
            api: Real Hub API client.
            repo_id: Private model repository.
            commit: Commit returned by ``create_commit``.

        Returns:
            Commit SHA and URL after optional history compaction.

        Raises:
            CheckpointPublicationError: Hub history has no readable head SHA.
        """
        if not self.squash_history:
            return str(commit.oid), str(commit.commit_url)
        api.super_squash_history(
            repo_id,
            repo_type="model",
            commit_message=f"squash checkpoint history after {self.folder.name}",
        )
        info = api.repo_info(repo_id, repo_type="model")
        sha = str(getattr(info, "sha", "") or "")
        if not sha:
            raise CheckpointPublicationError(
                f"Hub returned no head SHA after super_squash_history for {repo_id}"
            )
        return sha, f"https://huggingface.co/{repo_id}/commit/{sha}"
