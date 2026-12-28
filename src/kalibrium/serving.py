"""Run inference with a trained sequence-classification encoder.

The training side lives in the project (``src/encoder_trainer.py`` for ARC);
the loading rules are shared, because a checkpoint is easy to load the wrong
way:

* a full fine-tune saves a plain transformers checkpoint and loads with
  ``AutoModelForSequenceClassification.from_pretrained``;
* a LoRA fine-tune saves **adapters only** (``adapter_config.json``), so the
  base model named inside that file has to be loaded first and wrapped with
  ``PeftModel``. Loading an adapter folder as a plain model silently leaves the
  classification head at its random initialisation.

Multi-label checkpoints score each label with a sigmoid, so the decision rule is
one threshold per label, not an argmax. :meth:`EncoderClassifier.binarize` takes
a float, a ``{label: threshold}`` mapping or one value per label.

torch and transformers are imported inside the constructor: importing this
module never requires a deep-learning stack.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass
class EncoderClassifier:
    """A sequence-classification checkpoint ready for high-speed inference.

    Attributes:
        model: Loaded PyTorch model (merged dense model or active ``PeftModel``).
        tokenizer: Corresponding Hugging Face tokenizer.
        device: Resolved execution device (``"cpu"``, ``"cuda"``, ...).
        labels: Label names in probability-column order.
        checkpoint: Filesystem path to the loaded checkpoint folder.
        is_adapter: Whether *checkpoint* originated from a PEFT LoRA adapter.
        merged_lora: Whether LoRA weights were fused via ``merge_and_unload()``.
        quantization: Active ``torchao`` scheme (``"none"``, ``"int8_wo"``, ...).
        compiled: Whether ``torch.compile`` wraps :attr:`model`.
        attn_implementation: Attention kernel used when loading the backbone.
        sort_by_length: Bucket batches by descending length in :meth:`predict_proba`.
    """

    model: Any
    tokenizer: Any
    device: str
    labels: list[str] = field(default_factory=list)
    checkpoint: str = ""
    is_adapter: bool = False
    merged_lora: bool = False
    quantization: str = "none"
    compiled: bool = False
    attn_implementation: str | None = None
    sort_by_length: bool = True

    def get_params(self) -> dict[str, Any]:
        """Return active runtime and optimization parameters (sklearn-style)."""
        return {
            "device": self.device,
            "checkpoint": self.checkpoint,
            "is_adapter": self.is_adapter,
            "merged_lora": self.merged_lora,
            "quantization": self.quantization,
            "compiled": self.compiled,
            "attn_implementation": self.attn_implementation,
            "sort_by_length": self.sort_by_length,
            "labels": list(self.labels),
        }

    @classmethod
    def load(
        cls,
        checkpoint: str | Path,
        *,
        device: str = "auto",
        local_files_only: bool = True,
        base_model: str | None = None,
        num_labels: int | None = None,
        labels: Sequence[str] | None = None,
        attn_implementation: str | None = "auto",
        dtype: str = "auto",
        merge_lora: bool = True,
        quantize: str = "none",
        compile: bool = False,
        compile_mode: str = "reduce-overhead",
        sort_by_length: bool = True,
        optimization: Any = None,
    ) -> "EncoderClassifier":
        """Load a full or LoRA checkpoint with optional merge, torchao & torch.compile.

        Args:
            checkpoint: folder saved by ``Trainer.save_model``.
            device: ``"auto"``, ``"cpu"``, ``"cuda"`` or ``"cuda:1"``.
            local_files_only: refuse a Hub download; the checkpoint should be
                self-contained or its base model already cached.
            base_model: force the base model of an adapter instead of reading
                ``base_model_name_or_path`` from ``adapter_config.json``.
            num_labels: number of labels of an adapter checkpoint. Read from the
                saved head when possible, because an adapter folder does not
                carry the model config.
            labels: label names in column order; the checkpoint of an adapter
                keeps none, so the caller supplies them.
            attn_implementation: ``"auto"``, ``"sdpa"``, ``"eager"``,
                ``"flash_attention_2"``, ``"kernels-community/flash-attn3"``, etc.
            dtype: ``"auto"`` (prefers ``bf16`` on CUDA), ``"bf16"``, ``"fp16"``, or ``"fp32"``.
            merge_lora: fuse PEFT adapters into dense weights via ``merge_and_unload()``
                before deployment optimization.
            quantize: ``"none"``, ``"int8_wo"``, ``"int4_wo"``, ``"fp8_wo"``, or ``"fp8_dq"``.
            compile: compile forward pass using ``torch.compile``.
            compile_mode: ``"default"``, ``"reduce-overhead"``, or ``"max-autotune"``.
            sort_by_length: sort texts by descending length inside :meth:`predict_proba`.
            optimization: optional :class:`~kalibrium.acceleration.InferenceOptimizationConfig`
                overriding ``merge_lora`` / ``quantize`` / ``compile`` / ``sort_by_length``.

        Returns:
            A classifier with ``predict_proba``, ``binarize``, ``predict`` and ``get_params``.

        Raises:
            FileNotFoundError: the folder is not a transformers checkpoint.
            ValueError: torch/transformers/torchao is missing or invalid arguments.
        """
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
            raise ValueError(
                "inference needs torch and transformers: run kalibrium from the "
                "project's training venv or install `pip install 'kalibrium[train]'`"
            ) from exc

        from kalibrium.acceleration import (
            AttentionBackendConfig,
            InferenceOptimizationConfig,
        )
        from kalibrium.technique_trainer import (
            load_sequence_model,
            prepare_sequence_model,
        )

        path = Path(checkpoint).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"checkpoint folder not found: {path}")

        resolved = (
            "cuda"
            if device == "auto" and torch.cuda.is_available()
            else "cpu"
            if device == "auto"
            else device
        )
        opt_cfg = (
            optimization
            if isinstance(optimization, InferenceOptimizationConfig)
            else InferenceOptimizationConfig(
                merge_lora=merge_lora,
                quantization=quantize,
                torch_compile=compile,
                compile_mode=compile_mode,
                sort_by_length=sort_by_length,
                attn_implementation=attn_implementation,
            )
        )
        resolved_attn = (
            AttentionBackendConfig(backend=opt_cfg.attn_implementation).resolve()
            if opt_cfg.attn_implementation is not None and resolved.startswith("cuda")
            else (
                "sdpa"
                if opt_cfg.attn_implementation == "auto"
                else opt_cfg.attn_implementation
            )
        )

        dtype_map = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        if dtype == "auto":
            target_dtype = (
                torch.bfloat16
                if resolved.startswith("cuda") and torch.cuda.is_bf16_supported()
                else (torch.float16 if resolved.startswith("cuda") else torch.float32)
            )
        elif dtype.lower() in dtype_map:
            target_dtype = dtype_map[dtype.lower()]
        else:
            raise ValueError(
                f"unknown dtype {dtype!r}; expected auto | bf16 | fp16 | fp32"
            )

        loader_kwargs: dict[str, Any] = {
            "local_files_only": local_files_only,
            "torch_dtype": target_dtype,
        }
        if resolved_attn:
            loader_kwargs["attn_implementation"] = resolved_attn

        adapter_config = path / "adapter_config.json"
        if adapter_config.exists():
            config = json.loads(adapter_config.read_text(encoding="utf-8"))
            base = base_model or config.get("base_model_name_or_path")
            if not base:
                raise ValueError(
                    f"{adapter_config} names no base model: pass base_model="
                )
            from peft import PeftModel

            width = num_labels or _adapter_num_labels(path)
            if width is None:
                raise ValueError(
                    f"{path} has no saved classification head: pass num_labels="
                )
            tokenizer = AutoTokenizer.from_pretrained(
                str(path), local_files_only=local_files_only
            )
            base_model_obj = load_sequence_model(
                base,
                loader_cls=AutoModelForSequenceClassification,
                num_labels=width,
                problem_type="multi_label_classification",
                **loader_kwargs,
            )
            prepare_sequence_model(base_model_obj, tokenizer)
            if _declared_head(path) or getattr(base_model_obj.config, "arc_head", None):
                from kalibrium import techniques as tech

                tech.apply_declared_head(base_model_obj)
            model = PeftModel.from_pretrained(
                base_model_obj, str(path), local_files_only=local_files_only
            )
            labels_from_config = getattr(base_model_obj.config, "id2label", {}) or {}
            is_adapter = True
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                str(path), local_files_only=local_files_only
            )
            declared_head = _declared_head(path)
            if declared_head:
                # The checkpoint declares a non-default head (mlp-head, hl-gauss-head):
                # rebuild it first, then restore weights before moving/quantizing.
                model = load_sequence_model(
                    str(path),
                    loader_cls=AutoModelForSequenceClassification,
                    ignore_mismatched_sizes=True,
                    **loader_kwargs,
                )
                from kalibrium import techniques as tech

                model = tech.apply_declared_head(model)
                _restore_head_weights(model, path)
                backbone_param = next(
                    (
                        p
                        for n, p in model.named_parameters()
                        if not n.startswith(
                            ("classifier", "score", "classification_head", "head")
                        )
                    ),
                    None,
                )
                if backbone_param is not None:
                    model.to(dtype=backbone_param.dtype)
            else:
                model = load_sequence_model(
                    str(path),
                    loader_cls=AutoModelForSequenceClassification,
                    **loader_kwargs,
                )
            prepare_sequence_model(model, tokenizer)
            labels_from_config = getattr(model.config, "id2label", {}) or {}
            is_adapter = False

        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        model.to(resolved)
        model.eval()
        model, opt_report = opt_cfg.optimize(model)

        discovered = [
            str(labels_from_config[key])
            for key in sorted(labels_from_config)
            if str(labels_from_config[key]) != f"LABEL_{key}"
        ]
        labels = list(labels or discovered)
        return cls(
            model=model,
            tokenizer=tokenizer,
            device=resolved,
            labels=labels,
            checkpoint=str(path),
            is_adapter=is_adapter,
            merged_lora=bool(opt_report["merged_lora"]),
            quantization=str(opt_report["quantization"]),
            compiled=bool(opt_report["compiled"]),
            attn_implementation=resolved_attn,
            sort_by_length=bool(opt_report["sort_by_length"]),
        )

    def predict_proba(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
        max_length: int = 512,
        sort_by_length: bool | None = None,
    ) -> np.ndarray:
        """Sigmoid probabilities, one column per label, rows in input order."""
        import torch

        n = len(texts)
        if n == 0:
            width = len(self.labels) or 0
            return np.zeros((0, width), dtype=float)

        use_sort = (
            self.sort_by_length if sort_by_length is None else bool(sort_by_length)
        )
        order = (
            sorted(range(n), key=lambda idx: len(texts[idx]), reverse=True)
            if use_sort and n > 1
            else None
        )
        ordered_texts = [texts[i] for i in order] if order is not None else list(texts)

        rows: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                batch = ordered_texts[start : start + batch_size]
                encoded = self.tokenizer(
                    batch,
                    truncation=True,
                    max_length=max_length,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**encoded).logits
                rows.append(torch.sigmoid(logits).float().cpu().numpy())

        stacked = np.concatenate(rows, axis=0)
        if order is None:
            return stacked
        inverse = [0] * n
        for sorted_pos, original_idx in enumerate(order):
            inverse[original_idx] = sorted_pos
        return stacked[inverse]

    def binarize(
        self,
        proba: np.ndarray,
        thresholds: float | dict[str, float] | Sequence[float] = 0.5,
    ) -> np.ndarray:
        """Threshold the probability matrix into a 0/1 multi-label matrix."""
        n_labels = proba.shape[1]
        if isinstance(thresholds, (int, float)):
            vector = np.full(n_labels, float(thresholds))
        elif isinstance(thresholds, dict):
            if self.labels:
                if len(self.labels) != n_labels:
                    raise ValueError(
                        f"{len(self.labels)} labels for {n_labels} probability columns"
                    )
                vector = np.asarray(
                    [float(thresholds.get(name, 0.5)) for name in self.labels]
                )
            else:
                vector = np.asarray([float(v) for v in thresholds.values()])
                if vector.shape != (n_labels,):
                    raise ValueError(
                        f"threshold mapping has {vector.size} values, expected {n_labels}"
                    )
        else:
            vector = np.asarray(list(thresholds), dtype=float)
            if vector.shape != (n_labels,):
                raise ValueError(
                    f"expected {n_labels} thresholds, got shape {vector.shape}"
                )
        return (proba >= vector).astype(int)

    def predict(
        self,
        texts: Sequence[str],
        *,
        thresholds: float | dict[str, float] | Sequence[float] = 0.5,
        batch_size: int = 32,
        max_length: int = 512,
    ) -> np.ndarray:
        """Probabilities and the binarised matrix in one call."""
        proba = self.predict_proba(texts, batch_size=batch_size, max_length=max_length)
        return self.binarize(proba, thresholds)


def _declared_head(path: Path) -> dict[str, Any] | None:
    """The head a checkpoint declares in ``config.arc_head``, or None."""
    config_file = path / "config.json"
    if not config_file.exists():
        return None
    try:
        spec = json.loads(config_file.read_text(encoding="utf-8")).get("arc_head")
    except (json.JSONDecodeError, OSError):
        return None
    return spec if isinstance(spec, dict) and spec.get("technique") else None


def _restore_head_weights(model: Any, path: Path) -> None:
    """Put the saved head weights on the module rebuilt from ``config.arc_head``."""
    weights: dict[str, Any] | None = None
    safetensors_file = path / "model.safetensors"
    if safetensors_file.exists():
        from safetensors.torch import load_file

        weights = load_file(str(safetensors_file))
    else:
        import torch

        for name in ("pytorch_model.bin", "model.bin"):
            candidate = path / name
            if candidate.exists():
                weights = torch.load(candidate, map_location="cpu", weights_only=True)
                break
    if weights is None:
        raise FileNotFoundError(f"no weights file in {path}")
    missing, _ = model.load_state_dict(weights, strict=False)
    head = [
        key
        for key in missing
        if key.startswith(("classifier", "score", "classification_head", "head"))
    ]
    if head:
        raise ValueError(f"the declared head could not be restored: missing {head[:3]}")


def _adapter_num_labels(path: Path) -> int | None:
    """Width of the classification head saved inside a PEFT adapter folder."""
    manifest = path / "arc_labels.json"
    if manifest.exists():
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            payload = {}
        if payload.get("num_labels") or payload.get("labels"):
            return int(payload.get("num_labels") or len(payload["labels"]))
    weights = path / "adapter_model.safetensors"
    if not weights.exists():
        return None
    try:
        from safetensors import safe_open
    except ModuleNotFoundError:  # pragma: no cover - safetensors ships with peft
        return None
    with safe_open(str(weights), framework="pt") as handle:
        keys = list(handle.keys())
        # PEFT writes the kept head under ``...modules_to_save.default.weight``,
        # whatever the module is called (``classifier``, ``score``, an MLP).
        for key in keys:
            if "modules_to_save" in key and key.endswith(".weight"):
                return int(handle.get_slice(key).get_shape()[0])
        for key in keys:
            if key.endswith((".classifier.weight", ".score.weight", ".head.weight")):
                shape = handle.get_slice(key).get_shape()
                if len(shape) == 2:
                    return int(shape[0])
    return None


def load_thresholds(path: str | Path | None) -> dict[str, float] | float:
    """Read a ``{label: threshold}`` JSON written by training, or return 0.5."""
    if not path:
        return 0.5
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must hold a JSON object label -> threshold")
    return {str(k): float(v) for k, v in payload.items()}
