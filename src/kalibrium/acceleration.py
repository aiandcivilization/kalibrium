"""Modular GPU attention, kernel, quantization and torch.compile helpers.

Separates hardware/runtime speedups from experiment tracking and core model
definitions behind explicit, inspectable configuration dataclasses:

* :class:`AttentionBackendConfig`: selects ``sdpa``, ``flash_attention_2``,
  ``flash_attention_3`` / ``kernels-community/flash-attn3`` (Hopper TMA/FP8),
  ``flash_attention_4`` / ``kernels-community/flash-attn4`` (CuTe-DSL / Blackwell),
  or ``auto`` based on GPU compute capability and installed backends.
* :class:`KernelAccelerationConfig`: training-time throughput knobs including
  padding-free sequence flattening (:class:`~transformers.DataCollatorWithFlattening`),
  ``liger-kernel`` / ``quack`` CuTe-DSL fused ops, ``torchao.float8`` training,
  and ``torch.compile``.
* :class:`InferenceOptimizationConfig`: deployment-time speedups including LoRA
  weight merging (``merge_and_unload``), ``torchao`` weight-only / FP8 dynamic
  quantization (``int8_wo``, ``int4_wo``, ``fp8_wo``, ``fp8_dq``), length-bucketed
  batching, and ``torch.compile``.

All deep-learning packages (``torch``, ``transformers``, ``peft``, ``torchao``,
``kernels``, ``liger_kernel``, ``quack``) are imported lazily so ``import kalibrium``
stays instant in CPU-only environments.
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

AttentionBackend = Literal[
    "auto",
    "eager",
    "sdpa",
    "flash_attention_2",
    "flash_attention_3",
    "flash_attention_4",
    "kernels-community/flash-attn3",
    "kernels-community/flash-attn4",
]
KernelSuite = Literal["none", "auto", "liger", "quack"]
QuantizationMethod = Literal["none", "int8_wo", "int4_wo", "fp8_wo", "fp8_dq"]
CompileMode = Literal[
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
]
FP8Recipe = Literal["tensorwise", "rowwise", "rowwise_with_gw_hp"]

ATTENTION_BACKENDS: tuple[str, ...] = (
    "auto",
    "eager",
    "sdpa",
    "flash_attention_2",
    "flash_attention_3",
    "flash_attention_4",
    "kernels-community/flash-attn3",
    "kernels-community/flash-attn4",
)
KERNEL_SUITES: tuple[str, ...] = ("none", "auto", "liger", "quack")
QUANTIZATION_METHODS: tuple[str, ...] = (
    "none",
    "int8_wo",
    "int4_wo",
    "fp8_wo",
    "fp8_dq",
)
COMPILE_MODES: tuple[str, ...] = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)
FP8_RECIPES: tuple[str, ...] = ("tensorwise", "rowwise", "rowwise_with_gw_hp")

__all__ = [
    "ATTENTION_BACKENDS",
    "COMPILE_MODES",
    "FP8_RECIPES",
    "KERNEL_SUITES",
    "QUANTIZATION_METHODS",
    "AttentionBackendConfig",
    "BatchSizeEstimate",
    "BatchSizeEstimator",
    "InferenceOptimizationConfig",
    "KernelAccelerationConfig",
    "apply_fp8_training",
    "apply_training_kernels",
    "build_training_collator",
    "compile_model",
    "estimate_batch_size",
    "hardware_capabilities",
    "merge_lora_adapter",
    "quantize_model",
]


def _has_package(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def hardware_capabilities(*, probe_cuda: bool = True) -> dict[str, Any]:
    """Inspect available GPU architecture and installed acceleration packages.

    Safe on CPU-only machines: never imports ``torch`` unless it is installed,
    and checks optional packages via ``importlib.util.find_spec``.
    """
    backends = {
        "torch": _has_package("torch"),
        "transformers": _has_package("transformers"),
        "peft": _has_package("peft"),
        "kernels": _has_package("kernels"),
        "flash_attn": _has_package("flash_attn"),
        "torchao": _has_package("torchao"),
        "liger_kernel": _has_package("liger_kernel"),
        "quack": _has_package("quack"),
        "numba": _has_package("numba"),
        "polars": _has_package("polars"),
        "duckdb": _has_package("duckdb"),
    }
    info: dict[str, Any] = {
        "device": "cpu",
        "cuda_available": False,
        "mps_available": False,
        "device_name": None,
        "compute_capability": None,
        "vram_total_gb": None,
        "vram_free_gb": None,
        "bf16_supported": False,
        "fp8_capable": False,
        "backends": backends,
    }
    if not probe_cuda or not backends["torch"]:
        return info

    import torch

    info["torch_version"] = str(torch.__version__)
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_backend is not None and bool(mps_backend.is_available()):
        info["mps_available"] = True
        info["device"] = "mps"
    if not torch.cuda.is_available():
        return info

    major, minor = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    gib = float(1024**3)
    info["device"] = "cuda"
    info["cuda_available"] = True
    info["device_name"] = str(torch.cuda.get_device_name(0))
    info["compute_capability"] = f"{major}.{minor}"
    info["vram_total_gb"] = round(float(props.total_memory) / gib, 2)
    info["vram_free_gb"] = round(float(free_bytes) / gib, 2)
    info["vram_device_total_gb"] = round(float(total_bytes) / gib, 2)
    info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    info["fp8_capable"] = major >= 9 or (major == 8 and minor >= 9)
    return info


@dataclass(frozen=True)
class AttentionBackendConfig:
    """Configuration for Hugging Face attention kernel selection and fallback.

    Args:
        backend: Requested attention backend: ``"auto"``, ``"sdpa"``, ``"eager"``,
            ``"flash_attention_2"``, ``"flash_attention_3"``, ``"flash_attention_4"``,
            ``"kernels-community/flash-attn3"``, ``"kernels-community/flash-attn4"``,
            or any Hugging Face Hub ``owner/kernel`` identifier.
        fallback: Attention backend retried once when the primary backend rejects
            the model architecture (for example ``DebertaV2`` rejecting ``sdpa``).
        use_kernels_hub: Allow ``"auto"`` selection to pick Hub-distributed
            precompiled ``kernels-community/flash-attn*`` when ``kernels`` is
            installed instead of local C++ builds.
        kernel_revision: Optional git revision pinned when fetching Hub kernels.
    """

    backend: str = "auto"
    fallback: str = "eager"
    use_kernels_hub: bool = True
    kernel_revision: str | None = None

    def get_params(self) -> dict[str, Any]:
        """Return constructor parameters (scikit-learn style introspection)."""
        return asdict(self)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-serialisable configuration mapping."""
        return asdict(self)

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> AttentionBackendConfig:
        """Build from a YAML config mapping (reads ``attn_implementation`` if flat)."""
        raw = dict(config or {})
        if "backend" in raw or "use_kernels_hub" in raw:
            return cls(
                backend=str(raw.get("backend", "auto")),
                fallback=str(raw.get("fallback", "eager")),
                use_kernels_hub=bool(raw.get("use_kernels_hub", True)),
                kernel_revision=raw.get("kernel_revision"),
            )
        return cls(backend=str(raw.get("attn_implementation", "auto")))

    def resolve(
        self,
        *,
        capability: tuple[int, int] | None = None,
        installed: dict[str, bool] | None = None,
    ) -> str | None:
        """Resolve *backend* to a concrete ``transformers`` ``attn_implementation``."""
        choice = str(self.backend).strip()
        if not choice:
            return None
        if choice != "auto":
            return choice

        pkgs = installed or {
            "kernels": _has_package("kernels"),
            "flash_attn": _has_package("flash_attn"),
        }
        cap = capability
        if cap is None and _has_package("torch"):
            import torch

            if torch.cuda.is_available():
                cap = torch.cuda.get_device_capability(0)
        if cap is None:
            return "sdpa"

        major, _minor = cap
        if major >= 10:
            if self.use_kernels_hub and pkgs.get("kernels"):
                return "kernels-community/flash-attn4"
            if _has_package("flash_attn.cute"):
                return "flash_attention_4"
        if major >= 9:
            if self.use_kernels_hub and pkgs.get("kernels"):
                return "kernels-community/flash-attn3"
            if pkgs.get("flash_attn"):
                return "flash_attention_3"
        if major >= 8 and pkgs.get("flash_attn"):
            return "flash_attention_2"
        return "sdpa"


@dataclass(frozen=True)
class KernelAccelerationConfig:
    """Training acceleration knobs (kernels, packing, FP8 and compilation).

    Args:
        kernel_suite: Memory-bound GPU kernel patcher: ``"none"``, ``"auto"``,
            ``"liger"`` (``Liger-Kernel`` Triton ops), or ``"quack"`` (CuTe-DSL).
        padding_free: Use ``transformers.DataCollatorWithFlattening`` to eliminate
            padding tokens during training (requires FA2/FA3 ``varlen`` support).
        fp8_training: Convert eligible ``nn.Linear`` backbone modules via
            ``torchao.float8`` on Hopper/Blackwell GPUs.
        fp8_recipe: Float8 scaling granularity: ``"tensorwise"``, ``"rowwise"``,
            or ``"rowwise_with_gw_hp"``.
        torch_compile: Wrap the prepared model with ``torch.compile``.
        compile_mode: Inductor optimization mode (``"default"``,
            ``"reduce-overhead"``, ``"max-autotune"``,
            ``"max-autotune-no-cudagraphs"``).
        compile_fullgraph: Require single-graph capture without Python fallbacks.
        compile_dynamic: Enable dynamic shape guards for variable sequence lengths.
    """

    kernel_suite: str = "none"
    padding_free: bool = False
    fp8_training: bool = False
    fp8_recipe: str = "rowwise"
    torch_compile: bool = False
    compile_mode: str = "reduce-overhead"
    compile_fullgraph: bool = False
    compile_dynamic: bool | None = None

    def __post_init__(self) -> None:
        if self.kernel_suite not in KERNEL_SUITES:
            raise ValueError(
                f"unknown kernel_suite {self.kernel_suite!r}; expected one of {KERNEL_SUITES}"
            )
        if self.fp8_recipe not in FP8_RECIPES:
            raise ValueError(
                f"unknown fp8_recipe {self.fp8_recipe!r}; expected one of {FP8_RECIPES}"
            )
        if self.compile_mode not in COMPILE_MODES:
            raise ValueError(
                f"unknown compile_mode {self.compile_mode!r}; expected one of {COMPILE_MODES}"
            )

    def get_params(self) -> dict[str, Any]:
        """Return constructor parameters (scikit-learn style introspection)."""
        return asdict(self)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-serialisable configuration mapping."""
        return asdict(self)

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> KernelAccelerationConfig:
        """Build from a YAML training/acceleration mapping."""
        raw = dict(config or {})
        return cls(
            kernel_suite=raw.get("kernel_suite", "none"),
            padding_free=bool(raw.get("padding_free", False)),
            fp8_training=bool(raw.get("fp8_training", False)),
            fp8_recipe=raw.get("fp8_recipe", "rowwise"),
            torch_compile=bool(raw.get("torch_compile", False)),
            compile_mode=raw.get("compile_mode", "reduce-overhead"),
            compile_fullgraph=bool(raw.get("compile_fullgraph", False)),
            compile_dynamic=raw.get("compile_dynamic"),
        )


@dataclass(frozen=True)
class InferenceOptimizationConfig:
    """Deployment and inference optimization recipe for sequence encoders.

    Args:
        merge_lora: Fuse LoRA adapters into base linear weights via
            ``merge_and_unload()`` before quantization/compilation.
        quantization: Weight/activation quantization via ``torchao``:
            ``"none"``, ``"int8_wo"``, ``"int4_wo"``, ``"fp8_wo"``, or ``"fp8_dq"``.
        torch_compile: Compile forward graph with ``torch.compile`` Inductor.
        compile_mode: Inductor mode (``"reduce-overhead"``, ``"max-autotune"``, ...).
        compile_dynamic: Allow variable batch/sequence shapes without recompiling.
        sort_by_length: Sort inference texts by descending length to shrink
            padding inside each batch, restoring input order afterwards.
        attn_implementation: Optional attention kernel override at inference time.
    """

    merge_lora: bool = True
    quantization: str = "none"
    torch_compile: bool = False
    compile_mode: str = "reduce-overhead"
    compile_dynamic: bool | None = True
    sort_by_length: bool = True
    attn_implementation: str | None = None

    def __post_init__(self) -> None:
        if self.quantization not in QUANTIZATION_METHODS:
            raise ValueError(
                f"unknown quantization {self.quantization!r}; expected one of {QUANTIZATION_METHODS}"
            )
        if self.compile_mode not in COMPILE_MODES:
            raise ValueError(
                f"unknown compile_mode {self.compile_mode!r}; expected one of {COMPILE_MODES}"
            )

    def get_params(self) -> dict[str, Any]:
        """Return constructor parameters (scikit-learn style introspection)."""
        return asdict(self)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-serialisable configuration mapping."""
        return asdict(self)

    def optimize(self, model: Any) -> tuple[Any, dict[str, Any]]:
        """Apply merge, quantization and optional compilation cleanly in order."""
        current = model
        merged = False
        if self.merge_lora and hasattr(current, "merge_and_unload"):
            current = merge_lora_adapter(current)
            merged = True

        applied_quant = "none"
        if self.quantization != "none":
            current = quantize_model(current, method=self.quantization)
            applied_quant = self.quantization

        compiled = False
        if self.torch_compile:
            current = compile_model(
                current,
                mode=self.compile_mode,
                dynamic=self.compile_dynamic,
            )
            compiled = True

        return current, {
            "merged_lora": merged,
            "quantization": applied_quant,
            "compiled": compiled,
            "compile_mode": self.compile_mode if compiled else None,
            "sort_by_length": self.sort_by_length,
        }


def merge_lora_adapter(model: Any) -> Any:
    """Fuse PEFT LoRA adapters into base weights via ``merge_and_unload()``."""
    if hasattr(model, "merge_and_unload"):
        return model.merge_and_unload()
    return model


def _resolve_torchao_config(method: str) -> Any:
    if method not in QUANTIZATION_METHODS or method == "none":
        raise ValueError(
            f"unknown quantization method {method!r}; expected one of {QUANTIZATION_METHODS}"
        )
    try:
        from torchao import quantization as tao_q
    except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
        raise ValueError(
            f"torchao is required for quantization={method!r}: "
            "install with `pip install 'kalibrium[accel]'` or `pip install torchao`"
        ) from exc

    factories: dict[str, tuple[str, ...]] = {
        "int8_wo": ("Int8WeightOnlyConfig", "int8_weight_only"),
        "int4_wo": ("Int4WeightOnlyConfig", "int4_weight_only"),
        "fp8_wo": ("Float8WeightOnlyConfig", "float8_weight_only"),
        "fp8_dq": (
            "Float8DynamicActivationFloat8WeightConfig",
            "float8_dynamic_activation_float8_weight",
        ),
    }
    for attr_name in factories[method]:
        candidate = getattr(tao_q, attr_name, None)
        if candidate is not None:
            return candidate()
    raise ValueError(
        f"installed torchao does not expose {factories[method]} for method={method!r}"
    )


def quantize_model(model: Any, method: str = "int8_wo") -> Any:
    """Quantize *model* in place using ``torchao.quantization.quantize_``."""
    if method == "none":
        return model
    config = _resolve_torchao_config(method)
    from torchao.quantization import quantize_

    quantize_(model, config)
    return model


def compile_model(
    model: Any,
    *,
    mode: str = "reduce-overhead",
    fullgraph: bool = False,
    dynamic: bool | None = None,
) -> Any:
    """Compile a PyTorch module with ``torch.compile``."""
    if mode not in COMPILE_MODES:
        raise ValueError(
            f"unknown compile_mode {mode!r}; expected one of {COMPILE_MODES}"
        )
    import torch

    return torch.compile(model, mode=mode, fullgraph=fullgraph, dynamic=dynamic)


def apply_fp8_training(
    model: Any,
    *,
    recipe: str = "rowwise",
    exclude_substrings: tuple[str, ...] = (
        "classifier",
        "score",
        "classification_head",
        "head",
        "lora_",
    ),
) -> Any:
    """Convert backbone linear layers to ``torchao.float8`` while skipping heads/LoRA."""
    if recipe not in FP8_RECIPES:
        raise ValueError(
            f"unknown fp8_recipe {recipe!r}; expected one of {FP8_RECIPES}"
        )
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
        raise ValueError(
            "torchao.float8 is required for fp8_training=True: "
            "install with `pip install 'kalibrium[accel]'`"
        ) from exc

    cfg = (
        Float8LinearConfig.from_recipe_name(recipe)
        if hasattr(Float8LinearConfig, "from_recipe_name")
        else Float8LinearConfig()
    )

    def _module_filter(_mod: Any, fqn: str) -> bool:
        return not any(token in fqn for token in exclude_substrings)

    return convert_to_float8_training(
        model, config=cfg, module_filter_fn=_module_filter
    )


def _patch_liger_for_model(model: Any) -> bool:
    """Apply matching ``liger_kernel.transformers`` patches for *model*'s architecture."""
    try:
        import liger_kernel.transformers as liger_tf
    except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
        raise ValueError(
            "liger-kernel is not installed: install with `pip install liger-kernel`"
        ) from exc

    model_type = str(getattr(getattr(model, "config", None), "model_type", "")).lower()
    candidates = [f"apply_liger_kernel_to_{model_type}"] if model_type else []
    for name in candidates:
        fn = getattr(liger_tf, name, None)
        if callable(fn):
            fn(model=model)
            return True
    return False


def apply_training_kernels(model: Any, config: KernelAccelerationConfig) -> Any:
    """Apply configured kernel patching, Float8 linear training, and ``torch.compile``."""
    suite = config.kernel_suite
    if suite == "auto":
        suite = (
            "liger"
            if _has_package("liger_kernel")
            else ("quack" if _has_package("quack") else "none")
        )
    if suite == "liger":
        _patch_liger_for_model(model)
    elif suite == "quack" and not _has_package("quack"):
        raise ValueError(
            "quack is not installed: install from `Dao-AILab/quack` (`pip install quack-kernels`)"
        )
    elif suite not in KERNEL_SUITES:
        raise ValueError(
            f"unknown kernel_suite {suite!r}; expected one of {KERNEL_SUITES}"
        )

    current = model
    if config.fp8_training:
        current = apply_fp8_training(current, recipe=config.fp8_recipe)
    if config.torch_compile:
        current = compile_model(
            current,
            mode=config.compile_mode,
            fullgraph=config.compile_fullgraph,
            dynamic=config.compile_dynamic,
        )
    return current


def build_training_collator(
    tokenizer: Any,
    *,
    padding_free: bool = False,
    pad_to_multiple_of: int | None = 8,
    return_flash_attn_kwargs: bool = True,
) -> Any:
    """Return a padding-free flattening collator or padded collator for Hugging Face Trainer."""
    if padding_free:
        from transformers import DataCollatorWithFlattening

        return DataCollatorWithFlattening(
            return_flash_attn_kwargs=return_flash_attn_kwargs
        )
    from transformers import DataCollatorWithPadding

    return DataCollatorWithPadding(tokenizer, pad_to_multiple_of=pad_to_multiple_of)


_FINETUNE_MODES: tuple[str, ...] = ("lora", "qlora", "full")
_TRAIN_QUANTIZATIONS: tuple[str, ...] = (
    "none",
    "int8",
    "int8_wo",
    "int4",
    "int4_wo",
    "nf4",
    "fp8",
    "fp8_wo",
    "fp8_dq",
)
_OPTIMIZER_BYTES: dict[str, float] = {
    "adamw": 12.0,
    "adam": 12.0,
    "muon": 8.0,
    "cautious-adamw": 12.0,
    "ademamix": 16.0,
    "soap": 16.0,
    "adam8bit": 4.0,
    "adam4bit": 2.0,
    "sgd": 4.0,
}
_DTYPE_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "float32": 4.0,
    "bf16": 2.0,
    "bfloat16": 2.0,
    "fp16": 2.0,
    "float16": 2.0,
    "fp8": 1.0,
}
_QUANT_WEIGHT_BYTES: dict[str, float] = {
    "int8": 1.1,
    "int8_wo": 1.1,
    "int4": 0.6,
    "int4_wo": 0.6,
    "nf4": 0.6,
    "fp8": 1.05,
    "fp8_wo": 1.05,
    "fp8_dq": 1.05,
}


def _round_multiple(value: float, step: int) -> int:
    return max(step, int(round(value / step)) * step)


def _extract_architecture_dims(
    model_or_config: Any,
    *,
    num_params_b: float,
    num_layers: int | None,
    hidden_size: int | None,
    intermediate_size: int | None,
    trainable_fraction: float | None,
) -> tuple[float, int, int, int, float | None]:
    cfg = getattr(model_or_config, "config", model_or_config)
    detected_params_b = float(num_params_b)
    detected_trainable = trainable_fraction

    if model_or_config is not None and hasattr(model_or_config, "parameters"):
        total = sum(int(p.numel()) for p in model_or_config.parameters())
        if total > 0:
            detected_params_b = total / 1e9
            if detected_trainable is None:
                train_n = sum(
                    int(p.numel())
                    for p in model_or_config.parameters()
                    if getattr(p, "requires_grad", False)
                )
                detected_trainable = train_n / total
    elif isinstance(model_or_config, str) and _has_package("transformers"):
        try:
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(model_or_config, local_files_only=True)
        except Exception:
            cfg = None

    def _read_attr(obj: Any, *keys: str) -> int | None:
        if obj is None:
            return None
        for key in keys:
            val = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
            if val is not None:
                return int(val)
        return None

    layers = num_layers or _read_attr(cfg, "num_hidden_layers", "n_layer", "num_layers")
    hidden = hidden_size or _read_attr(cfg, "hidden_size", "n_embd", "d_model")
    mlp = intermediate_size or _read_attr(cfg, "intermediate_size", "n_inner", "d_ff")

    if isinstance(cfg, dict) and cfg.get("num_params_b") is not None:
        detected_params_b = float(cfg["num_params_b"])
    scale = max(0.05, detected_params_b) / 0.6
    resolved_layers = (
        layers if layers is not None else max(6, round(28 * (scale**0.25)))
    )
    resolved_hidden = (
        hidden if hidden is not None else _round_multiple(1024 * (scale**0.35), 128)
    )
    resolved_mlp = mlp if mlp is not None else resolved_hidden * 3
    return (
        detected_params_b,
        resolved_layers,
        resolved_hidden,
        resolved_mlp,
        detected_trainable,
    )


def _align_physical_batch(raw_max: int, align_to: int, cap: int) -> int:
    capped = max(1, min(int(raw_max), int(cap)))
    if align_to > 1 and capped >= align_to:
        return (capped // align_to) * align_to
    if capped >= 4:
        return (capped // 2) * 2
    return capped


@dataclass(frozen=True)
class BatchSizeEstimate:
    """Recommended physical & effective batch sizes plus VRAM breakdown."""

    train_batch_size: int
    gradient_accumulation_steps: int
    effective_batch_size: int
    max_hardware_train_batch_size: int
    valid_batch_size: int
    eval_batch_size: int
    gradient_checkpointing: bool
    vram_total_gb: float
    vram_budget_gb: float
    weights_gb: float
    optimizer_grad_gb: float
    activation_per_sample_mb: float
    estimated_peak_gb: float
    dtype: str
    quantization: str
    finetune: str
    optimizer: str
    padding_free: bool
    notes: str = ""

    def get_params(self) -> dict[str, Any]:
        """Return fields cleanly (scikit-learn style introspection)."""
        return asdict(self)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-serialisable dictionary."""
        return asdict(self)

    def to_batch_schedule(self, *, sort_eval_by_length: bool = True) -> Any:
        """Convert this estimate directly into a :class:`BatchScheduleConfig`."""
        from kalibrium.technique_trainer import BatchScheduleConfig

        return BatchScheduleConfig(
            train_batch_size=self.train_batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            valid_batch_size=self.valid_batch_size,
            eval_batch_size=self.eval_batch_size,
            sort_eval_by_length=sort_eval_by_length,
        )


@dataclass(frozen=True)
class BatchSizeEstimator:
    """Estimate optimal train/valid/eval batch sizes from GPU VRAM, precision & architecture.

    Balances three speed drivers automatically:

    1. **Maximize physical ``train_batch_size``** up to Tensor-Core alignment and
       ``target_effective_batch_size`` so GPU occupancy rises and gradient
       accumulation steps shrink toward ``1``.
    2. **Skip gradient checkpointing when VRAM allows** (``gradient_checkpointing="auto"``),
       saving ~20-30% compute overhead when ``grad_ckpt=False`` fits cleanly.
    3. **Scale ``valid_batch_size`` / ``eval_batch_size`` higher** since inference
       holds no backward activation graph or optimizer states.

    Args:
        target_effective_batch_size: Desired optimizer step batch size
            (``train_batch_size * gradient_accumulation_steps``).
        vram_gb: Total GPU VRAM in GiB. ``None`` reads CUDA device 0 automatically.
        max_length: Maximum sequence length fed during training/evaluation.
        avg_length_ratio: Average unpadded token fraction when ``padding_free=True``.
        dtype: Training compute precision: ``"bf16"``, ``"fp16"``, ``"fp8"``, or ``"fp32"``.
        quantization: Weight storage quantization: ``"none"``, ``"int8"``, ``"int4"``,
            ``"nf4"``, ``"fp8"``, ``"int8_wo"``, ``"int4_wo"``, ``"fp8_wo"``, ``"fp8_dq"``.
        finetune: Adaptation strategy: ``"lora"``, ``"qlora"``, or ``"full"``.
        optimizer: Optimizer state footprint model (``"adamw"``, ``"adam8bit"``,
            ``"adam4bit"``, ``"muon"``, ``"sgd"``, ...).
        gradient_checkpointing: ``"auto"`` (disables checkpointing whenever enough
            headroom exists), ``True``, or ``False``.
        padding_free: Account for sequence packing savings via
            ``DataCollatorWithFlattening`` during activation estimation.
        lora_trainable_fraction: Fallback trainable parameter fraction when no live
            ``PeftModel`` is inspected.
        safety_utilization: Fraction of total VRAM usable before allocator safety limit.
        reserved_overhead_gb: Fixed CUDA runtime + FlashAttention workspace reservation.
        min_batch_without_ckpt: Minimum physical batch required for ``"auto"`` mode to
            disable gradient checkpointing safely.
        max_physical_batch_size: Upper ceiling for single-device physical train batch.
        align_to: Round physical batch sizes to a multiple of this Tensor-Core factor.
    """

    target_effective_batch_size: int = 32
    vram_gb: float | None = None
    max_length: int = 256
    avg_length_ratio: float = 0.75
    dtype: str = "bf16"
    quantization: str = "none"
    finetune: str = "lora"
    optimizer: str = "adamw"
    gradient_checkpointing: bool | str = "auto"
    padding_free: bool = False
    lora_trainable_fraction: float = 0.04
    safety_utilization: float = 0.85
    reserved_overhead_gb: float = 0.8
    min_batch_without_ckpt: int = 8
    max_physical_batch_size: int = 128
    align_to: int = 8

    def __post_init__(self) -> None:
        if self.target_effective_batch_size < 1:
            raise ValueError("target_effective_batch_size must be >= 1")
        if self.dtype.lower() not in _DTYPE_BYTES:
            raise ValueError(
                f"unknown dtype {self.dtype!r}; expected one of {sorted(_DTYPE_BYTES)}"
            )
        if self.quantization.lower() not in _TRAIN_QUANTIZATIONS:
            raise ValueError(
                f"unknown quantization {self.quantization!r}; expected one of {_TRAIN_QUANTIZATIONS}"
            )
        if self.finetune.lower() not in _FINETUNE_MODES:
            raise ValueError(
                f"unknown finetune {self.finetune!r}; expected one of {_FINETUNE_MODES}"
            )
        if not (0.2 <= self.safety_utilization <= 0.98):
            raise ValueError("safety_utilization must be in [0.2, 0.98]")
        if self.gradient_checkpointing not in ("auto", True, False):
            raise ValueError("gradient_checkpointing must be 'auto', True, or False")

    def get_params(self) -> dict[str, Any]:
        """Return constructor parameters (scikit-learn style introspection)."""
        return asdict(self)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-serialisable configuration mapping."""
        return asdict(self)

    def _resolve_vram(self, vram_override: float | None) -> float:
        if vram_override is not None:
            return float(vram_override)
        if self.vram_gb is not None:
            return float(self.vram_gb)
        caps = hardware_capabilities()
        if caps.get("vram_total_gb"):
            return float(caps["vram_total_gb"])
        raise ValueError(
            "no CUDA GPU detected: pass vram_gb=<GiB> explicitly (e.g. 16, 24, 80)"
        )

    def _static_memory_gb(
        self,
        params_b: float,
        trainable_ratio: float,
    ) -> tuple[float, float]:
        bytes_per_param_compute = _DTYPE_BYTES[self.dtype.lower()]
        quant = self.quantization.lower()
        base_weight_bytes = (
            _QUANT_WEIGHT_BYTES[quant] if quant != "none" else bytes_per_param_compute
        )
        # In full BF16/FP16 AMP with AdamW, weights stay half-precision on device
        # while optimizer holds FP32 master weights + moments.
        if self.finetune.lower() == "full":
            weights_gb = params_b * bytes_per_param_compute
            ratio = 1.0
        else:
            frozen_gb = params_b * (1.0 - trainable_ratio) * base_weight_bytes
            adapter_gb = params_b * trainable_ratio * 2.0
            weights_gb = frozen_gb + adapter_gb
            ratio = trainable_ratio

        grad_bytes = max(2.0, bytes_per_param_compute)
        opt_bytes = _OPTIMIZER_BYTES.get(self.optimizer.lower(), 12.0)
        optimizer_grad_gb = params_b * ratio * (grad_bytes + opt_bytes)
        return weights_gb, optimizer_grad_gb

    def _activation_per_sample_gb(
        self,
        *,
        layers: int,
        hidden: int,
        mlp: int,
        grad_ckpt: bool,
    ) -> float:
        seq = float(self.max_length) * (
            self.avg_length_ratio if self.padding_free else 1.0
        )
        act_bytes = max(2.0, _DTYPE_BYTES[self.dtype.lower()])
        bytes_per_element = (
            (10.0 * hidden + 2.0 * mlp) * layers
            if not grad_ckpt
            else (2.0 * hidden * layers + 10.0 * hidden + 2.0 * mlp)
        )
        return (seq * bytes_per_element * act_bytes) / float(1024**3)

    def estimate(
        self,
        model_or_config: Any = None,
        *,
        num_params_b: float = 0.6,
        num_layers: int | None = None,
        hidden_size: int | None = None,
        intermediate_size: int | None = None,
        trainable_fraction: float | None = None,
        vram_gb: float | None = None,
    ) -> BatchSizeEstimate:
        """Compute memory breakdown and optimal train/valid/eval batch sizes."""
        total_vram = self._resolve_vram(vram_gb)
        budget_gb = max(
            0.5, total_vram * self.safety_utilization - self.reserved_overhead_gb
        )
        params_b, layers, hidden, mlp, detected_ratio = _extract_architecture_dims(
            model_or_config,
            num_params_b=num_params_b,
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            trainable_fraction=trainable_fraction,
        )
        ratio = (
            1.0
            if self.finetune.lower() == "full"
            else float(
                detected_ratio
                if detected_ratio is not None
                else self.lora_trainable_fraction
            )
        )
        weights_gb, opt_grad_gb = self._static_memory_gb(params_b, ratio)
        remaining_gb = budget_gb - weights_gb - opt_grad_gb
        if remaining_gb <= 0.05:
            raise ValueError(
                f"model static memory ({weights_gb + opt_grad_gb:.2f} GiB) exceeds "
                f"usable VRAM budget ({budget_gb:.2f} GiB); use QLoRA/int4 or low-bit optimizer"
            )

        act_no_ckpt = self._activation_per_sample_gb(
            layers=layers, hidden=hidden, mlp=mlp, grad_ckpt=False
        )
        act_with_ckpt = self._activation_per_sample_gb(
            layers=layers, hidden=hidden, mlp=mlp, grad_ckpt=True
        )
        raw_no_ckpt = int(remaining_gb // max(1e-6, act_no_ckpt))

        if self.gradient_checkpointing == "auto":
            use_ckpt = raw_no_ckpt < min(
                self.min_batch_without_ckpt, self.target_effective_batch_size
            )
        else:
            use_ckpt = bool(self.gradient_checkpointing)

        act_per_sample = act_with_ckpt if use_ckpt else act_no_ckpt
        raw_hw_max = max(1, int(remaining_gb // max(1e-6, act_per_sample)))
        hw_max_bs = _align_physical_batch(
            raw_hw_max, self.align_to, self.max_physical_batch_size
        )

        train_cap = min(hw_max_bs, self.target_effective_batch_size)
        train_bs = _align_physical_batch(train_cap, self.align_to, train_cap)
        grad_accum = max(1, math.ceil(self.target_effective_batch_size / train_bs))
        effective_bs = train_bs * grad_accum

        # Inference / validation stores weights + single-layer transient workspace only.
        eval_act_per_sample = (
            float(self.max_length)
            * (8.0 * hidden + mlp)
            * max(2.0, _DTYPE_BYTES[self.dtype.lower()])
        ) / float(1024**3)
        raw_eval = max(
            train_bs,
            int(max(0.25, budget_gb - weights_gb) // max(1e-6, eval_act_per_sample)),
        )
        eval_bs = _align_physical_batch(raw_eval, self.align_to, 256)
        valid_bs = _align_physical_batch(
            max(train_bs, eval_bs // 2), self.align_to, 128
        )
        peak_gb = weights_gb + opt_grad_gb + train_bs * act_per_sample

        note_parts: list[str] = []
        if not use_ckpt and self.gradient_checkpointing == "auto":
            note_parts.append("grad_ckpt=False selected for maximum step speed")
        elif use_ckpt and self.gradient_checkpointing == "auto":
            note_parts.append("grad_ckpt=True enabled to fit batch inside VRAM budget")
        if grad_accum == 1:
            note_parts.append("no gradient accumulation needed")

        return BatchSizeEstimate(
            train_batch_size=train_bs,
            gradient_accumulation_steps=grad_accum,
            effective_batch_size=effective_bs,
            max_hardware_train_batch_size=hw_max_bs,
            valid_batch_size=valid_bs,
            eval_batch_size=eval_bs,
            gradient_checkpointing=use_ckpt,
            vram_total_gb=round(total_vram, 2),
            vram_budget_gb=round(budget_gb, 2),
            weights_gb=round(weights_gb, 3),
            optimizer_grad_gb=round(opt_grad_gb, 3),
            activation_per_sample_mb=round(act_per_sample * 1024.0, 2),
            estimated_peak_gb=round(peak_gb, 3),
            dtype=self.dtype,
            quantization=self.quantization,
            finetune=self.finetune,
            optimizer=self.optimizer,
            padding_free=self.padding_free,
            notes="; ".join(note_parts),
        )

    def recommend_schedule(
        self,
        model_or_config: Any = None,
        *,
        sort_eval_by_length: bool = True,
        **estimate_kwargs: Any,
    ) -> Any:
        """Return a ready-to-use :class:`BatchScheduleConfig` directly."""
        return self.estimate(model_or_config, **estimate_kwargs).to_batch_schedule(
            sort_eval_by_length=sort_eval_by_length
        )

    def probe_max_batch_size(
        self,
        model: Any,
        *,
        seq_len: int | None = None,
        start_batch_size: int = 4,
        max_batch_size: int | None = None,
        steps: int = 2,
    ) -> dict[str, Any]:
        """Empirically benchmark batch sizes on live CUDA until peak throughput or OOM."""
        import time

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("probe_max_batch_size requires an active CUDA GPU")

        seq = int(seq_len or self.max_length)
        cap = int(max_batch_size or self.max_physical_batch_size)
        vocab = int(
            getattr(getattr(model, "config", None), "vocab_size", 32000) or 32000
        )
        device = next(model.parameters()).device
        was_training = model.training
        model.train()

        results: list[dict[str, Any]] = []
        bs = max(1, int(start_batch_size))
        best: dict[str, Any] | None = None

        try:
            while bs <= cap:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                try:
                    input_ids = torch.randint(
                        0, min(vocab, 30000), (bs, seq), device=device
                    )
                    mask = torch.ones((bs, seq), dtype=torch.long, device=device)
                    # Warmup + timed steps
                    for step_idx in range(steps + 1):
                        if step_idx == 1:
                            torch.cuda.synchronize(device)
                            t0 = time.perf_counter()
                        model.zero_grad(set_to_none=True)
                        out = model(input_ids=input_ids, attention_mask=mask)
                        logits = out.logits if hasattr(out, "logits") else out[0]
                        logits.float().square().mean().backward()
                    torch.cuda.synchronize(device)
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    samples_s = (bs * steps) / elapsed
                    peak_gb = torch.cuda.max_memory_allocated(device) / float(1024**3)
                    entry = {
                        "batch_size": bs,
                        "samples_per_sec": round(samples_s, 2),
                        "tokens_per_sec": round(samples_s * seq, 1),
                        "peak_vram_gb": round(peak_gb, 3),
                    }
                    results.append(entry)
                    if (
                        best is None
                        or entry["samples_per_sec"] > best["samples_per_sec"]
                    ):
                        best = entry
                    bs *= 2
                except torch.cuda.OutOfMemoryError:
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    break
        finally:
            model.train(was_training)
            torch.cuda.empty_cache()

        return {
            "seq_len": seq,
            "best": best,
            "trials": results,
        }


def estimate_batch_size(
    model_or_config: Any = None,
    *,
    vram_gb: float | None = None,
    max_length: int = 256,
    target_effective_batch_size: int = 32,
    dtype: str = "bf16",
    quantization: str = "none",
    finetune: str = "lora",
    optimizer: str = "adamw",
    gradient_checkpointing: bool | str = "auto",
    padding_free: bool = False,
    num_params_b: float = 0.6,
    num_layers: int | None = None,
    hidden_size: int | None = None,
) -> BatchSizeEstimate:
    """Convenience function wrapping :class:`BatchSizeEstimator.estimate`."""
    return BatchSizeEstimator(
        target_effective_batch_size=target_effective_batch_size,
        vram_gb=vram_gb,
        max_length=max_length,
        dtype=dtype,
        quantization=quantization,
        finetune=finetune,
        optimizer=optimizer,
        gradient_checkpointing=gradient_checkpointing,
        padding_free=padding_free,
    ).estimate(
        model_or_config,
        num_params_b=num_params_b,
        num_layers=num_layers,
        hidden_size=hidden_size,
    )
