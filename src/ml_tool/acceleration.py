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
``kernels``, ``liger_kernel``, ``quack``) are imported lazily so ``import ml_tool``
stays instant in CPU-only environments.
"""

from __future__ import annotations

import importlib.util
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
QUANTIZATION_METHODS: tuple[str, ...] = ("none", "int8_wo", "int4_wo", "fp8_wo", "fp8_dq")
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
    "InferenceOptimizationConfig",
    "KernelAccelerationConfig",
    "apply_fp8_training",
    "apply_training_kernels",
    "build_training_collator",
    "compile_model",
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
    }
    info: dict[str, Any] = {
        "cuda_available": False,
        "device_name": None,
        "compute_capability": None,
        "bf16_supported": False,
        "fp8_capable": False,
        "backends": backends,
    }
    if not probe_cuda or not backends["torch"]:
        return info

    import torch

    info["torch_version"] = str(torch.__version__)
    if not torch.cuda.is_available():
        return info

    major, minor = torch.cuda.get_device_capability(0)
    info["cuda_available"] = True
    info["device_name"] = str(torch.cuda.get_device_name(0))
    info["compute_capability"] = f"{major}.{minor}"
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
            "install with `pip install 'ml-tool[accel]'` or `pip install torchao`"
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
        raise ValueError(f"unknown compile_mode {mode!r}; expected one of {COMPILE_MODES}")
    import torch

    return torch.compile(model, mode=mode, fullgraph=fullgraph, dynamic=dynamic)


def apply_fp8_training(
    model: Any,
    *,
    recipe: str = "rowwise",
    exclude_substrings: tuple[str, ...] = ("classifier", "score", "classification_head", "head", "lora_"),
) -> Any:
    """Convert backbone linear layers to ``torchao.float8`` while skipping heads/LoRA."""
    if recipe not in FP8_RECIPES:
        raise ValueError(f"unknown fp8_recipe {recipe!r}; expected one of {FP8_RECIPES}")
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
        raise ValueError(
            "torchao.float8 is required for fp8_training=True: "
            "install with `pip install 'ml-tool[accel]'`"
        ) from exc

    cfg = Float8LinearConfig.from_recipe_name(recipe) if hasattr(Float8LinearConfig, "from_recipe_name") else Float8LinearConfig()

    def _module_filter(_mod: Any, fqn: str) -> bool:
        return not any(token in fqn for token in exclude_substrings)

    return convert_to_float8_training(model, config=cfg, module_filter_fn=_module_filter)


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
        suite = "liger" if _has_package("liger_kernel") else ("quack" if _has_package("quack") else "none")
    if suite == "liger":
        _patch_liger_for_model(model)
    elif suite == "quack" and not _has_package("quack"):
        raise ValueError("quack is not installed: install from `Dao-AILab/quack` (`pip install quack-kernels`)")
    elif suite not in KERNEL_SUITES:
        raise ValueError(f"unknown kernel_suite {suite!r}; expected one of {KERNEL_SUITES}")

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
