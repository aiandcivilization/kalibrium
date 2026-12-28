"""Hugging Face Trainer integration helpers for :mod:`kalibrium.techniques`.

Encapsulates model cache/padding hygiene, ``transformers`` 4.x/5.x
``TrainingArguments`` compatibility, Schedule-Free optimiser phase callbacks
(arXiv:2405.15682), explicit separation of train/valid/eval batch sizes and
gradient accumulation, length-sorted batched evaluation with order restoration,
AdamW beta2 half-life scaling (arXiv:2507.07101), and composable mixins
(:class:`EvaluationBatchMixin`, :class:`TechniqueLossMixin`) that any
project-specific ``Trainer`` can inherit cleanly.

``torch`` and ``transformers`` are imported lazily inside each helper/method so
``kalibrium`` keeps its core CLI free of heavy ML dependencies.
"""

from __future__ import annotations

import inspect
import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence


@dataclass(frozen=True)
class BatchScheduleConfig:
    """Explicit separation of train, validation, eval/test and gradient accumulation.

    Attributes:
        train_batch_size: Physical samples per forward/backward micro-batch.
        gradient_accumulation_steps: Micro-batches summed per optimizer step.
        valid_batch_size: Samples per batch during validation / early stopping.
        eval_batch_size: Samples per batch during standalone test / predict.
        sort_eval_by_length: Group evaluation batches by descending token length
            and restore exact original row order on outputs.
    """

    train_batch_size: int = 16
    gradient_accumulation_steps: int = 1
    valid_batch_size: int = 32
    eval_batch_size: int = 64
    sort_eval_by_length: bool = True

    @property
    def effective_batch_size(self) -> int:
        """Total training samples consumed per optimizer parameter update."""
        return self.train_batch_size * self.gradient_accumulation_steps

    def get_params(self) -> dict[str, Any]:
        """Return constructor parameters (scikit-learn style introspection)."""
        return asdict(self)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-serialisable configuration mapping."""
        return asdict(self)

    @classmethod
    def from_training_config(
        cls,
        train_cfg: Mapping[str, Any] | None = None,
        *,
        train_batch_size: int | None = None,
        valid_batch_size: int | None = None,
        eval_batch_size: int | None = None,
        gradient_accumulation_steps: int | None = None,
        preserve_effective_batch_size: bool = True,
        sort_eval_by_length: bool | None = None,
    ) -> "BatchScheduleConfig":
        """Resolve split-specific batch sizes and GA from YAML defaults + overrides."""
        cfg = dict(train_cfg or {})
        cfg_train = int(cfg.get("train_batch_size", 16))
        cfg_accum = int(cfg.get("gradient_accumulation_steps", 1))
        resolved_train = int(
            train_batch_size if train_batch_size is not None else cfg_train
        )
        if resolved_train <= 0:
            raise ValueError(f"train_batch_size must be positive, got {resolved_train}")

        if gradient_accumulation_steps is not None:
            resolved_accum = int(gradient_accumulation_steps)
        elif train_batch_size is not None and preserve_effective_batch_size:
            resolved_accum = max(1, (cfg_train * cfg_accum) // resolved_train)
        else:
            resolved_accum = cfg_accum
        if resolved_accum <= 0:
            raise ValueError(
                f"gradient_accumulation_steps must be positive, got {resolved_accum}"
            )

        cfg_valid = cfg.get("valid_batch_size", cfg.get("validation_batch_size"))
        cfg_eval = cfg.get("eval_batch_size", cfg.get("test_batch_size"))
        resolved_eval = int(
            eval_batch_size
            if eval_batch_size is not None
            else (cfg_eval if cfg_eval is not None else (cfg_valid or 64))
        )
        resolved_valid = int(
            valid_batch_size
            if valid_batch_size is not None
            else (cfg_valid if cfg_valid is not None else (cfg_eval or 32))
        )
        if resolved_valid <= 0 or resolved_eval <= 0:
            raise ValueError(
                f"valid_batch_size ({resolved_valid}) and eval_batch_size ({resolved_eval}) must be positive"
            )

        cfg_sort = cfg.get("sort_eval_by_length", True)
        resolved_sort = bool(
            cfg_sort if sort_eval_by_length is None else sort_eval_by_length
        )
        return cls(
            train_batch_size=resolved_train,
            gradient_accumulation_steps=resolved_accum,
            valid_batch_size=resolved_valid,
            eval_batch_size=resolved_eval,
            sort_eval_by_length=resolved_sort,
        )


def scale_adam_beta2_for_batch_size(
    base_beta2: float,
    *,
    base_batch_size: int,
    target_batch_size: int,
) -> float:
    """Preserve AdamW second-moment token half-life across batch size changes.

    Implements Eq. (2) of Marek et al. (arXiv:2507.07101):
    ``beta2_target = base_beta2 ** (target_batch_size / base_batch_size)``
    so small-batch runs without gradient accumulation keep EMA variance stability.
    """
    if not (0.0 < float(base_beta2) < 1.0):
        raise ValueError(f"base_beta2 must lie in (0, 1), got {base_beta2}")
    if base_batch_size <= 0 or target_batch_size <= 0:
        raise ValueError("base_batch_size and target_batch_size must be positive")
    scaled = math.pow(
        float(base_beta2), float(target_batch_size) / float(base_batch_size)
    )
    return min(0.999999, max(1e-6, scaled))


class _OrderedDatasetView:
    """Zero-copy reordered dataset view for length-grouped evaluation."""

    def __init__(self, dataset: Any, indices: Sequence[int]) -> None:
        self._dataset = dataset
        self._indices = [int(i) for i in indices]

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> Any:
        return self._dataset[self._indices[idx]]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dataset, name)


def _sample_length(sample: Any) -> int | None:
    if not isinstance(sample, dict):
        return None
    mask = sample.get("attention_mask")
    if mask is not None:
        return int(sum(int(x != 0) for x in mask))
    ids = sample.get("input_ids")
    if ids is not None:
        return len(ids)
    return None


def _length_order(dataset: Any) -> list[int] | None:
    n = len(dataset)
    if n <= 1:
        return None
    lengths: list[int] = []
    for idx in range(n):
        length = _sample_length(dataset[idx])
        if length is None:
            return None
        lengths.append(length)
    if min(lengths) == max(lengths):
        return None
    return sorted(range(n), key=lambda idx: lengths[idx], reverse=True)


def _restore_order(value: Any, inverse_order: list[int]) -> Any:
    import numpy as np

    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(_restore_order(part, inverse_order) for part in value)
    if isinstance(value, list):
        return [_restore_order(part, inverse_order) for part in value]
    arr = np.asarray(value)
    if arr.ndim >= 1 and arr.shape[0] == len(inverse_order):
        return arr[inverse_order]
    return value


def load_sequence_model(
    backbone: str,
    loader_cls: Any = None,
    *,
    attention_config: Any = None,
    **model_kwargs: Any,
) -> Any:
    """Load a transformers sequence model with GPU attention resolution and safe fallback.

    Supports explicit ``attn_implementation`` values, Hugging Face Hub kernel
    repositories (for example ``"kernels-community/flash-attn3"`` or
    ``"kernels-community/flash-attn4"``), or ``"auto"`` via
    :class:`kalibrium.acceleration.AttentionBackendConfig`. When the chosen backend
    is rejected by a model architecture (such as ``DebertaV2`` rejecting ``sdpa``)
    or its optional kernel package is absent, retries once with the configured
    fallback (``"eager"`` or ``"sdpa"``).
    """
    from kalibrium.acceleration import AttentionBackendConfig

    if loader_cls is None:
        from transformers import AutoModelForSequenceClassification

        loader_cls = AutoModelForSequenceClassification

    kwargs = dict(model_kwargs)
    attn_cfg = (
        attention_config
        if isinstance(attention_config, AttentionBackendConfig)
        else AttentionBackendConfig.from_config(
            attention_config
            if isinstance(attention_config, dict)
            else {"attn_implementation": kwargs.get("attn_implementation", "sdpa")}
            if kwargs.get("attn_implementation") is not None
            else None
        )
    )
    resolved_attn = (
        attn_cfg.resolve()
        if ("attn_implementation" in kwargs or attention_config is not None)
        else None
    )
    if resolved_attn is not None:
        kwargs["attn_implementation"] = resolved_attn

    try:
        return loader_cls.from_pretrained(backbone, **kwargs)
    except ImportError:
        if resolved_attn and resolved_attn not in {"sdpa", "eager"}:
            print(
                f"[kalibrium] attn_implementation={resolved_attn!r} package missing for {backbone}; "
                "falling back to 'sdpa'"
            )
            kwargs["attn_implementation"] = "sdpa"
            return loader_cls.from_pretrained(backbone, **kwargs)
        raise
    except ValueError as exc:
        msg = str(exc).lower()
        fallback = attn_cfg.fallback or "eager"
        if (
            resolved_attn
            and resolved_attn != fallback
            and (
                "does not support" in msg
                or "scaled_dot_product_attention" in msg
                or "eager" in msg
                or "flash_attn" in msg
                or "kernels" in msg
            )
        ):
            print(
                f"[kalibrium] attn_implementation={resolved_attn!r} unsupported for {backbone}; "
                f"falling back to {fallback!r}"
            )
            kwargs["attn_implementation"] = fallback
            return loader_cls.from_pretrained(backbone, **kwargs)
        raise


def prepare_sequence_model(model: Any, tokenizer: Any | None = None) -> Any:
    """Disable decoder KV caching and propagate ``pad_token_id`` onto ``model.config``."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return model
    if getattr(cfg, "use_cache", None) is True:
        # Decoder-only backbones allocate KV caches by default; disable during
        # fine-tuning/eval so Trainer never stores or gathers past key-values.
        cfg.use_cache = False
    if (
        tokenizer is not None
        and getattr(cfg, "pad_token_id", None) is None
        and getattr(tokenizer, "pad_token_id", None) is not None
    ):
        cfg.pad_token_id = tokenizer.pad_token_id
    return model


def build_training_arguments(
    training_args_cls: type[Any] | None = None, **kwargs: Any
) -> Any:
    """Instantiate ``TrainingArguments`` safely across ``transformers`` 4.x and 5.x.

    ``transformers >= 5.x`` removed ``warmup_ratio`` (now expecting a ``< 1.0``
    fraction on ``warmup_steps``) and dropped legacy options such as
    ``group_by_length``. Filters keyword arguments against ``__init__``'s
    signature rather than hardcoding a single library version.
    """
    if training_args_cls is None:
        from transformers import TrainingArguments

        training_args_cls = TrainingArguments

    params = inspect.signature(training_args_cls.__init__).parameters
    resolved = dict(kwargs)
    if "warmup_ratio" not in params and "warmup_steps" in params:
        warmup_ratio = resolved.pop("warmup_ratio", None)
        if resolved.get("warmup_steps") is None and warmup_ratio is not None:
            resolved["warmup_steps"] = float(warmup_ratio)

    filtered = {k: v for k, v in resolved.items() if k in params and v is not None}
    # Preserve explicit None for keys like save_total_limit if requested.
    if "save_total_limit" in params and "save_total_limit" in resolved:
        filtered["save_total_limit"] = resolved["save_total_limit"]
    return training_args_cls(**filtered)


def pool_last_hidden(outputs: Any, attention_mask: Any = None) -> Any:
    """Attention-masked mean pooling over ``outputs.hidden_states[-1]``."""
    hidden = outputs.hidden_states[-1]
    if attention_mask is None:
        return hidden.mean(dim=1)
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)


def schedule_free_callbacks(optimizer: Any) -> list[Any]:
    """Return HF ``TrainerCallback`` instances when ``optimizer`` uses train/eval modes."""
    if optimizer is None or not hasattr(optimizer, "eval"):
        return []
    from transformers import TrainerCallback

    class _ScheduleFreeCallback(TrainerCallback):
        def on_step_begin(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            optimizer.train()

        def on_evaluate(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            optimizer.eval()

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            optimizer.eval()

        def on_train_end(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            optimizer.eval()

    return [_ScheduleFreeCallback()]


def _stripped_output(outputs: Any) -> Any:
    """Keep only ``logits`` so eval/predict never gathers 29-layer hidden tensors."""
    from transformers.modeling_outputs import SequenceClassifierOutput

    return SequenceClassifierOutput(logits=outputs.logits)


def _rdrop_hybrid_loss(
    criterion: Any,
    regularizer: Any,
    outputs_a: Any,
    outputs_b: Any,
    attention_mask: Any,
    labels: Any,
) -> Any:
    from kalibrium.technique_modules import rdrop_kl_loss

    feats_a = pool_last_hidden(outputs_a, attention_mask)
    feats_b = pool_last_hidden(outputs_b, attention_mask)
    sup = 0.5 * (
        criterion(outputs_a.logits, labels, features=feats_a)
        + criterion(outputs_b.logits, labels, features=feats_b)
    )
    return sup + regularizer.alpha * rdrop_kl_loss(
        outputs_a.logits, outputs_b.logits, mode=regularizer.mode
    )


class EvaluationBatchMixin:
    """Composable Trainer mixin separating validation/eval batch sizes and sorted eval.

    Combine with Hugging Face ``Trainer`` (or custom subclasses) via inheritance::

        class MyTrainer(EvaluationBatchMixin, TechniqueLossMixin, Trainer): ...

    Separates mid-training validation batching (``valid_batch_size``) from
    standalone test/prediction batching (``eval_batch_size``) and supports
    descending-length dynamic batching in :meth:`predict_ordered` with exact
    row-order restoration.
    """

    def __init__(
        self,
        *args: Any,
        valid_batch_size: int | None = None,
        eval_batch_size: int | None = None,
        sort_eval_by_length: bool = True,
        **kwargs: Any,
    ) -> None:
        self._ml_valid_batch_size = valid_batch_size
        self._ml_eval_batch_size = eval_batch_size
        self._ml_sort_eval_by_length = bool(sort_eval_by_length)
        super().__init__(*args, **kwargs)

    @contextmanager
    def _temporary_eval_batch_size(self, batch_size: int | None) -> Generator[None]:
        args = getattr(self, "args", None)
        if args is None or batch_size is None:
            yield
            return
        previous = getattr(args, "per_device_eval_batch_size", None)
        args.per_device_eval_batch_size = int(batch_size)
        try:
            yield
        finally:
            if previous is not None:
                args.per_device_eval_batch_size = previous

    def get_eval_dataloader(self, eval_dataset: Any = None) -> Any:
        """Build validation DataLoader using ``valid_batch_size`` when configured."""
        target = getattr(self, "_ml_valid_batch_size", None)
        base = cast("Any", super())
        with self._temporary_eval_batch_size(target):
            return base.get_eval_dataloader(eval_dataset)

    def get_test_dataloader(self, test_dataset: Any) -> Any:
        """Build test/predict DataLoader using ``eval_batch_size`` when configured."""
        target = getattr(self, "_ml_eval_batch_size", None)
        base = cast("Any", super())
        with self._temporary_eval_batch_size(target):
            return base.get_test_dataloader(test_dataset)

    def evaluate_valid(
        self,
        eval_dataset: Any = None,
        *,
        batch_size: int | None = None,
        metric_key_prefix: str = "eval",
    ) -> dict[str, float]:
        """Run validation explicitly with ``valid_batch_size`` or an override."""
        target = (
            batch_size
            if batch_size is not None
            else getattr(self, "_ml_valid_batch_size", None)
        )
        base = cast("Any", super())
        with self._temporary_eval_batch_size(target):
            return base.evaluate(
                eval_dataset=eval_dataset,
                metric_key_prefix=metric_key_prefix,
            )

    def predict_ordered(
        self,
        test_dataset: Any,
        *,
        batch_size: int | None = None,
        sort_by_length: bool | None = None,
        ignore_keys: list[str] | None = None,
    ) -> Any:
        """Run inference using ``eval_batch_size`` and length-bucketed padding.

        When ``sort_by_length`` is enabled and the dataset carries tokenized
        inputs, rows are sorted by descending token length so dynamic padding
        stays tight within each batch, then unsorted back to exact input order.
        """
        from transformers.trainer_utils import PredictionOutput

        target = (
            batch_size
            if batch_size is not None
            else getattr(self, "_ml_eval_batch_size", None)
        )
        use_sort = (
            getattr(self, "_ml_sort_eval_by_length", True)
            if sort_by_length is None
            else bool(sort_by_length)
        )
        order = _length_order(test_dataset) if use_sort else None
        ordered_ds = (
            test_dataset
            if order is None
            else (
                test_dataset.select(order)
                if hasattr(test_dataset, "select")
                else _OrderedDatasetView(test_dataset, order)
            )
        )
        base = cast("Any", super())
        with self._temporary_eval_batch_size(target):
            out = base.predict(ordered_ds, ignore_keys=ignore_keys)
        if order is None:
            return out
        inverse = [0] * len(order)
        for sorted_pos, original_idx in enumerate(order):
            inverse[original_idx] = sorted_pos
        return PredictionOutput(
            predictions=_restore_order(out.predictions, inverse),
            label_ids=_restore_order(out.label_ids, inverse),
            metrics=out.metrics,
        )


class TechniqueLossMixin:
    """Composable Trainer mixin wiring ``kalibrium`` losses, R-Drop and Hybrid MSC."""

    criterion: Any = None
    regularizer: Any = None
    use_hybrid_msc: bool = False

    def __init__(
        self,
        *args: Any,
        criterion: Any = None,
        regularizer: Any = None,
        use_hybrid_msc: bool | None = None,
        **kwargs: Any,
    ) -> None:
        self._ml_criterion = criterion if criterion is not None else self.criterion
        self._ml_regularizer = (
            regularizer if regularizer is not None else self.regularizer
        )
        self._ml_use_hybrid_msc = (
            bool(use_hybrid_msc)
            if use_hybrid_msc is not None
            else bool(self.use_hybrid_msc)
        )
        super().__init__(*args, **kwargs)

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        **kwargs: Any,
    ) -> Any:
        criterion = getattr(self, "_ml_criterion", self.criterion)
        if criterion is None:
            base = cast("Any", super())
            return base.compute_loss(
                model, inputs, return_outputs=return_outputs, **kwargs
            )
        regularizer = getattr(self, "_ml_regularizer", self.regularizer)
        use_hybrid_msc = getattr(self, "_ml_use_hybrid_msc", self.use_hybrid_msc)
        labels = inputs.pop("labels").float()
        forward_inputs = dict(inputs)
        need_hidden = use_hybrid_msc and model.training
        if need_hidden:
            forward_inputs["output_hidden_states"] = True

        if regularizer is not None and model.training:
            outputs_a = model(**forward_inputs)
            outputs_b = model(**forward_inputs)
            if need_hidden:
                loss = _rdrop_hybrid_loss(
                    criterion,
                    regularizer,
                    outputs_a,
                    outputs_b,
                    forward_inputs.get("attention_mask"),
                    labels,
                )
            else:
                loss = regularizer(
                    criterion, outputs_a.logits, outputs_b.logits, labels
                )
            return (loss, _stripped_output(outputs_a)) if return_outputs else loss

        outputs = model(**forward_inputs)
        if need_hidden:
            feats = pool_last_hidden(outputs, forward_inputs.get("attention_mask"))
            loss = criterion(outputs.logits, labels, features=feats)
        else:
            loss = criterion(outputs.logits, labels)
        return (loss, _stripped_output(outputs)) if return_outputs else loss


def make_technique_trainer_class(base_cls: type[Any] | None = None) -> type[Any]:
    """Return a concrete ``Trainer`` subclass combining eval & technique mixins."""
    if base_cls is None:
        from transformers import Trainer

        base_cls = Trainer

    class TechniqueTrainer(EvaluationBatchMixin, TechniqueLossMixin, base_cls):  # type: ignore[valid-type, misc]
        """Hugging Face ``Trainer`` with separated eval batching and ``kalibrium`` losses."""

    TechniqueTrainer.__name__ = f"TechniqueTrainer[{base_cls.__name__}]"
    return TechniqueTrainer


def build_technique_trainer(
    *,
    model: Any,
    args: Any,
    criterion: Any,
    train_dataset: Any = None,
    eval_dataset: Any = None,
    data_collator: Any = None,
    tokenizer: Any = None,
    compute_metrics: Any = None,
    regularizer: Any = None,
    use_hybrid_msc: bool = False,
    optimizer: Any = None,
    lr_scheduler: Any = None,
    callbacks: list[Any] | None = None,
    trainer_cls: type[Any] | None = None,
    batch_config: BatchScheduleConfig | None = None,
    valid_batch_size: int | None = None,
    eval_batch_size: int | None = None,
    sort_eval_by_length: bool | None = None,
    acceleration: Any = None,
    padding_free: bool | None = None,
) -> Any:
    """Build a Hugging Face ``Trainer`` wired with ``kalibrium.techniques``.

    Supports separated ``valid_batch_size`` / ``eval_batch_size`` (via
    :class:`EvaluationBatchMixin` or :class:`BatchScheduleConfig`), length-sorted
    evaluation, padding-free flattening (:class:`KernelAccelerationConfig`),
    custom losses, R-Drop dual forward passes (arXiv:2106.14448), hybrid MSC
    (arXiv:2509.11579), ``liger-kernel``/``quack`` patching, Float8 linear
    training, ``torch.compile``, and Schedule-Free optimiser callbacks.
    """
    from kalibrium.acceleration import (
        KernelAccelerationConfig,
        apply_training_kernels,
        build_training_collator,
    )

    accel_cfg = (
        acceleration
        if isinstance(acceleration, KernelAccelerationConfig)
        else KernelAccelerationConfig.from_config(acceleration)
        if isinstance(acceleration, dict)
        else KernelAccelerationConfig(padding_free=bool(padding_free))
        if padding_free is not None
        else None
    )
    active_model = (
        apply_training_kernels(model, accel_cfg) if accel_cfg is not None else model
    )
    use_padding_free = bool(
        padding_free
        if padding_free is not None
        else (accel_cfg.padding_free if accel_cfg else False)
    )
    resolved_collator = data_collator
    if resolved_collator is None and (tokenizer is not None or use_padding_free):
        resolved_collator = build_training_collator(
            tokenizer,
            padding_free=use_padding_free,
        )

    resolved_cls = make_technique_trainer_class(trainer_cls)
    resolved_valid_bs = (
        valid_batch_size
        if valid_batch_size is not None
        else (batch_config.valid_batch_size if batch_config is not None else None)
    )
    resolved_eval_bs = (
        eval_batch_size
        if eval_batch_size is not None
        else (batch_config.eval_batch_size if batch_config is not None else None)
    )
    resolved_sort = (
        bool(sort_eval_by_length)
        if sort_eval_by_length is not None
        else (batch_config.sort_eval_by_length if batch_config is not None else True)
    )

    merged_callbacks = [*(callbacks or []), *schedule_free_callbacks(optimizer)]
    trainer_kwargs: dict[str, Any] = {
        "model": active_model,
        "args": args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": resolved_collator,
        "compute_metrics": compute_metrics,
        "callbacks": merged_callbacks or None,
        "criterion": criterion,
        "regularizer": regularizer,
        "use_hybrid_msc": use_hybrid_msc,
        "valid_batch_size": resolved_valid_bs,
        "eval_batch_size": resolved_eval_bs,
        "sort_eval_by_length": resolved_sort,
    }
    if optimizer is not None or lr_scheduler is not None:
        trainer_kwargs["optimizers"] = (optimizer, lr_scheduler)
    return resolved_cls(**trainer_kwargs)
