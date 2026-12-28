# Training, Losses & HPO

> Multi-label PyTorch losses, SOTA optimizers, classification/ordinal/regression heads, PEFT LoRA, HF Trainer helpers, Numba-accelerated HEBO HPO, early stopping, and GPU auto-detection.

- **Namespace:** `kalibrium.training`
- **Modules:** `13` · **Classes:** `15` · **Functions:** `93` · **Lines:** `8,325`

## Overview

| Module | Lines | Classes | Functions | Summary |
|---|---:|---:|---:|---|
| `kalibrium.techniques` | 1059 | 1 | 26 | Modular training techniques: losses, fine-tuning modes, heads, regularisers and thresholds. |
| `kalibrium.technique_losses` | 825 | 0 | 15 | PyTorch multi-label loss implementations and factories. |
| `kalibrium.technique_optimizers` | 651 | 0 | 8 | PyTorch SOTA optimizer implementations and factories for ``kalibrium``. |
| `kalibrium.technique_modules` | 632 | 0 | 20 | PyTorch classification, ordinal & regression heads, PEFT LoRA wrappers and regularisers. |
| `kalibrium.technique_trainer` | 703 | 3 | 8 | Hugging Face Trainer integration helpers for :mod:`kalibrium.techniques`. |
| `kalibrium.hpo._base` | 71 | 0 | 0 | Shared types, optional Numba/SciPy bindings, and constants for HPO. |
| `kalibrium.hpo.kernels_numba` | 1304 | 0 | 0 | Numba-accelerated math, GP kernel, and NSGA-II MACE primitives. |
| `kalibrium.hpo.space` | 86 | 2 | 0 | Hyperparameter specification and normalised search space. |
| `kalibrium.hpo.math_utils` | 565 | 0 | 1 | Pure-NumPy GP kernels, input/output warping, and NSGA-II fallbacks. |
| `kalibrium.hpo.gp` | 310 | 0 | 0 | Anisotropic ARD Matern-5/2 + linear kernel Gaussian Process surrogate. |
| `kalibrium.hpo.optimizer` | 694 | 1 | 3 | HEBO optimizer, paired CRN LCB objective, and seed-grouped CV. |
| `kalibrium.early_stopping` | 314 | 3 | 4 | Framework-free early stopping following Lightning's evaluation order. |
| `kalibrium.acceleration` | 1111 | 5 | 8 | Modular GPU attention, kernel, quantization and torch.compile helpers. |

## `kalibrium.techniques`

Modular training techniques: losses, fine-tuning modes, heads, regularisers and thresholds.

*Source:* `src/kalibrium/techniques.py` (1059 lines)

### Classes

#### `class Technique` — One interchangeable training choice, with the evidence behind it.

- `as_row()`

### Functions

- **`get(slug)`**: Return one technique or raise with the known slugs.
- **`list_techniques(kind)`**: List the registry, optionally filtered to one kind.
- **`describe(slug)`**: Return a technique as a flat document with its defaults.
- **`lora_settings(slug, **params)`**: Resolve LoRA settings without importing torch or peft.
- **`build_loss(slug, **params)`**: Return a torch criterion for ``slug``, merged over its defaults.
- **`build_hybrid_loss(cls_slug, **params)`**: Return a combined classification + ``msc-loss`` criterion.
- **`build_regularizer(slug, **params)`**: Return the torch regulariser module for a ``kind="regularization"`` slug.
- **`rdrop_kl_loss(logits_a, logits_b, *, mode)`**: Symmetric R-Drop KL divergence across two stochastic forward passes.
- **`apply_lora(model, *, r, lora_alpha, lora_dropout, target_modules, modules_to_save, bias)`**: Wrap a sequence-classification model in LoRA adapters.
- **`detect_head(model)`**: Name of the classification head of a transformers model, or None.
- **`head_linear(model)`**: Last ``nn.Linear`` inside the classification head of ``model``.
- **`build_head(slug, in_features, num_labels, **params)`**: Return the head module for a ``kind="head"`` technique.
- **`replace_head(model, slug, **params)`**: Swap the classification head of ``model`` for ``slug`` and declare it in config.
- **`apply_declared_head(model)`**: Rebuild the head declared in ``model.config.arc_head``, if any.
- **`build_optimizer(slug, model_or_params, **params)`**: Return a PyTorch optimizer for ``slug``, merged over its defaults.
- **`load_sequence_model(backbone, loader_cls, *, attention_config, **model_kwargs)`**: Load a sequence-classification model with attention kernel resolution & fallback.
- **`prepare_sequence_model(model, tokenizer)`**: Disable decoder KV caching and propagate ``pad_token_id`` onto ``model.config``.
- **`build_training_arguments(training_args_cls, **kwargs)`**: Build ``TrainingArguments`` safely across ``transformers`` 4.x and 5.x.
- **`make_technique_trainer_class(base_cls)`**: Return a composable ``Trainer`` subclass with eval and technique mixins.
- **`scale_adam_beta2_for_batch_size(base_beta2, *, base_batch_size, target_batch_size)`**: Scale AdamW beta2 to keep token half-life constant across batch sizes.
- **`build_technique_trainer(*, model, args, criterion, train_dataset, eval_dataset, data_collator, tokenizer, compu...)`**: Build a Hugging Face ``Trainer`` wired with ``kalibrium.techniques``.
- **`build_hpo_optimizer(slug, params, **kwargs)`**: Return a pure-NumPy HPO optimizer (e.g. ``hebo``), merged over defaults.
- **`resolve_attention_backend(backend, *, fallback, use_kernels_hub)`**: Resolve an attention backend identifier cleanly without importing torch eagerly.
- **`recommend_batch_schedule(model_or_config, *, vram_gb, max_length, target_effective_batch_size, dtype, quantizati...)`**: Estimate optimal physical & effective :class:`BatchScheduleConfig` for a GPU.
- **`inspect_class_params(target)`**: Extract constructor parameters, type hints, defaults and docs from a class or instance.
- **`list_inspectable_classes()`**: Map public ``kalibrium`` class names to ``(module, attr)`` pairs.

## `kalibrium.technique_losses`

PyTorch multi-label loss implementations and factories.

*Source:* `src/kalibrium/technique_losses.py` (825 lines)

### Functions

- **`build_asl_loss(*, gamma_neg, gamma_pos, clip, reduction, eps)`**: Asymmetric Loss (Ben-Baruch et al. 2020, arXiv:2009.14119; Alibaba-MIIL/ASL).
- **`build_adaptive_asl_loss(*, gamma_neg_init, gamma_pos, clip, delta_p_target, lr_gamma, min_gamma, max_gamma, red...)`**: Adaptive Asymmetric Loss (arXiv:2009.14119 Sec. 2.6-2.7 Eq. 9-11; Alibaba-MIIL/ASL).
- **`build_zlpr_loss()`**: ZLPR loss (Su et al. 2022, arXiv:2208.02955; github.com/bojone/bert4keras).
- **`build_focal_loss(*, gamma, alpha, reduction)`**: Binary focal loss (Lin et al. 2017, arXiv:1708.02002).
- **`build_db_loss(*, class_freq, train_num, alpha, beta, mu, kappa, neg_scale, gamma, ema_momentum, reduc...)`**: Distribution-Balanced Loss (Wu et al. 2020, arXiv:2007.09654; Huang et al. 2021, arXiv:2109.04712).
- **`build_msc_loss(*, temperature, repulsion_beta, reduction)`**: Multi-Label Supervised Contrastive Loss (ABALONE L_MSC, arXiv:2404.08720 Eq. 1-5; arXiv:2212.00552).
- **`build_hybrid_msc_loss(cls_criterion, *, msc_weight, temperature, repulsion_beta)`**: Combine a classification criterion with Multi-Label SupCon on pooled features.
- **`build_coral_loss(*, num_classes, min_label, importance_weights, reduction)`**: CORAL binary rank-level BCE loss (Cao et al. 2020, arXiv:1901.07884 Eq. 2).
- **`build_corn_loss(*, num_classes, min_label, reduction)`**: CORN conditional subset ordinal loss (Shi et al. 2023, arXiv:2111.08851 Eq. 5).
- **`build_hl_gauss_loss(*, num_bins, v_min, v_max, sigma, reduction)`**: HL-Gauss histogram regression cross-entropy loss (Farebrother et al., arXiv:2403.03950).
- **`build_pinball_loss(*, quantiles, reduction)`**: Multi-quantile pinball loss for CQR regression (Romano et al., arXiv:1905.03222).
- **`build_balanced_mse_loss(*, init_noise_sigma, learn_noise_sigma, reduction)`**: Batch-based Monte Carlo Balanced MSE (Ren et al. 2022, arXiv:2203.16427).
- **`build_huber_loss(*, delta, reduction)`**: Robust Huber / Smooth L1 scalar regression loss.
- **`build_rps_loss(*, num_classes, min_label, reduction)`**: Differentiable Ranked Probability Score loss on K ordered logits (arXiv:2606.24959).
- **`build_loss(slug, **params)`**: Instantiate the torch loss module for ``slug``.

## `kalibrium.technique_optimizers`

PyTorch SOTA optimizer implementations and factories for ``kalibrium``.

*Source:* `src/kalibrium/technique_optimizers.py` (651 lines)

### Functions

- **`split_named_parameters(model_or_params, *, weight_decay)`**: Split parameters into decay / no-decay groups and tag matrix vs aux roles.
- **`build_muon_optimizer(model_or_params, *, lr, weight_decay, momentum, nesterov, ns_steps, rms_match_adamw, ca...)`**: Muon for 2D hidden matrices coupled with AdamW for 1D/embeddings/heads (arXiv:2502.16982).
- **`build_cautious_adamw_optimizer(model_or_params, *, lr, weight_decay, betas, eps)`**: Cautious AdamW (Liang et al. 2024, arXiv:2411.16085 Algorithm 1).
- **`build_c_optim_adamw_optimizer(model_or_params, *, lr, weight_decay, betas, eps, correct_bias, no_deprecation_warning,...)`**: Purpose: Build upstream C-Optim Cautious AdamW without reimplementing from scratch.
- **`build_ademamix_optimizer(model_or_params, *, lr, weight_decay, betas, alpha, t_alpha_beta3, eps)`**: AdEMAMix (Pagliardini et al. 2024, arXiv:2409.03137 Algorithm 1; apple/ml-ademamix).
- **`build_schedule_free_adamw_optimizer(model_or_params, *, lr, weight_decay, betas, eps, weight_lr_power)`**: Schedule-Free AdamW (Defazio et al. 2024, arXiv:2405.15682 Eq. 3-5; facebookresearch/schedule_free).
- **`build_soap_optimizer(model_or_params, *, lr, weight_decay, betas, eps, precondition_frequency, max_precond_dim)`**: SOAP: Adam in Shampoo's Kronecker eigenbasis (Vyas et al. 2024, arXiv:2409.11321).
- **`build_optimizer(slug, model_or_params, **params)`**: Build a SOTA PyTorch optimizer for ``slug`` with proper decay parameter grouping.

## `kalibrium.technique_modules`

PyTorch classification, ordinal & regression heads, PEFT LoRA wrappers and regularisers.

*Source:* `src/kalibrium/technique_modules.py` (632 lines)

### Functions

- **`apply_lora(model, *, r, lora_alpha, lora_dropout, target_modules, modules_to_save, bias)`**: Wrap a sequence-classification model in LoRA adapters.
- **`detect_head(model)`**: Name of the classification head of a transformers model, or None.
- **`head_linear(model)`**: Return the final ``nn.Linear`` inside the classification head of ``model``.
- **`build_msd_head(in_features, num_labels, *, num_samples, dropout)`**: Multi-Sample Dropout classification head (Inoue 2019, arXiv:1905.09788).
- **`build_cosine_head(in_features, num_labels, *, scale, learnable_scale, dropout)`**: L2-normalised cosine similarity classifier head with temperature scaling.
- **`build_reg_linear_head(in_features, *, dropout, out_bounds)`**: Linear scalar regression head with optional sigmoid range bounding.
- **`build_reg_mlp_head(in_features, *, hidden_dims, dropout, out_bounds)`**: Two-layer (or configurable) GELU MLP scalar regression head.
- **`build_coral_head(in_features, num_classes, *, dropout)`**: CORAL shared-weight rank-consistent ordinal head (arXiv:1901.07884).
- **`build_corn_head(in_features, num_classes, *, dropout)`**: CORN conditional ordinal regression head (arXiv:2111.08851).
- **`build_hl_gauss_head(in_features, num_bins, *, v_min, v_max, sigma, dropout)`**: HL-Gauss distributional histogram regression head (arXiv:2403.03950).
- **`build_quantile_head(in_features, *, quantiles, dropout, monotonic)`**: Multi-quantile regression head with optional non-crossing parametrisation.
- **`coral_logits_to_probs(logits)`**: Decode CORAL logits ``(n, K-1)`` into normalised class probabilities ``(n, K)``.
- **`corn_logits_to_probs(logits)`**: Decode CORN conditional logits ``(n, K-1)`` into class probabilities ``(n, K)``.
- **`hl_gauss_logits_to_probs(logits, *, v_min, v_max)`**: Decode HL-Gauss logits ``(n, B)`` into ``(bin_probs, expected_values)``.
- **`hl_gauss_bin_probs_to_class_probs(bin_probs, classes, *, v_min, v_max)`**: Project HL-Gauss bin mass ``(n, B)`` onto discrete ordered classes via Voronoi intervals.
- **`build_head(slug, in_features, num_labels, **params)`**: Instantiate the classification, ordinal or regression head module for ``slug``.
- **`replace_head(model, slug, params)`**: Swap the head of ``model`` and declare it in ``config.arc_head``.
- **`apply_declared_head(model)`**: Rebuild the head declared in ``model.config.arc_head``, if any.
- **`rdrop_kl_loss(logits_a, logits_b, *, mode)`**: Symmetric KL divergence between two dropout passes (Wu et al. 2021, arXiv:2106.14448 Eq. 2 & 4).
- **`build_regularizer(slug, **params)`**: Return a callable regulariser object for ``slug``.

## `kalibrium.technique_trainer`

Hugging Face Trainer integration helpers for :mod:`kalibrium.techniques`.

*Source:* `src/kalibrium/technique_trainer.py` (703 lines)

### Classes

#### `class BatchScheduleConfig` — Explicit separation of train, validation, eval/test and gradient accumulation.

- `effective_batch_size()`: Total training samples consumed per optimizer parameter update.
- `get_params()`: Return constructor parameters (scikit-learn style introspection).
- `to_dict()`: Return a JSON/YAML-serialisable configuration mapping.
- `from_training_config(train_cfg, *, train_batch_size, valid_batch_size, eval_batch_size, gradient_accumulatio...)`: Resolve split-specific batch sizes and GA from YAML defaults + overrides.

#### `class EvaluationBatchMixin` — Composable Trainer mixin separating validation/eval batch sizes and sorted eval.

- `get_eval_dataloader(eval_dataset)`: Build validation DataLoader using ``valid_batch_size`` when configured.
- `get_test_dataloader(test_dataset)`: Build test/predict DataLoader using ``eval_batch_size`` when configured.
- `evaluate_valid(eval_dataset, *, batch_size, metric_key_prefix)`: Run validation explicitly with ``valid_batch_size`` or an override.
- `predict_ordered(test_dataset, *, batch_size, sort_by_length, ignore_keys)`: Run inference using ``eval_batch_size`` and length-bucketed padding.

#### `class TechniqueLossMixin` — Composable Trainer mixin wiring ``kalibrium`` losses, R-Drop and Hybrid MSC.

- `compute_loss(model, inputs, return_outputs, **kwargs)`

### Functions

- **`scale_adam_beta2_for_batch_size(base_beta2, *, base_batch_size, target_batch_size)`**: Preserve AdamW second-moment token half-life across batch size changes.
- **`load_sequence_model(backbone, loader_cls, *, attention_config, **model_kwargs)`**: Load a transformers sequence model with GPU attention resolution and safe fallback.
- **`prepare_sequence_model(model, tokenizer)`**: Disable decoder KV caching and propagate ``pad_token_id`` onto ``model.config``.
- **`build_training_arguments(training_args_cls, **kwargs)`**: Instantiate ``TrainingArguments`` safely across ``transformers`` 4.x and 5.x.
- **`pool_last_hidden(outputs, attention_mask)`**: Attention-masked mean pooling over ``outputs.hidden_states[-1]``.
- **`schedule_free_callbacks(optimizer)`**: Return HF ``TrainerCallback`` instances when ``optimizer`` uses train/eval modes.
- **`make_technique_trainer_class(base_cls)`**: Return a concrete ``Trainer`` subclass combining eval & technique mixins.
- **`build_technique_trainer(*, model, args, criterion, train_dataset, eval_dataset, data_collator, tokenizer, compu...)`**: Build a Hugging Face ``Trainer`` wired with ``kalibrium.techniques``.

## `kalibrium.hpo._base`

Shared types, optional Numba/SciPy bindings, and constants for HPO.

*Source:* `src/kalibrium/hpo/_base.py` (71 lines)

## `kalibrium.hpo.kernels_numba`

Numba-accelerated math, GP kernel, and NSGA-II MACE primitives.

*Source:* `src/kalibrium/hpo/kernels_numba.py` (1304 lines)

## `kalibrium.hpo.space`

Hyperparameter specification and normalised search space.

*Source:* `src/kalibrium/hpo/space.py` (86 lines)

### Classes

#### `class HpoParam` — Single bounded hyperparameter with optional log or integer warping.

- `encode(value)`: Map a native parameter value into the unit interval ``[0, 1]``.
- `decode(u)`: Map a unit coordinate ``u in [0, 1]`` back to native scale.

#### `class ParameterSpace` — Ordered collection of :class:`HpoParam` bounds with unit-cube codecs.

- `dim()`
- `encode(config)`
- `encode_batch(configs)`
- `decode(u)`
- `decode_batch(U)`

## `kalibrium.hpo.math_utils`

Pure-NumPy GP kernels, input/output warping, and NSGA-II fallbacks.

*Source:* `src/kalibrium/hpo/math_utils.py` (565 lines)

### Functions

- **`rank_gaussian_warp(y, *, winsor_upper_quantile, blend_rank, rank_blend)`**: Winsorise upper outliers and apply magnitude-preserving power + light rank warping.

## `kalibrium.hpo.gp`

Anisotropic ARD Matern-5/2 + linear kernel Gaussian Process surrogate.

*Source:* `src/kalibrium/hpo/gp.py` (310 lines)

## `kalibrium.hpo.optimizer`

HEBO optimizer, paired CRN LCB objective, and seed-grouped CV.

*Source:* `src/kalibrium/hpo/optimizer.py` (694 lines)

### Classes

#### `class HEBOOptimizer` — Numba/NumPy HEBO for coupled continuous/log/int hyperparameter tuning.

- `tell(configs, scores)`: Record observed evaluation scores (lower is better).
- `n_observations()`
- `best()`: Return ``(best_config, best_score)`` among finite observed evaluations.
- `best_config()`: Return the best observed hyperparameter configuration.
- `best_score()`: Return the lowest observed objective score.
- `ask(n)`: Suggest ``n`` promising configurations in native parameter space.

### Functions

- **`paired_lcb_objective(scores, baseline_scores, *, kappa)`**: Compute paired Common Random Numbers (CRN) delta, SE, z-score, and LCB objective.
- **`seed_grouped_cv(score_matrix, baseline_scores, *, n_folds, kappa)`**: Evaluate Out-Of-Fold seed CV over an ``(n_candidates, n_seeds)`` evaluation matrix.
- **`build_hebo_optimizer(params, **kwargs)`**: Build a Numba/NumPy :class:`HEBOOptimizer` from :class:`HpoParam` or dict specs.

## `kalibrium.early_stopping`

Framework-free early stopping following Lightning's evaluation order.

*Source:* `src/kalibrium/early_stopping.py` (314 lines)

### Classes

#### `class StopReason` — Why the training loop stopped.

#### `class StopDecision` — Outcome of one :meth:`EarlyStopping.update` call.

#### `class EarlyStopping` — Track a monitored metric and decide when to stop training.

- `update(value, step)`: Evaluate one value and return the stop decision.
- `state_dict()`: Everything needed to resume the counter in another process.
- `load_state_dict(state)`: Restore a dict produced by :meth:`state_dict`.

### Functions

- **`early_stopping_from_config(cfg)`**: Build an :class:`EarlyStopping` from a ``training.early_stopping`` block.
- **`catboost_early_stopping_params(cfg)`**: Map the config block to CatBoost model params.
- **`lightgbm_early_stopping_params(cfg)`**: Map the config block to LightGBM ``fit``/``train`` kwargs.
- **`xgboost_early_stopping_params(cfg)`**: Map the config block to XGBoost ``fit`` kwargs.

## `kalibrium.acceleration`

Modular GPU attention, kernel, quantization and torch.compile helpers.

*Source:* `src/kalibrium/acceleration.py` (1111 lines)

### Classes

#### `class AttentionBackendConfig` — Configuration for Hugging Face attention kernel selection and fallback.

- `get_params()`: Return constructor parameters (scikit-learn style introspection).
- `to_dict()`: Return a JSON/YAML-serialisable configuration mapping.
- `from_config(config)`: Build from a YAML config mapping (reads ``attn_implementation`` if flat).
- `resolve(*, capability, installed)`: Resolve *backend* to a concrete ``transformers`` ``attn_implementation``.

#### `class KernelAccelerationConfig` — Training acceleration knobs (kernels, packing, FP8 and compilation).

- `get_params()`: Return constructor parameters (scikit-learn style introspection).
- `to_dict()`: Return a JSON/YAML-serialisable configuration mapping.
- `from_config(config)`: Build from a YAML training/acceleration mapping.

#### `class InferenceOptimizationConfig` — Deployment and inference optimization recipe for sequence encoders.

- `get_params()`: Return constructor parameters (scikit-learn style introspection).
- `to_dict()`: Return a JSON/YAML-serialisable configuration mapping.
- `optimize(model)`: Apply merge, quantization and optional compilation cleanly in order.

#### `class BatchSizeEstimate` — Recommended physical & effective batch sizes plus VRAM breakdown.

- `get_params()`: Return fields cleanly (scikit-learn style introspection).
- `to_dict()`: Return a JSON/YAML-serialisable dictionary.
- `to_batch_schedule(*, sort_eval_by_length)`: Convert this estimate directly into a :class:`BatchScheduleConfig`.

#### `class BatchSizeEstimator` — Estimate optimal train/valid/eval batch sizes from GPU VRAM, precision & architecture.

- `get_params()`: Return constructor parameters (scikit-learn style introspection).
- `to_dict()`: Return a JSON/YAML-serialisable configuration mapping.
- `estimate(model_or_config, *, num_params_b, num_layers, hidden_size, intermediate_size, trainable...)`: Compute memory breakdown and optimal train/valid/eval batch sizes.
- `recommend_schedule(model_or_config, *, sort_eval_by_length, **estimate_kwargs)`: Return a ready-to-use :class:`BatchScheduleConfig` directly.
- `probe_max_batch_size(model, *, seq_len, start_batch_size, max_batch_size, steps)`: Empirically benchmark batch sizes on live CUDA until peak throughput or OOM.

### Functions

- **`hardware_capabilities(*, probe_cuda)`**: Inspect available GPU architecture and installed acceleration packages.
- **`merge_lora_adapter(model)`**: Fuse PEFT LoRA adapters into base weights via ``merge_and_unload()``.
- **`quantize_model(model, method)`**: Quantize *model* in place using ``torchao.quantization.quantize_``.
- **`compile_model(model, *, mode, fullgraph, dynamic)`**: Compile a PyTorch module with ``torch.compile``.
- **`apply_fp8_training(model, *, recipe, exclude_substrings)`**: Convert backbone linear layers to ``torchao.float8`` while skipping heads/LoRA.
- **`apply_training_kernels(model, config)`**: Apply configured kernel patching, Float8 linear training, and ``torch.compile``.
- **`build_training_collator(tokenizer, *, padding_free, pad_to_multiple_of, return_flash_attn_kwargs)`**: Return a padding-free flattening collator or padded collator for Hugging Face Trainer.
- **`estimate_batch_size(model_or_config, *, vram_gb, max_length, target_effective_batch_size, dtype, quantizati...)`**: Convenience function wrapping :class:`BatchSizeEstimator.estimate`.

