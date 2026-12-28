"""Modular training techniques: losses, fine-tuning modes, heads, regularisers and thresholds.

One registry, so a study varies the trick without touching the training script:

    from kalibrium.techniques import build_loss, list_techniques
    criterion = build_loss("asymmetric-loss", gamma_neg=4, gamma_pos=0, clip=0.05)

Every entry carries ``graph_ref`` (the ``arxiv-cli graph`` node) and ``source``
with exact arXiv IDs and upstream GitHub repos. Importing this module never
imports torch, so ``kalibrium technique list`` stays fast in bare environments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
from typing import Any

KINDS: tuple[str, ...] = (
    "loss",
    "finetune",
    "head",
    "optimizer",
    "regularization",
    "threshold",
    "hyperparameter-tuning",
    "attention",
    "acceleration",
)


@dataclass(frozen=True)
class Technique:
    """One interchangeable training choice, with the evidence behind it."""

    slug: str
    name: str
    kind: str
    summary: str
    graph_ref: str = ""
    source: str = ""
    default_params: dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "kind": self.kind,
            "name": self.name,
            "graph_ref": self.graph_ref,
            "summary": self.summary,
        }


TECHNIQUES: tuple[Technique, ...] = (
    # -- losses ---------------------------------------------------------
    Technique(
        slug="bce",
        name="Binary cross-entropy",
        kind="loss",
        summary="Per-label sigmoid + BCEWithLogits. Simple baseline; can under-emphasise rare positives under heavy negative skew.",
        source="torch.nn.BCEWithLogitsLoss",
        default_params={"reduction": "mean", "pos_weight": None},
    ),
    Technique(
        slug="asymmetric-loss",
        name="Asymmetric Loss (ASL)",
        kind="loss",
        summary="Separate gamma for positives and negatives + probability clipping, stopping easy negatives from dominating the gradient.",
        graph_ref="math_technique:asymmetric-loss",
        source="arXiv:2009.14119; https://github.com/Alibaba-MIIL/ASL (MIT)",
        default_params={
            "gamma_neg": 4.0,
            "gamma_pos": 0.0,
            "clip": 0.05,
            "reduction": "sum",
        },
    ),
    Technique(
        slug="adaptive-asl",
        name="Adaptive Asymmetric Loss",
        kind="loss",
        summary="Dynamic ASL updating gamma_neg per step to hold a target positive-negative probability gap delta_p.",
        graph_ref="math_technique:adaptive-asymmetric-loss",
        source="arXiv:2009.14119 (Sec. 2.7); https://github.com/Alibaba-MIIL/ASL (MIT)",
        default_params={
            "gamma_neg_init": 4.0,
            "gamma_pos": 0.0,
            "clip": 0.05,
            "delta_p_target": 0.1,
            "lr_gamma": 0.1,
            "reduction": "mean",
        },
    ),
    Technique(
        slug="zlpr-loss",
        name="ZLPR loss",
        kind="loss",
        summary="Zero-bounded log-sum-exp + pairwise ranking: handles variable positive counts per text without thresholding in the loss.",
        graph_ref="math_technique:zlpr-loss",
        source="arXiv:2208.02955; https://github.com/bojone/bert4keras (Apache-2.0)",
        default_params={},
    ),
    Technique(
        slug="db-loss",
        name="Distribution-Balanced Loss (DB-Loss)",
        kind="loss",
        summary="Co-occurrence re-balanced weighting + Negative-Tolerant Regularization + focal term for long-tail multi-label classification.",
        graph_ref="math_technique:distribution-balanced-loss",
        source="arXiv:2007.09654; arXiv:2109.04712; https://github.com/wutong16/DistributionBalancedLoss",
        default_params={
            "alpha": 0.1,
            "beta": 10.0,
            "mu": 0.2,
            "kappa": 0.05,
            "neg_scale": 2.0,
            "gamma": 2.0,
            "reduction": "mean",
        },
    ),
    Technique(
        slug="msc-loss",
        name="Multi-Label Supervised Contrastive Loss (MSC)",
        kind="loss",
        summary="Jaccard-weighted supervised contrastive loss over pooled representations with repulsion balance for long-tail twin labels.",
        graph_ref="math_technique:multilabel-supervised-contrastive",
        source="arXiv:2404.08720 (ABALONE L_MSC Eq. 1-5); arXiv:2212.00552",
        default_params={
            "temperature": 0.07,
            "repulsion_beta": 0.5,
            "msc_weight": 0.2,
            "reduction": "mean",
        },
    ),
    Technique(
        slug="focal-loss",
        name="Binary focal loss",
        kind="loss",
        summary="Symmetric down-weighting of easy examples; lighter alternative to ASL or DB-Loss when imbalance is mild.",
        source="arXiv:1708.02002 (Lin et al. 2017)",
        default_params={"gamma": 2.0, "alpha": 0.25, "reduction": "mean"},
    ),
    Technique(
        slug="coral-loss",
        name="CORAL ordinal regression loss",
        kind="loss",
        summary="Rank-consistent ordinal binary cross-entropy across K-1 cumulative rank thresholds P(y > k).",
        graph_ref="technique:coral-ordinal-regression",
        source="arXiv:1901.07884 (Cao et al. 2020)",
        default_params={
            "num_classes": 4,
            "min_label": 1.0,
            "importance_weights": None,
            "reduction": "mean",
        },
    ),
    Technique(
        slug="corn-loss",
        name="CORN conditional ordinal loss",
        kind="loss",
        summary="Conditional subset binary cross-entropy over S_k={y>=k} enforcing monotonic rank probabilities without weight-sharing constraints.",
        graph_ref="technique:corn-ordinal-regression",
        source="arXiv:2111.08851 (Shi et al. 2023)",
        default_params={"num_classes": 4, "min_label": 1.0, "reduction": "mean"},
    ),
    Technique(
        slug="hl-gauss-loss",
        name="HL-Gauss histogram regression loss",
        kind="loss",
        summary="Cross-entropy against Gaussian-smoothed soft histogram targets over continuous value bins; prevents MSE regression shrinkage.",
        graph_ref="technique:hl-gauss-histogram-loss",
        source="arXiv:2403.03950 (Farebrother et al. 2024)",
        default_params={
            "num_bins": 32,
            "v_min": 1.0,
            "v_max": 4.0,
            "sigma": None,
            "reduction": "mean",
        },
    ),
    Technique(
        slug="pinball-loss",
        name="Multi-quantile pinball loss",
        kind="loss",
        summary="Asymmetric tilted L1 loss across quantile levels for distribution-free CQR prediction intervals.",
        graph_ref="technique:conformalized-quantile-regression",
        source="arXiv:1905.03222 (Romano et al. 2019)",
        default_params={"quantiles": [0.05, 0.5, 0.95], "reduction": "mean"},
    ),
    Technique(
        slug="balanced-mse",
        name="Balanced MSE (BMC)",
        kind="loss",
        summary="Batch Monte Carlo contrastive MSE counteracting minority shrinkage on skewed ordinal/continuous label distributions.",
        graph_ref="technique:balanced-mse",
        source="arXiv:2203.16427 (Ren et al. 2022)",
        default_params={
            "init_noise_sigma": 0.75,
            "learn_noise_sigma": False,
            "reduction": "mean",
        },
    ),
    Technique(
        slug="huber-loss",
        name="Huber scalar regression loss",
        kind="loss",
        summary="Smooth L1 loss transitioning from quadratic near zero to linear for large residuals.",
        source="torch.nn.functional.huber_loss",
        default_params={"delta": 0.5, "reduction": "mean"},
    ),
    Technique(
        slug="rps-loss",
        name="Ranked Probability Score loss",
        kind="loss",
        summary="Proper scoring rule penalising squared cumulative distribution distance over ordered labels.",
        graph_ref="technique:rps-ordinal-conformal-prediction",
        source="arXiv:2606.24959",
        default_params={"num_classes": 4, "min_label": 1.0, "reduction": "mean"},
    ),
    # -- fine-tuning modes ---------------------------------------------
    Technique(
        slug="full-finetune",
        name="Full fine-tuning",
        kind="finetune",
        summary="Every weight moves. Default for 150M-600M encoders on thousands of rows; beats LoRA at that scale.",
        graph_ref="math_technique:embedding-head-finetuning",
        source="arXiv:2512.12677",
        default_params={"learning_rate": 2e-5},
    ),
    Technique(
        slug="lora",
        name="LoRA adapters",
        kind="finetune",
        summary="Frozen base + low-rank adapters. Saves VRAM; forces the classification head into modules_to_save.",
        graph_ref="math_technique:lora-encoder-finetuning",
        source="arXiv:2405.09673; https://github.com/huggingface/peft (Apache-2.0)",
        default_params={
            "r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "learning_rate": 2e-4,
            "target_modules": "all-linear",
            "modules_to_save": ["classifier"],
        },
    ),
    Technique(
        slug="qlora",
        name="QLoRA (4-bit base + LoRA)",
        kind="finetune",
        summary="4-bit NF4 base + trainable LoRA adapters and head for larger 2B-7B models.",
        graph_ref="math_technique:qlora",
        source="arXiv:2305.14314; https://github.com/huggingface/peft (Apache-2.0)",
        default_params={
            "r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "quant_type": "nf4",
            "double_quant": True,
            "learning_rate": 2e-4,
        },
    ),
    Technique(
        slug="head-only",
        name="Head only",
        kind="finetune",
        summary="Freeze the encoder and fit only the classification head as a linear-probe baseline.",
        default_params={"learning_rate": 1e-3},
    ),
    # -- heads ----------------------------------------------------------
    Technique(
        slug="linear-head",
        name="Linear head",
        kind="head",
        summary="One dense layer on the pooled representation; compact and harder to overfit on small label sets.",
        default_params={"dropout": 0.0},
    ),
    Technique(
        slug="mlp-head",
        name="MLP head",
        kind="head",
        summary="Two dense layers with GELU and dropout; kept for parity with legacy SetFit heads.",
        default_params={"hidden_dims": [256], "dropout": 0.3},
    ),
    Technique(
        slug="msd-head",
        name="Multi-Sample Dropout head (MSD)",
        kind="head",
        summary="K parallel dropout masks feeding one shared linear layer and averaging logits for cheap variance reduction.",
        graph_ref="math_technique:multi-sample-dropout",
        source="arXiv:1905.09788 (Inoue 2019)",
        default_params={"num_samples": 5, "dropout": 0.5},
    ),
    Technique(
        slug="cosine-head",
        name="Cosine classifier head",
        kind="head",
        summary="L2-normalised feature and weight vectors with learnable temperature scale to bound logits and protect rare tails.",
        graph_ref="math_technique:embedding-head-finetuning",
        source="arXiv:2404.08720; arXiv:2510.11160",
        default_params={"scale": 16.0, "learnable_scale": True, "dropout": 0.1},
    ),
    Technique(
        slug="reg-linear-head",
        name="Linear scalar regression head",
        kind="head",
        summary="Dropout + single linear projection with optional sigmoid range bounding [v_min, v_max].",
        graph_ref="math_technique:embedding-head-finetuning",
        source="kalibrium.technique_modules.build_reg_linear_head",
        default_params={"dropout": 0.1, "out_bounds": [1.0, 4.0]},
    ),
    Technique(
        slug="reg-mlp-head",
        name="MLP scalar regression head",
        kind="head",
        summary="GELU MLP regression head with optional sigmoid range bounding [v_min, v_max].",
        graph_ref="math_technique:embedding-head-finetuning",
        source="kalibrium.technique_modules.build_reg_mlp_head",
        default_params={"hidden_dims": [256], "dropout": 0.2, "out_bounds": [1.0, 4.0]},
    ),
    Technique(
        slug="coral-head",
        name="CORAL ordinal rank-logits head",
        kind="head",
        summary="Shared projection vector + K-1 rank-specific biases guaranteeing consistent cumulative ordinal probabilities.",
        graph_ref="technique:coral-ordinal-regression",
        source="arXiv:1901.07884",
        default_params={"num_classes": 4, "dropout": 0.1},
    ),
    Technique(
        slug="corn-head",
        name="CORN conditional ordinal head",
        kind="head",
        summary="Linear projection to K-1 conditional rank logits for chain-rule ordinal decoding.",
        graph_ref="technique:corn-ordinal-regression",
        source="arXiv:2111.08851",
        default_params={"num_classes": 4, "dropout": 0.1},
    ),
    Technique(
        slug="hl-gauss-head",
        name="HL-Gauss histogram regression head",
        kind="head",
        summary="Projection to M bin logits over [v_min, v_max] for continuous expectation and discrete ordinal decoding.",
        graph_ref="technique:hl-gauss-histogram-loss",
        source="arXiv:2403.03950",
        default_params={
            "num_bins": 32,
            "v_min": 1.0,
            "v_max": 4.0,
            "sigma": None,
            "dropout": 0.1,
        },
    ),
    Technique(
        slug="quantile-head",
        name="Multi-quantile regression head",
        kind="head",
        summary="Predicts multiple conditional quantiles (e.g. q05, q50, q95) with optional monotonic non-crossing parametrisation.",
        graph_ref="technique:conformalized-quantile-regression",
        source="arXiv:1905.03222",
        default_params={
            "quantiles": [0.05, 0.5, 0.95],
            "dropout": 0.1,
            "monotonic": True,
        },
    ),
    # -- optimisers -----------------------------------------------------
    Technique(
        slug="adamw",
        name="AdamW (Decoupled Weight Decay)",
        kind="optimizer",
        summary="Standard adaptive first/second moments with decoupled weight decay (no decay on biases/norms).",
        source="arXiv:1711.05101; torch.optim.AdamW",
        default_params={
            "lr": 2e-5,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
        },
    ),
    Technique(
        slug="muon",
        name="Muon (Matrix Orthogonalised Momentum + AdamW)",
        kind="optimizer",
        summary="Newton-Schulz orthogonalisation of 2D hidden Nesterov momentum with Moonshot RMS matching + AdamW for 1D/embeddings/head.",
        graph_ref="math_technique:muon-optimizer",
        source="arXiv:2502.16982 (Eq. 1-4); https://github.com/KellerJordan/Muon",
        default_params={
            "lr": 2e-5,
            "weight_decay": 0.01,
            "momentum": 0.95,
            "nesterov": True,
            "ns_steps": 5,
            "rms_match_adamw": True,
            "cautious": False,
        },
    ),
    Technique(
        slug="cautious-adamw",
        name="Cautious AdamW (C-AdamW)",
        kind="optimizer",
        summary="Applies sign-alignment masking (u*g > 0) rescaled by 1/mean(m) on AdamW updates for monotonic descent.",
        graph_ref="math_technique:cautious-optimizer",
        source="arXiv:2411.16085 (Algorithm 1)",
        default_params={
            "lr": 2e-5,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
        },
    ),
    Technique(
        slug="c-adamw",
        name="C-AdamW (kyleliang919/C-Optim)",
        kind="optimizer",
        summary="Upstream C-Optim Cautious AdamW copied from kyleliang919/C-Optim (exp_avg*grad > 0 mask, decoupled WD, DTensor & async foreach).",
        graph_ref="math_technique:cautious-optimizer",
        source="arXiv:2411.16085 (ICLR 2026); https://github.com/kyleliang919/C-Optim (MIT, commit a506ee3)",
        default_params={
            "lr": 2e-5,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "correct_bias": True,
            "no_deprecation_warning": True,
            "foreach": False,
        },
    ),
    Technique(
        slug="ademamix",
        name="AdEMAMix (Dual-EMA Momentum)",
        kind="optimizer",
        summary="Combines fast (beta1) and slow (beta3) EMAs in AdamW with alpha weighting so past gradients decay slowly.",
        graph_ref="math_technique:ademamix-optimizer",
        source="arXiv:2409.03137 (Algorithm 1); https://github.com/apple/ml-ademamix",
        default_params={
            "lr": 2e-5,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999, 0.9999],
            "alpha": 5.0,
            "t_alpha_beta3": 0,
            "eps": 1e-8,
        },
    ),
    Technique(
        slug="schedule-free-adamw",
        name="Schedule-Free AdamW",
        kind="optimizer",
        summary="Polyak/Primal iterate averaging inside AdamW with explicit eval/train switching and no LR decay schedule.",
        graph_ref="math_technique:schedule-free-adamw",
        source="arXiv:2405.15682 (Sec. 2 Eq. 3-5); https://github.com/facebookresearch/schedule_free",
        default_params={
            "lr": 2e-5,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
        },
    ),
    Technique(
        slug="soap",
        name="SOAP (Shampoo-Eigenbasis AdamW)",
        kind="optimizer",
        summary="Runs AdamW updates inside Shampoo Kronecker eigenbases for 2D matrices to model cross-feature curvature.",
        graph_ref="math_technique:soap-optimizer",
        source="arXiv:2409.11321; https://github.com/nikhilvyas/SOAP",
        default_params={
            "lr": 2e-5,
            "weight_decay": 0.01,
            "betas": [0.95, 0.999],
            "eps": 1e-8,
            "precondition_frequency": 10,
            "max_precond_dim": 2048,
        },
    ),
    # -- regularisation -------------------------------------------------
    Technique(
        slug="r-drop",
        name="R-Drop consistency regularisation",
        kind="regularization",
        summary="Two stochastic forward passes per step with symmetric Bernoulli KL consistency to cut valid-test variance.",
        graph_ref="math_technique:r-drop-consistency",
        source="arXiv:2106.14448; https://github.com/dropreg/R-Drop (MIT)",
        default_params={"alpha": 0.5, "mode": "multilabel"},
    ),
    # -- decision rule --------------------------------------------------
    Technique(
        slug="per-label-thresholds",
        name="Per-label thresholds",
        kind="threshold",
        summary="One threshold per label tuned on a held-out calibration slice, plus optional parent >= child clamping.",
        graph_ref="math_technique:multilabel-threshold-tuning",
        source="arXiv:1402.1892; arXiv:2510.11160",
        default_params={"grid": 81, "low": 0.05, "high": 0.95},
    ),
    Technique(
        slug="calibrated-per-label-thresholds",
        name="Calibrated per-label thresholds",
        kind="threshold",
        summary="Independent per-label Platt calibration followed by rare-class threshold shrinkage (FBR) against Winner's Curse.",
        graph_ref="math_technique:multilabel-calibration-platt",
        source="arXiv:1402.1892 (Sec. 7); arXiv:2609.26468 (Sec. 3)",
        default_params={
            "grid": 81,
            "low": 0.05,
            "high": 0.95,
            "min_support": 25,
            "fallback": 0.5,
            "platt": True,
        },
    ),
    # -- hyperparameter tuning -----------------------------------------
    Technique(
        slug="hebo",
        name="HEBO (Heteroscedastic Evolutionary Bayesian Optimisation)",
        kind="hyperparameter-tuning",
        summary=(
            "Log-input + winsorised rank-Gaussian output warping, ARD Matérn-5/2 GP, "
            "and NSGA-II MACE (LCB, -logEI, -logPI) for coupled continuous tuning."
        ),
        graph_ref="",
        source=(
            "arXiv:2012.03826; https://github.com/huawei-noah/HEBO (MIT); "
            "https://github.com/dimitrismoustakas/LeanHEBO (MIT)"
        ),
        default_params={
            "n_init": 8,
            "kappa": 1.96,
            "adaptive_kappa": True,
            "pool_size": 192,
            "n_generations": 24,
            "winsor_upper_quantile": 0.95,
            "stochastic_mace": False,
        },
    ),
    # -- attention backends ---------------------------------------------
    Technique(
        slug="flash-attention-2",
        name="FlashAttention-2 (IO-aware exact attention)",
        kind="attention",
        summary="Exact tiled attention on Ampere/Ada GPUs cutting HBM traffic and doubling throughput over baseline attention.",
        source="arXiv:2307.08691; https://github.com/Dao-AILab/flash-attention",
        default_params={"backend": "flash_attention_2", "fallback": "sdpa"},
    ),
    Technique(
        slug="flash-attention-3",
        name="FlashAttention-3 (Hopper async TMA + warp specialization)",
        kind="attention",
        summary="Asynchronous TMA + WGMMA attention for H100/H200 GPUs; fetch precompiled via huggingface/kernels Hub.",
        source="arXiv:2407.08608; https://huggingface.co/kernels-community/flash-attn3",
        default_params={
            "backend": "kernels-community/flash-attn3",
            "fallback": "sdpa",
            "use_kernels_hub": True,
        },
    ),
    Technique(
        slug="flash-attention-4",
        name="FlashAttention-4 (CuTe-DSL Blackwell/Hopper)",
        kind="attention",
        summary="Pure-Python CuTe-DSL attention kernel exploiting Blackwell tcgen05/TMEM and fast compilation (flash_attn.cute).",
        source="https://github.com/Dao-AILab/flash-attention (flash-attn-4)",
        default_params={
            "backend": "kernels-community/flash-attn4",
            "fallback": "sdpa",
            "use_kernels_hub": True,
        },
    ),
    # -- training & inference acceleration -----------------------------
    Technique(
        slug="padding-free-flattening",
        name="Padding-free sequence packing (DataCollatorWithFlattening)",
        kind="acceleration",
        summary="Concatenates variable-length batch items without <pad> tokens using FlashAttention varlen cu_seqlens (1.5x-2x faster training).",
        source="https://huggingface.co/docs/transformers/main_classes/data_collator#transformers.DataCollatorWithFlattening",
        default_params={"padding_free": True, "return_flash_attn_kwargs": True},
    ),
    Technique(
        slug="liger-kernel",
        name="Liger-Kernel (fused Triton Transformer ops)",
        kind="acceleration",
        summary="Drop-in Triton kernels for RMSNorm, RoPE, SwiGLU and fused cross-entropy (~15-20% throughput gain, up to 60% less VRAM).",
        source="arXiv:2410.10989; https://github.com/linkedin/Liger-Kernel",
        default_params={"kernel_suite": "liger"},
    ),
    Technique(
        slug="quack-kernels",
        name="QuACK (CuTe-DSL memory-bound kernels)",
        kind="acceleration",
        summary="Pure-Python CuTe-DSL kernels for RMSNorm, LayerNorm and CrossEntropy outperforming Triton/torch.compile on H100.",
        source="https://github.com/Dao-AILab/quack",
        default_params={"kernel_suite": "quack"},
    ),
    Technique(
        slug="torchao-fp8-training",
        name="TorchAO Float8 training (rowwise scaling)",
        kind="acceleration",
        summary="Converts backbone nn.Linear layers to Float8Linear with rowwise scaling on Hopper/Blackwell while keeping heads/LoRA in BF16/FP32.",
        source="https://github.com/pytorch/ao/tree/main/torchao/float8",
        default_params={"fp8_training": True, "fp8_recipe": "rowwise"},
    ),
    Technique(
        slug="torchao-int8-wo",
        name="TorchAO Int8 Weight-Only quantization",
        kind="acceleration",
        summary="Symmetric per-channel Int8 linear weight quantization (~2x memory reduction), ideal composed with torch.compile for deployment.",
        source="https://github.com/pytorch/ao (Int8WeightOnlyConfig)",
        default_params={
            "quantization": "int8_wo",
            "merge_lora": True,
            "torch_compile": True,
        },
    ),
    Technique(
        slug="torchao-int4-wo",
        name="TorchAO Int4 Weight-Only quantization",
        kind="acceleration",
        summary="4-bit weight-only quantization cutting VRAM ~4x for memory-bandwidth bound inference.",
        source="https://github.com/pytorch/ao (Int4WeightOnlyConfig)",
        default_params={
            "quantization": "int4_wo",
            "merge_lora": True,
            "torch_compile": True,
        },
    ),
    Technique(
        slug="torchao-fp8-dq",
        name="TorchAO FP8 Dynamic Quantization",
        kind="acceleration",
        summary="Dynamic FP8 activation + FP8 weight quantization (Float8DynamicActivationFloat8WeightConfig) for Hopper/Ada GPUs.",
        source="https://github.com/pytorch/ao (Float8DynamicActivationFloat8WeightConfig)",
        default_params={
            "quantization": "fp8_dq",
            "merge_lora": True,
            "torch_compile": True,
        },
    ),
    Technique(
        slug="torch-compile",
        name="PyTorch TorchInductor compilation",
        kind="acceleration",
        summary="Fuses dequantization, norms and activations into Triton/CUDA kernels; pair with LoRA merge_and_unload() to avoid graph breaks.",
        source="https://pytorch.org/docs/stable/torch.compiler.html",
        default_params={
            "torch_compile": True,
            "compile_mode": "reduce-overhead",
            "dynamic": True,
        },
    ),
    Technique(
        slug="lora-merge-and-unload",
        name="PEFT LoRA merge_and_unload",
        kind="acceleration",
        summary="Fuses LoRA delta weights (W0 + BA) into dense base linears prior to deployment, quantization or torch.compile.",
        source="https://huggingface.co/docs/peft/main/en/package_reference/lora",
        default_params={"merge_lora": True},
    ),
)

_BY_SLUG: dict[str, Technique] = {tech.slug: tech for tech in TECHNIQUES}


def get(slug: str) -> Technique:
    """Return one technique or raise with the known slugs."""
    try:
        return _BY_SLUG[slug]
    except KeyError as exc:
        raise ValueError(
            f"unknown technique {slug!r}: expected one of {sorted(_BY_SLUG)}"
        ) from exc


def list_techniques(kind: str | None = None) -> list[Technique]:
    """List the registry, optionally filtered to one kind."""
    if kind is None:
        return list(TECHNIQUES)
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}: expected one of {list(KINDS)}")
    return [tech for tech in TECHNIQUES if tech.kind == kind]


def describe(slug: str) -> dict[str, Any]:
    """Return a technique as a flat document with its defaults."""
    tech = get(slug)
    return {
        "slug": tech.slug,
        "name": tech.name,
        "kind": tech.kind,
        "summary": tech.summary,
        "graph_ref": tech.graph_ref or "-",
        "source": tech.source or "-",
        "defaults": tech.default_params,
    }


def lora_settings(slug: str = "lora", **params: Any) -> dict[str, Any]:
    """Resolve LoRA settings without importing torch or peft."""
    tech = get(slug)
    if tech.kind != "finetune":
        raise ValueError(f"{slug!r} is a {tech.kind}, not a fine-tuning mode")
    return {**tech.default_params, **params}


def _require_torch(what: str) -> None:
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise ValueError(
            f"torch is not installed: {what} needs a deep-learning environment."
        ) from exc


def build_loss(slug: str, **params: Any) -> Any:
    """Return a torch criterion for ``slug``, merged over its defaults."""
    tech = get(slug)
    if tech.kind != "loss":
        raise ValueError(f"{slug!r} is a {tech.kind}, not a loss")
    _require_torch("the loss factories")
    from kalibrium.technique_losses import build_loss as _build_loss

    return _build_loss(slug, **{**tech.default_params, **params})


def build_hybrid_loss(cls_slug: str, **params: Any) -> Any:
    """Return a combined classification + ``msc-loss`` criterion."""
    msc_params = {
        "msc_weight": float(params.pop("msc_weight", 0.2)),
        "temperature": float(params.pop("temperature", 0.07)),
        "repulsion_beta": float(params.pop("repulsion_beta", 0.5)),
    }
    cls_criterion = build_loss(cls_slug, **params)
    from kalibrium.technique_losses import build_hybrid_msc_loss

    return build_hybrid_msc_loss(cls_criterion, **msc_params)


def build_regularizer(slug: str, **params: Any) -> Any:
    """Return the torch regulariser module for a ``kind="regularization"`` slug."""
    tech = get(slug)
    if tech.kind != "regularization":
        raise ValueError(f"{slug!r} is a {tech.kind}, not a regulariser")
    _require_torch("the regulariser factory")
    from kalibrium.technique_modules import build_regularizer as _build_reg

    return _build_reg(slug, **{**tech.default_params, **params})


def rdrop_kl_loss(logits_a: Any, logits_b: Any, *, mode: str = "multilabel") -> Any:
    """Symmetric R-Drop KL divergence across two stochastic forward passes."""
    _require_torch("rdrop_kl_loss")
    from kalibrium.technique_modules import rdrop_kl_loss as _kl

    return _kl(logits_a, logits_b, mode=mode)


def apply_lora(
    model: Any,
    *,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Any = "all-linear",
    modules_to_save: list[str] | None = None,
    bias: str = "none",
) -> Any:
    """Wrap a sequence-classification model in LoRA adapters."""
    from kalibrium.technique_modules import apply_lora as _apply

    return _apply(
        model,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        modules_to_save=modules_to_save,
        bias=bias,
    )


def detect_head(model: Any) -> str | None:
    """Name of the classification head of a transformers model, or None."""
    from kalibrium.technique_modules import detect_head as _detect

    return _detect(model)


def head_linear(model: Any) -> Any:
    """Last ``nn.Linear`` inside the classification head of ``model``."""
    from kalibrium.technique_modules import head_linear as _head_linear

    return _head_linear(model)


HEAD_CONFIG_KEY = "arc_head"


def build_head(slug: str, in_features: int, num_labels: int, **params: Any) -> Any:
    """Return the head module for a ``kind="head"`` technique."""
    tech = get(slug)
    if tech.kind != "head":
        raise ValueError(f"{slug!r} is a {tech.kind}, not a head")
    _require_torch("the head factories")
    from kalibrium.technique_modules import build_head as _build

    return _build(slug, in_features, num_labels, **{**tech.default_params, **params})


def replace_head(model: Any, slug: str, **params: Any) -> Any:
    """Swap the classification head of ``model`` for ``slug`` and declare it in config."""
    tech = get(slug)
    if tech.kind != "head":
        raise ValueError(f"{slug!r} is a {tech.kind}, not a head")
    _require_torch("replace_head")
    from kalibrium.technique_modules import replace_head as _replace

    merged = {**tech.default_params, **params}
    return _replace(model, slug, merged)


def apply_declared_head(model: Any) -> Any:
    """Rebuild the head declared in ``model.config.arc_head``, if any."""
    from kalibrium.technique_modules import apply_declared_head as _apply

    return _apply(model)


def build_optimizer(slug: str, model_or_params: Any, **params: Any) -> Any:
    """Return a PyTorch optimizer for ``slug``, merged over its defaults."""
    tech = get(slug)
    if tech.kind != "optimizer":
        raise ValueError(f"{slug!r} is a {tech.kind}, not an optimizer")
    _require_torch("the optimizer factory")
    from kalibrium.technique_optimizers import build_optimizer as _build_opt

    return _build_opt(slug, model_or_params, **{**tech.default_params, **params})


def load_sequence_model(
    backbone: str,
    loader_cls: Any = None,
    *,
    attention_config: Any = None,
    **model_kwargs: Any,
) -> Any:
    """Load a sequence-classification model with attention kernel resolution & fallback."""
    _require_torch("load_sequence_model")
    from kalibrium.technique_trainer import load_sequence_model as _load

    return _load(
        backbone,
        loader_cls=loader_cls,
        attention_config=attention_config,
        **model_kwargs,
    )


def prepare_sequence_model(model: Any, tokenizer: Any | None = None) -> Any:
    """Disable decoder KV caching and propagate ``pad_token_id`` onto ``model.config``."""
    from kalibrium.technique_trainer import prepare_sequence_model as _prepare

    return _prepare(model, tokenizer)


def build_training_arguments(
    training_args_cls: type[Any] | None = None, **kwargs: Any
) -> Any:
    """Build ``TrainingArguments`` safely across ``transformers`` 4.x and 5.x."""
    from kalibrium.technique_trainer import build_training_arguments as _build_args

    return _build_args(training_args_cls, **kwargs)


def make_technique_trainer_class(base_cls: type[Any] | None = None) -> type[Any]:
    """Return a composable ``Trainer`` subclass with eval and technique mixins."""
    _require_torch("make_technique_trainer_class")
    from kalibrium.technique_trainer import make_technique_trainer_class as _make

    return _make(base_cls)


def scale_adam_beta2_for_batch_size(
    base_beta2: float,
    *,
    base_batch_size: int,
    target_batch_size: int,
) -> float:
    """Scale AdamW beta2 to keep token half-life constant across batch sizes."""
    from kalibrium.technique_trainer import scale_adam_beta2_for_batch_size as _scale

    return _scale(
        base_beta2,
        base_batch_size=base_batch_size,
        target_batch_size=target_batch_size,
    )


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
    batch_config: Any = None,
    valid_batch_size: int | None = None,
    eval_batch_size: int | None = None,
    sort_eval_by_length: bool | None = None,
    acceleration: Any = None,
    padding_free: bool | None = None,
) -> Any:
    """Build a Hugging Face ``Trainer`` wired with ``kalibrium.techniques``."""
    _require_torch("build_technique_trainer")
    from kalibrium.technique_trainer import build_technique_trainer as _build_trainer

    return _build_trainer(
        model=model,
        args=args,
        criterion=criterion,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        regularizer=regularizer,
        use_hybrid_msc=use_hybrid_msc,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        callbacks=callbacks,
        trainer_cls=trainer_cls,
        batch_config=batch_config,
        valid_batch_size=valid_batch_size,
        eval_batch_size=eval_batch_size,
        sort_eval_by_length=sort_eval_by_length,
        acceleration=acceleration,
        padding_free=padding_free,
    )


def build_hpo_optimizer(
    slug: str,
    params: Any,
    **kwargs: Any,
) -> Any:
    """Return a pure-NumPy HPO optimizer (e.g. ``hebo``), merged over defaults."""
    tech = get(slug)
    if tech.kind != "hyperparameter-tuning":
        raise ValueError(f"{slug!r} is a {tech.kind}, not hyperparameter-tuning")
    from kalibrium.technique_hpo import build_hebo_optimizer

    return build_hebo_optimizer(params, **{**tech.default_params, **kwargs})


def resolve_attention_backend(
    backend: str = "auto",
    *,
    fallback: str = "eager",
    use_kernels_hub: bool = True,
) -> str | None:
    """Resolve an attention backend identifier cleanly without importing torch eagerly."""
    from kalibrium.acceleration import AttentionBackendConfig

    return AttentionBackendConfig(
        backend=backend,
        fallback=fallback,
        use_kernels_hub=use_kernels_hub,
    ).resolve()


def recommend_batch_schedule(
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
) -> Any:
    """Estimate optimal physical & effective :class:`BatchScheduleConfig` for a GPU."""
    from kalibrium.acceleration import BatchSizeEstimator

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
    ).recommend_schedule(model_or_config, num_params_b=num_params_b)


def _format_annotation(annotation: Any) -> str:
    if annotation is inspect.Parameter.empty:
        return "Any"
    if isinstance(annotation, str):
        return annotation
    name = getattr(annotation, "__name__", None)
    return str(name) if name else str(annotation)


def inspect_class_params(target: Any) -> dict[str, Any]:
    """Extract constructor parameters, type hints, defaults and docs from a class or instance."""
    cls = target if isinstance(target, type) else type(target)
    signature = inspect.signature(cls.__init__)
    params: list[dict[str, Any]] = []
    for pname, param in signature.parameters.items():
        if pname == "self":
            continue
        default = (
            "<required>"
            if param.default is inspect.Parameter.empty
            else repr(param.default)
        )
        params.append(
            {
                "name": pname,
                "kind": param.kind.name.lower(),
                "type": _format_annotation(param.annotation),
                "default": default,
            }
        )
    doc = inspect.getdoc(cls) or ""
    summary = doc.splitlines()[0] if doc else ""
    return {
        "class": f"{cls.__module__}.{cls.__name__}",
        "summary": summary,
        "parameters": params,
    }


def list_inspectable_classes() -> dict[str, tuple[str, str]]:
    """Map public ``kalibrium`` class names to ``(module, attr)`` pairs."""
    from kalibrium import _LAZY_EXPORTS

    return {
        name: target
        for name, target in _LAZY_EXPORTS.items()
        if name[:1].isupper() and name != "CALIBRATORS"
    }


from kalibrium.technique_trainer import (  # noqa: E402, F401
    BatchScheduleConfig,
    EvaluationBatchMixin,
    TechniqueLossMixin,
)
