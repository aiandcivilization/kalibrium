"""PyTorch multi-label loss implementations and factories.

Kept torch-lazy so importing ``kalibrium.techniques`` works without torch.
Each implementation documents the verified arXiv identifier and upstream
reference code repository it adapts:

* ASL & Adaptive ASL — Ben-Baruch et al., arXiv:2009.14119,
  https://github.com/Alibaba-MIIL/ASL (MIT).
* ZLPR — Su et al., arXiv:2208.02955, https://github.com/bojone/bert4keras
  (Apache-2.0).
* Binary Focal Loss — Lin et al., arXiv:1708.02002.
* Distribution-Balanced Loss (DB-Loss) — Wu et al., arXiv:2007.09654 &
  Huang et al., arXiv:2109.04712,
  https://github.com/wutong16/DistributionBalancedLoss.
* Multi-Label Supervised Contrastive Loss (MSC) — ABALONE, arXiv:2404.08720
  (Eq. 1-5) & JSCL, arXiv:2212.00552.
* CORAL — Cao et al., arXiv:1901.07884.
* CORN — Shi et al., arXiv:2111.08851.
* HL-Gauss — Farebrother et al., arXiv:2403.03950.
* Balanced MSE (BMC) — Ren et al., arXiv:2203.16427.
* Ranked Probability Score (RPS) — arXiv:2606.24959.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _apply_asl_core(
    logits: Any,
    targets: Any,
    gamma_neg: Any,
    gamma_pos: float,
    clip: float | None,
    eps: float,
    reduction: str,
) -> Any:
    """Shared Asymmetric Loss kernel used by fixed and adaptive ASL."""
    import torch

    xs_pos = torch.sigmoid(logits)
    xs_neg = 1.0 - xs_pos
    if clip is not None and clip > 0:
        xs_neg = (xs_neg + clip).clamp(max=1.0)

    loss = targets * torch.log(xs_pos.clamp(min=eps)) + (1.0 - targets) * torch.log(
        xs_neg.clamp(min=eps)
    )
    if (
        (isinstance(gamma_neg, (int, float)) and gamma_neg > 0)
        or torch.is_tensor(gamma_neg)
        or gamma_pos > 0
    ):
        pt = xs_pos * targets + xs_neg * (1.0 - targets)
        gamma = gamma_pos * targets + gamma_neg * (1.0 - targets)
        loss = loss * torch.pow((1.0 - pt).clamp(min=0.0), gamma)

    loss = -loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return loss.mean()
    return loss


def build_asl_loss(
    *,
    gamma_neg: float = 4.0,
    gamma_pos: float = 0.0,
    clip: float | None = 0.05,
    reduction: str = "sum",
    eps: float = 1e-8,
) -> Any:
    """Asymmetric Loss (Ben-Baruch et al. 2020, arXiv:2009.14119; Alibaba-MIIL/ASL)."""
    from torch import nn

    class _AsymmetricLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gamma_neg = gamma_neg
            self.gamma_pos = gamma_pos
            self.clip = clip
            self.reduction = reduction
            self.eps = eps

        def forward(self, logits: Any, targets: Any) -> Any:
            return _apply_asl_core(
                logits,
                targets,
                self.gamma_neg,
                self.gamma_pos,
                self.clip,
                self.eps,
                self.reduction,
            )

    return _AsymmetricLoss()


def build_adaptive_asl_loss(
    *,
    gamma_neg_init: float = 4.0,
    gamma_pos: float = 0.0,
    clip: float | None = 0.05,
    delta_p_target: float = 0.1,
    lr_gamma: float = 0.1,
    min_gamma: float = 0.0,
    max_gamma: float = 10.0,
    reduction: str = "mean",
    eps: float = 1e-8,
) -> Any:
    """Adaptive Asymmetric Loss (arXiv:2009.14119 Sec. 2.6-2.7 Eq. 9-11; Alibaba-MIIL/ASL).

    Maintains ``gamma_neg`` as a scalar buffer updated each training step toward
    ``delta_p_target = mean(p_pos) - mean(1 - p_neg)``. Uses
    ``gamma_neg += lr_gamma * (delta_p_target - delta_p)`` so when positives are
    under-confident (``delta_p < delta_p_target``), negative down-weighting increases.
    """
    import torch
    from torch import nn

    class _AdaptiveAsymmetricLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer(
                "gamma_neg", torch.tensor(float(gamma_neg_init), dtype=torch.float32)
            )
            self.gamma_pos = gamma_pos
            self.clip = clip
            self.delta_p_target = delta_p_target
            self.lr_gamma = lr_gamma
            self.min_gamma = min_gamma
            self.max_gamma = max_gamma
            self.reduction = reduction
            self.eps = eps

        def forward(self, logits: Any, targets: Any) -> Any:
            if self.gamma_neg.device != logits.device:
                self.to(logits.device)
            loss = _apply_asl_core(
                logits,
                targets,
                self.gamma_neg.item(),
                self.gamma_pos,
                self.clip,
                self.eps,
                self.reduction,
            )
            if self.training:
                with torch.no_grad():
                    probs = torch.sigmoid(logits.detach().float())
                    pos_mask = targets > 0.5
                    neg_mask = ~pos_mask
                    if pos_mask.any() and neg_mask.any():
                        delta_p = (
                            probs[pos_mask].mean() - (1.0 - probs[neg_mask]).mean()
                        )
                        updated = self.gamma_neg + self.lr_gamma * (
                            self.delta_p_target - delta_p
                        )
                        self.gamma_neg.copy_(
                            updated.clamp(self.min_gamma, self.max_gamma)
                        )
            return loss

    return _AdaptiveAsymmetricLoss()


def build_zlpr_loss() -> Any:
    """ZLPR loss (Su et al. 2022, arXiv:2208.02955; github.com/bojone/bert4keras)."""
    import torch
    from torch import nn

    class _ZLPRLoss(nn.Module):
        def forward(self, logits: Any, targets: Any) -> Any:
            mask = targets > 0.5
            batch = logits.shape[0]
            neg_inf = float("-inf")
            lse_neg = torch.logsumexp((-logits).masked_fill(~mask, neg_inf), dim=1)
            pos_loss = torch.logaddexp(torch.zeros_like(lse_neg), lse_neg)
            padded = torch.cat([logits, logits.new_zeros(batch, 1)], dim=1)
            all_loss = torch.logsumexp(padded, dim=1)
            lse_pos = torch.logsumexp(logits.masked_fill(~mask, neg_inf), dim=1)
            aux = torch.clamp(1.0 - torch.exp(lse_pos - all_loss), min=1e-7, max=1.0)
            neg_loss = all_loss + torch.log(aux)
            return (pos_loss + neg_loss).mean()

    return _ZLPRLoss()


def build_focal_loss(
    *, gamma: float = 2.0, alpha: float | None = 0.25, reduction: str = "mean"
) -> Any:
    """Binary focal loss (Lin et al. 2017, arXiv:1708.02002)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class _BinaryFocalLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gamma = gamma
            self.alpha = alpha
            self.reduction = reduction

        def forward(self, logits: Any, targets: Any) -> Any:
            bce = F.binary_cross_entropy_with_logits(
                logits, targets.float(), reduction="none"
            )
            p = torch.sigmoid(logits)
            p_t = p * targets + (1.0 - p) * (1.0 - targets)
            loss = bce * (1.0 - p_t).clamp(min=0.0) ** self.gamma
            if self.alpha is not None:
                alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
                loss = alpha_t * loss
            return loss.mean() if self.reduction == "mean" else loss.sum()

    return _BinaryFocalLoss()


def build_db_loss(
    *,
    class_freq: Sequence[float] | None = None,
    train_num: int | None = None,
    alpha: float = 0.1,
    beta: float = 10.0,
    mu: float = 0.2,
    kappa: float = 0.05,
    neg_scale: float = 2.0,
    gamma: float = 2.0,
    ema_momentum: float = 0.9,
    reduction: str = "mean",
) -> Any:
    """Distribution-Balanced Loss (Wu et al. 2020, arXiv:2007.09654; Huang et al. 2021, arXiv:2109.04712).

    Adapted from https://github.com/wutong16/DistributionBalancedLoss. Combines:
      1. Re-balanced weighting for label co-occurrence (Eq. 2-4):
         ``r_hat = alpha + 1 / (1 + exp(-beta * (r - mu)))``.
      2. Negative-Tolerant Regularization (Eq. 7 & 9) with intrinsic prior
         margin ``nu = -kappa * (-log(1/p - 1))`` and negative logit scale ``neg_scale``.
      3. Optional focal modulation ``(1 - p_t)^gamma`` (``DB-Focal`` when ``gamma > 0``).

    When ``class_freq`` is omitted, maintains an EMA of batch positive frequencies
    so YAML configs work without passing explicit dataset counts.
    """
    import torch
    import torch.nn.functional as F
    from torch import nn

    class _DistributionBalancedLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.alpha = float(alpha)
            self.beta = float(beta)
            self.mu = float(mu)
            self.kappa = float(kappa)
            self.neg_scale = float(neg_scale)
            self.gamma = float(gamma)
            self.ema_momentum = float(ema_momentum)
            self.reduction = reduction
            if class_freq is not None:
                freq = torch.as_tensor(list(class_freq), dtype=torch.float32).clamp(
                    min=1.0
                )
                total = float(
                    train_num or max(freq.max().item() + 1.0, freq.sum().item())
                )
                self.register_buffer("class_freq", freq)
                self.register_buffer(
                    "total_samples", torch.tensor(total, dtype=torch.float32)
                )
                self.static_priors = True
            else:
                self.register_buffer("class_freq", torch.empty(0, dtype=torch.float32))
                self.register_buffer(
                    "total_samples", torch.tensor(0.0, dtype=torch.float32)
                )
                self.static_priors = False

        def _resolve_priors(self, targets: Any) -> tuple[Any, Any]:
            if (
                self.class_freq.device != targets.device
                or self.total_samples.device != targets.device
            ):
                self.to(targets.device)
            if self.static_priors:
                return self.class_freq, self.total_samples
            batch_pos = targets.detach().float().sum(dim=0)
            batch_n = float(max(targets.shape[0], 1))
            if self.class_freq.numel() == 0:
                self.class_freq = batch_pos.clamp(min=1.0)
                self.total_samples = targets.new_tensor(batch_n, dtype=torch.float32)
            elif self.training:
                with torch.no_grad():
                    m = self.ema_momentum
                    self.class_freq.mul_(m).add_(batch_pos.clamp(min=0.5) * (1.0 - m))
                    self.total_samples.mul_(m).add_(batch_n * (1.0 - m))
            return self.class_freq.clamp(min=1.0), self.total_samples.clamp(min=2.0)

        def forward(self, logits: Any, targets: Any) -> Any:
            y = targets.float()
            freq, total = self._resolve_priors(y)
            priors = (freq / total).clamp(min=1e-4, max=1.0 - 1e-4)

            inv_freq = 1.0 / freq
            p_inst = (y * inv_freq.unsqueeze(0)).sum(dim=1, keepdim=True)
            rebal = torch.where(
                p_inst > 0.0,
                inv_freq.unsqueeze(0) / p_inst.clamp(min=1e-12),
                torch.ones_like(logits),
            )
            weights = self.alpha + torch.sigmoid(self.beta * (rebal - self.mu))

            b_hat = -torch.log(1.0 / priors - 1.0)
            nu = (-self.kappa * b_hat).unsqueeze(0)
            z_adj = logits.float() - nu

            pos_bce = F.binary_cross_entropy_with_logits(
                z_adj, torch.ones_like(z_adj), reduction="none"
            )
            neg_bce = (1.0 / self.neg_scale) * F.binary_cross_entropy_with_logits(
                self.neg_scale * z_adj, torch.zeros_like(z_adj), reduction="none"
            )
            nt_bce = y * pos_bce + (1.0 - y) * neg_bce

            if self.gamma > 0.0:
                pt = y * torch.sigmoid(z_adj) + (1.0 - y) * (
                    1.0 - torch.sigmoid(self.neg_scale * z_adj)
                )
                nt_bce = ((1.0 - pt).clamp(min=0.0) ** self.gamma) * nt_bce

            loss = weights * nt_bce
            return loss.mean() if self.reduction == "mean" else loss.sum()

    return _DistributionBalancedLoss()


def build_msc_loss(
    *,
    temperature: float = 0.07,
    repulsion_beta: float = 0.5,
    reduction: str = "mean",
) -> Any:
    """Multi-Label Supervised Contrastive Loss (ABALONE L_MSC, arXiv:2404.08720 Eq. 1-5; arXiv:2212.00552).

    Computes normalized feature cosine similarities weighted by multi-label
    Jaccard overlap ``|y_i & y_j| / |y_i | y_j|`` with repulsion scaling
    ``repulsion_beta`` on non-shared-label denominator pairs.
    """
    import torch
    import torch.nn.functional as F
    from torch import nn

    class _MultiLabelSupConLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.temperature = float(temperature)
            self.repulsion_beta = float(repulsion_beta)
            self.reduction = reduction

        def forward(self, features: Any, targets: Any) -> Any:
            batch = features.shape[0]
            if batch < 2:
                return features.sum() * 0.0
            z = F.normalize(features.float(), dim=-1)
            y = (targets.float() > 0.5).float()
            inter = y @ y.t()
            pos_counts = y.sum(dim=1, keepdim=True)
            union = pos_counts + pos_counts.t() - inter
            overlap = torch.where(union > 0.0, inter / union.clamp(min=1.0), 0.0)

            eye = torch.eye(batch, device=features.device, dtype=torch.bool)
            overlap = overlap.masked_fill(eye, 0.0)

            sim = (z @ z.t()) / self.temperature
            sim_masked = sim.masked_fill(eye, float("-inf"))
            row_max = sim_masked.max(dim=1, keepdim=True).values.detach()
            row_max = torch.where(
                torch.isfinite(row_max), row_max, torch.zeros_like(row_max)
            )
            exp_sim = torch.exp(sim - row_max).masked_fill(eye, 0.0)

            repulsion = torch.where(overlap > 0.0, 1.0, self.repulsion_beta)
            denom = (repulsion * exp_sim).sum(dim=1, keepdim=True).clamp(min=1e-12)
            log_prob = (sim - row_max) - torch.log(denom)

            pos_weight_sum = overlap.sum(dim=1)
            valid = pos_weight_sum > 0.0
            if not valid.any():
                return features.sum() * 0.0
            per_anchor = -(overlap * log_prob).sum(dim=1) / pos_weight_sum.clamp(
                min=1e-12
            )
            valid_losses = per_anchor[valid]
            return (
                valid_losses.mean() if self.reduction == "mean" else valid_losses.sum()
            )

    return _MultiLabelSupConLoss()


def build_hybrid_msc_loss(
    cls_criterion: Any,
    *,
    msc_weight: float = 0.2,
    temperature: float = 0.07,
    repulsion_beta: float = 0.5,
) -> Any:
    """Combine a classification criterion with Multi-Label SupCon on pooled features.

    Implements the standard ``(1 - lambda) * L_cls + lambda * L_MSC`` formulation
    used in arXiv:2404.08720 and arXiv:2212.00552.
    """
    from torch import nn

    msc = build_msc_loss(temperature=temperature, repulsion_beta=repulsion_beta)

    class _HybridMultiLabelLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cls_criterion = cls_criterion
            self.msc = msc
            self.msc_weight = float(msc_weight)

        def forward(
            self, logits: Any, targets: Any, features: Any | None = None
        ) -> Any:
            cls_loss = self.cls_criterion(logits, targets)
            if features is None or self.msc_weight <= 0.0:
                return cls_loss
            return (1.0 - self.msc_weight) * cls_loss + self.msc_weight * self.msc(
                features, targets
            )

    return _HybridMultiLabelLoss()


def _ordinal_indices(targets: Any, num_classes: int, min_label: float) -> Any:
    """Convert scalar targets (e.g. 1..4 or 0..3) to validated int64 indices ``0..K-1``."""
    import torch

    flat = targets.reshape(-1).float() - float(min_label)
    idx = torch.round(flat).long()
    return idx.clamp(min=0, max=int(num_classes) - 1)


def build_coral_loss(
    *,
    num_classes: int = 4,
    min_label: float = 0.0,
    importance_weights: Sequence[float] | None = None,
    reduction: str = "mean",
) -> Any:
    """CORAL binary rank-level BCE loss (Cao et al. 2020, arXiv:1901.07884 Eq. 2)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    class _CORALLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_classes = int(num_classes)
            self.min_label = float(min_label)
            self.reduction = reduction
            if importance_weights is not None:
                weights = torch.as_tensor(list(importance_weights), dtype=torch.float32)
                if weights.numel() != self.num_classes - 1:
                    raise ValueError(
                        f"expected {self.num_classes - 1} importance_weights, got {weights.numel()}"
                    )
                self.register_buffer("importance_weights", weights)
            else:
                self.register_buffer("importance_weights", None)

        def forward(self, logits: Any, targets: Any) -> Any:
            idx = _ordinal_indices(targets, self.num_classes, self.min_label)
            thresholds = torch.arange(self.num_classes - 1, device=logits.device)
            levels = (idx.unsqueeze(1) > thresholds.unsqueeze(0)).float()
            bce = F.binary_cross_entropy_with_logits(
                logits.float(), levels, reduction="none"
            )
            if self.importance_weights is not None:
                bce = bce * self.importance_weights.to(logits.device).unsqueeze(0)
            per_sample = bce.sum(dim=1)
            return per_sample.mean() if self.reduction == "mean" else per_sample.sum()

    return _CORALLoss()


def build_corn_loss(
    *,
    num_classes: int = 4,
    min_label: float = 0.0,
    reduction: str = "mean",
) -> Any:
    """CORN conditional subset ordinal loss (Shi et al. 2023, arXiv:2111.08851 Eq. 5)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    class _CORNLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_classes = int(num_classes)
            self.min_label = float(min_label)
            self.reduction = reduction

        def forward(self, logits: Any, targets: Any) -> Any:
            idx = _ordinal_indices(targets, self.num_classes, self.min_label)
            logits_f = logits.float()
            task_losses: list[Any] = []
            for rank in range(self.num_classes - 1):
                subset = idx >= rank
                if not bool(torch.any(subset)):
                    continue
                sub_targets = (idx[subset] > rank).float()
                loss_k = F.binary_cross_entropy_with_logits(
                    logits_f[subset, rank], sub_targets, reduction="mean"
                )
                task_losses.append(loss_k)
            if not task_losses:
                return logits_f.sum() * 0.0
            stacked = torch.stack(task_losses)
            return stacked.mean() if self.reduction == "mean" else stacked.sum()

    return _CORNLoss()


def build_hl_gauss_loss(
    *,
    num_bins: int = 32,
    v_min: float = 1.0,
    v_max: float = 4.0,
    sigma: float | None = None,
    reduction: str = "mean",
) -> Any:
    """HL-Gauss histogram regression cross-entropy loss (Farebrother et al., arXiv:2403.03950)."""
    import math

    import torch
    import torch.nn.functional as F
    from torch import nn

    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}")
    if v_max <= v_min:
        raise ValueError(f"v_max must be > v_min, got {v_min}..{v_max}")
    bin_width = (float(v_max) - float(v_min)) / int(num_bins)
    resolved_sigma = float(sigma) if sigma is not None else 0.75 * bin_width

    class _HLGaussLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_bins = int(num_bins)
            self.v_min = float(v_min)
            self.v_max = float(v_max)
            self.sigma = resolved_sigma
            self.reduction = reduction
            self.register_buffer(
                "bin_edges",
                torch.linspace(self.v_min, self.v_max, self.num_bins + 1),
            )

        def target_distribution(self, targets: Any) -> Any:
            edges = self.bin_edges.to(targets.device)
            y = targets.reshape(-1, 1).float().clamp(min=self.v_min, max=self.v_max)
            scale = math.sqrt(2.0) * self.sigma
            cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y) / scale))
            probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=0.0)
            row_sum = probs.sum(dim=1, keepdim=True).clamp(min=1e-12)
            return probs / row_sum

        def forward(self, logits: Any, targets: Any) -> Any:
            target_probs = self.target_distribution(targets)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            loss = -(target_probs * log_probs).sum(dim=-1)
            return loss.mean() if self.reduction == "mean" else loss.sum()

    return _HLGaussLoss()


def build_pinball_loss(
    *,
    quantiles: Sequence[float] = (0.05, 0.5, 0.95),
    reduction: str = "mean",
) -> Any:
    """Multi-quantile pinball loss for CQR regression (Romano et al., arXiv:1905.03222)."""
    import torch
    from torch import nn

    q_tuple = tuple(float(q) for q in quantiles)
    if not q_tuple or any(q <= 0.0 or q >= 1.0 for q in q_tuple):
        raise ValueError(f"quantiles must lie in (0, 1), got {q_tuple}")

    class _PinballLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.reduction = reduction
            self.register_buffer(
                "quantiles", torch.tensor(q_tuple, dtype=torch.float32)
            )

        def forward(self, preds: Any, targets: Any) -> Any:
            q = self.quantiles.to(preds.device).unsqueeze(0)
            y = targets.reshape(-1, 1).float()
            err = y - preds.float()
            loss = torch.maximum(q * err, (q - 1.0) * err)
            per_sample = loss.mean(dim=-1)
            return per_sample.mean() if self.reduction == "mean" else per_sample.sum()

    return _PinballLoss()


def build_balanced_mse_loss(
    *,
    init_noise_sigma: float = 1.0,
    learn_noise_sigma: bool = False,
    reduction: str = "mean",
) -> Any:
    """Batch-based Monte Carlo Balanced MSE (Ren et al. 2022, arXiv:2203.16427)."""
    import math

    import torch
    import torch.nn.functional as F
    from torch import nn

    if init_noise_sigma <= 0.0:
        raise ValueError(f"init_noise_sigma must be > 0, got {init_noise_sigma}")

    class _BalancedMSELoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.reduction = reduction
            init_log = math.log(float(init_noise_sigma))
            if learn_noise_sigma:
                self.log_noise_sigma = nn.Parameter(
                    torch.tensor(init_log, dtype=torch.float32)
                )
            else:
                self.register_buffer(
                    "log_noise_sigma", torch.tensor(init_log, dtype=torch.float32)
                )

        def forward(self, preds: Any, targets: Any) -> Any:
            pred_f = preds.reshape(-1).float()
            target_f = targets.reshape(-1).float()
            if pred_f.shape[0] < 2:
                return F.mse_loss(pred_f, target_f, reduction=self.reduction)
            noise_var = torch.exp(2.0 * self.log_noise_sigma.to(pred_f.device)).clamp(
                min=1e-6
            )
            sq_err = (pred_f.unsqueeze(1) - target_f.unsqueeze(0)).pow(2)
            logits = -sq_err / (2.0 * noise_var)
            labels = torch.arange(pred_f.shape[0], device=pred_f.device)
            return F.cross_entropy(logits, labels, reduction=self.reduction)

    return _BalancedMSELoss()


def build_huber_loss(*, delta: float = 0.5, reduction: str = "mean") -> Any:
    """Robust Huber / Smooth L1 scalar regression loss."""
    import torch.nn.functional as F
    from torch import nn

    class _HuberLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.delta = float(delta)
            self.reduction = reduction

        def forward(self, preds: Any, targets: Any) -> Any:
            return F.huber_loss(
                preds.reshape(-1).float(),
                targets.reshape(-1).float(),
                delta=self.delta,
                reduction=self.reduction,
            )

    return _HuberLoss()


def build_rps_loss(
    *,
    num_classes: int = 4,
    min_label: float = 0.0,
    reduction: str = "mean",
) -> Any:
    """Differentiable Ranked Probability Score loss on K ordered logits (arXiv:2606.24959)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    class _RPSLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_classes = int(num_classes)
            self.min_label = float(min_label)
            self.reduction = reduction

        def forward(self, logits: Any, targets: Any) -> Any:
            probs = F.softmax(logits.float(), dim=-1)
            pred_cdf = torch.cumsum(probs, dim=-1)[:, :-1]
            idx = _ordinal_indices(targets, self.num_classes, self.min_label)
            ranks = torch.arange(self.num_classes - 1, device=logits.device).unsqueeze(
                0
            )
            target_cdf = (ranks >= idx.unsqueeze(1)).float()
            per_sample = (pred_cdf - target_cdf).pow(2).mean(dim=-1)
            return per_sample.mean() if self.reduction == "mean" else per_sample.sum()

    return _RPSLoss()


def build_loss(slug: str, **params: Any) -> Any:
    """Instantiate the torch loss module for ``slug``."""
    import torch
    from torch import nn

    if slug == "bce":
        weight = params.get("pos_weight")
        if weight is not None and not torch.is_tensor(weight):
            weight = torch.as_tensor(weight, dtype=torch.float32)
        return nn.BCEWithLogitsLoss(
            weight=weight, reduction=str(params.get("reduction", "mean"))
        )
    if slug == "focal-loss":
        return build_focal_loss(
            gamma=float(params.get("gamma", 2.0)),
            alpha=params.get("alpha"),
            reduction=str(params.get("reduction", "mean")),
        )
    if slug == "asymmetric-loss":
        clip_raw = params.get("clip", 0.05)
        return build_asl_loss(
            gamma_neg=float(params.get("gamma_neg", 4.0)),
            gamma_pos=float(params.get("gamma_pos", 0.0)),
            clip=float(clip_raw) if clip_raw is not None else None,
            reduction=str(params.get("reduction", "sum")),
        )
    if slug == "adaptive-asl":
        clip_raw = params.get("clip", 0.05)
        return build_adaptive_asl_loss(
            gamma_neg_init=float(params.get("gamma_neg_init", 4.0)),
            gamma_pos=float(params.get("gamma_pos", 0.0)),
            clip=float(clip_raw) if clip_raw is not None else None,
            delta_p_target=float(params.get("delta_p_target", 0.1)),
            lr_gamma=float(params.get("lr_gamma", 0.1)),
            reduction=str(params.get("reduction", "mean")),
        )
    if slug == "zlpr-loss":
        return build_zlpr_loss()
    if slug == "db-loss":
        return build_db_loss(
            class_freq=params.get("class_freq"),
            train_num=params.get("train_num"),
            alpha=float(params.get("alpha", 0.1)),
            beta=float(params.get("beta", 10.0)),
            mu=float(params.get("mu", 0.2)),
            kappa=float(params.get("kappa", 0.05)),
            neg_scale=float(params.get("neg_scale", 2.0)),
            gamma=float(params.get("gamma", 2.0)),
            reduction=str(params.get("reduction", "mean")),
        )
    if slug == "msc-loss":
        return build_msc_loss(
            temperature=float(params.get("temperature", 0.07)),
            repulsion_beta=float(params.get("repulsion_beta", 0.5)),
            reduction=str(params.get("reduction", "mean")),
        )
    if slug == "coral-loss":
        return build_coral_loss(
            num_classes=int(params.get("num_classes", 4)),
            min_label=float(params.get("min_label", 0.0)),
            importance_weights=params.get("importance_weights"),
            reduction=str(params.get("reduction", "mean")),
        )
    if slug == "corn-loss":
        return build_corn_loss(
            num_classes=int(params.get("num_classes", 4)),
            min_label=float(params.get("min_label", 0.0)),
            reduction=str(params.get("reduction", "mean")),
        )
    if slug == "hl-gauss-loss":
        return build_hl_gauss_loss(
            num_bins=int(params.get("num_bins", 32)),
            v_min=float(params.get("v_min", 1.0)),
            v_max=float(params.get("v_max", 4.0)),
            sigma=float(params["sigma"]) if params.get("sigma") is not None else None,
            reduction=str(params.get("reduction", "mean")),
        )
    if slug == "pinball-loss":
        return build_pinball_loss(
            quantiles=tuple(
                float(q) for q in (params.get("quantiles") or (0.05, 0.5, 0.95))
            ),
            reduction=str(params.get("reduction", "mean")),
        )
    if slug == "balanced-mse":
        return build_balanced_mse_loss(
            init_noise_sigma=float(params.get("init_noise_sigma", 1.0)),
            learn_noise_sigma=bool(params.get("learn_noise_sigma", False)),
            reduction=str(params.get("reduction", "mean")),
        )
    if slug == "huber-loss":
        return build_huber_loss(
            delta=float(params.get("delta", 0.5)),
            reduction=str(params.get("reduction", "mean")),
        )
    if slug == "rps-loss":
        return build_rps_loss(
            num_classes=int(params.get("num_classes", 4)),
            min_label=float(params.get("min_label", 0.0)),
            reduction=str(params.get("reduction", "mean")),
        )
    raise ValueError(f"loss {slug!r} has no factory")
