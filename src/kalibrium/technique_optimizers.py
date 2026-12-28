"""PyTorch SOTA optimizer implementations and factories for ``kalibrium``.

Kept torch-lazy so importing :mod:`kalibrium.techniques` stays light without
torch. Every implementation cites its verified arXiv identifier and upstream
reference implementation:

* ``adamw`` — Loshchilov & Hutter (2019), Decoupled Weight Decay Regularization,
  arXiv:1711.05101.
* ``muon`` — Jordan et al. (2024, https://github.com/KellerJordan/Muon) &
  Liu, Su et al. (2025, arXiv:2502.16982 Eq. 1-4: Newton-Schulz 5-step matrix
  orthogonalisation + Moonshot ``0.2 * sqrt(max(A, B))`` RMS matching + AdamW
  for 1D/embedding/head parameters).
* ``cautious-adamw`` — Liang, Chen, Liu et al. (2024, arXiv:2411.16085
  Algorithm 1: sign-alignment mask ``(u * g > 0)`` rescaled by ``1 / mean(m)``).
* ``c-adamw`` — Upstream Cautious AdamW copied verbatim from
  https://github.com/kyleliang919/C-Optim (MIT, commit ``a506ee3``, arXiv:2411.16085).
* ``ademamix`` — Pagliardini, Ablin & Grangier (2024, arXiv:2409.03137
  Algorithm 1, https://github.com/apple/ml-ademamix: fast + slow dual EMAs).
* ``schedule-free-adamw`` — Defazio, Yang, Mehta et al. (2024, arXiv:2405.15682
  Sec. 2 Eq. 3-5, https://github.com/facebookresearch/schedule_free).
* ``soap`` — Vyas, Morwani, Zhao et al. (2024, arXiv:2409.11321,
  https://github.com/nikhilvyas/SOAP: Shampoo Kronecker eigenbasis + AdamW).
"""

from __future__ import annotations

import math
from typing import Any

_NO_DECAY_SUBSTRINGS = (
    "bias",
    "layernorm",
    "layer_norm",
    "rmsnorm",
    "rms_norm",
    ".norm",
)
_AUX_ADAM_SUBSTRINGS = ("embed", "wte", "wpe", "lm_head", "classifier", "score", "head")


def split_named_parameters(
    model_or_params: Any,
    *,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Split parameters into decay / no-decay groups and tag matrix vs aux roles.

    Accepts either an ``nn.Module`` (uses ``named_parameters()``), an iterable of
    ``(name, Parameter)``, or an iterable of raw ``Parameter`` tensors.
    """
    items: list[tuple[str, Any]] = []
    if hasattr(model_or_params, "named_parameters"):
        items = [
            (name, p)
            for name, p in model_or_params.named_parameters()
            if p.requires_grad
        ]
    else:
        for idx, entry in enumerate(model_or_params):
            if isinstance(entry, tuple) and len(entry) == 2:
                name, param = entry
            else:
                name, param = f"param_{idx}", entry
            if getattr(param, "requires_grad", True):
                items.append((str(name), param))

    groups: dict[tuple[bool, bool], list[Any]] = {
        (True, True): [],
        (False, True): [],
        (True, False): [],
        (False, False): [],
    }
    for name, param in items:
        lower = name.lower()
        is_no_decay = param.ndim < 2 or any(
            tok in lower for tok in _NO_DECAY_SUBSTRINGS
        )
        decay = False if is_no_decay else weight_decay > 0.0
        is_matrix = param.ndim == 2 and not any(
            tok in lower for tok in _AUX_ADAM_SUBSTRINGS
        )
        groups[(is_matrix, decay)].append(param)

    result: list[dict[str, Any]] = []
    for (is_matrix, decay), params in groups.items():
        if params:
            result.append(
                {
                    "params": params,
                    "weight_decay": weight_decay if decay else 0.0,
                    "use_muon": is_matrix,
                }
            )
    return result


def _zeropower_newton_schulz5(grad: Any, steps: int = 5) -> Any:
    """5-step Newton-Schulz iteration for matrix orthogonalisation (arXiv:2502.16982 Eq. 2)."""
    import torch

    a, b, c = 3.4445, -4.7750, 2.0315
    x = (
        grad.bfloat16()
        if grad.dtype == torch.float32 and grad.is_cuda
        else grad.float()
    )
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if transposed:
        x = x.mT
    return x.to(grad.dtype)


def build_muon_optimizer(
    model_or_params: Any,
    *,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    rms_match_adamw: bool = True,
    cautious: bool = False,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    adamw_lr: float | None = None,
) -> Any:
    """Muon for 2D hidden matrices coupled with AdamW for 1D/embeddings/heads (arXiv:2502.16982)."""
    import torch
    from torch.optim import Optimizer

    groups = split_named_parameters(model_or_params, weight_decay=weight_decay)

    class _MuonWithAuxAdamW(Optimizer):
        """Hybrid Muon (2D matrices) + AdamW (1D, embeddings, classifier head)."""

        def __init__(self, param_groups: list[dict[str, Any]]) -> None:
            defaults = {
                "lr": lr,
                "weight_decay": weight_decay,
                "momentum": momentum,
                "nesterov": nesterov,
                "ns_steps": ns_steps,
                "rms_match_adamw": rms_match_adamw,
                "cautious": cautious,
                "betas": betas,
                "eps": eps,
                "adamw_lr": adamw_lr,
            }
            super().__init__(param_groups, defaults)

        @torch.no_grad()
        def step(self, closure: Any = None) -> Any:
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            for group in self.param_groups:
                g_lr = float(group["lr"])
                wd = float(group["weight_decay"])
                use_muon = bool(group.get("use_muon", False))

                if use_muon:
                    mu = float(group["momentum"])
                    steps = int(group["ns_steps"])
                    match_rms = bool(group["rms_match_adamw"])
                    do_cautious = bool(group["cautious"])
                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        g = p.grad
                        state = self.state[p]
                        if "momentum_buffer" not in state:
                            state["momentum_buffer"] = torch.zeros_like(g)
                        buf = state["momentum_buffer"]
                        buf.mul_(mu).add_(g)
                        update_in = g.add(buf, alpha=mu) if group["nesterov"] else buf
                        ortho = _zeropower_newton_schulz5(update_in, steps=steps)
                        if match_rms:
                            scale = 0.2 * math.sqrt(max(p.size(-2), p.size(-1)))
                            ortho = ortho * scale
                        if do_cautious:
                            mask = (ortho * g > 0).to(ortho.dtype)
                            ortho = ortho * mask / mask.mean().clamp(min=1e-6)
                        if wd > 0.0:
                            p.mul_(1.0 - g_lr * wd)
                        p.add_(ortho, alpha=-g_lr)
                else:
                    aux_lr = float(group["adamw_lr"]) if group.get("adamw_lr") else g_lr
                    b1, b2 = group["betas"]
                    g_eps = float(group["eps"])
                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        g = p.grad
                        state = self.state[p]
                        if len(state) == 0:
                            state["step"] = 0
                            state["exp_avg"] = torch.zeros_like(p)
                            state["exp_avg_sq"] = torch.zeros_like(p)
                        state["step"] += 1
                        step_t = state["step"]
                        m, v = state["exp_avg"], state["exp_avg_sq"]
                        m.mul_(b1).add_(g, alpha=1.0 - b1)
                        v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                        bc1 = 1.0 - b1**step_t
                        bc2 = 1.0 - b2**step_t
                        denom = (v / bc2).sqrt().add_(g_eps)
                        upd = (m / bc1) / denom
                        if wd > 0.0:
                            p.mul_(1.0 - aux_lr * wd)
                        p.add_(upd, alpha=-aux_lr)
            return loss

    return _MuonWithAuxAdamW(groups)


def build_cautious_adamw_optimizer(
    model_or_params: Any,
    *,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
) -> Any:
    """Cautious AdamW (Liang et al. 2024, arXiv:2411.16085 Algorithm 1)."""
    import torch
    from torch.optim import Optimizer

    groups = split_named_parameters(model_or_params, weight_decay=weight_decay)

    class _CautiousAdamW(Optimizer):
        def __init__(self, param_groups: list[dict[str, Any]]) -> None:
            super().__init__(
                param_groups,
                {"lr": lr, "weight_decay": weight_decay, "betas": betas, "eps": eps},
            )

        @torch.no_grad()
        def step(self, closure: Any = None) -> Any:
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                g_lr = float(group["lr"])
                wd = float(group["weight_decay"])
                b1, b2 = group["betas"]
                g_eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    u = (m / (1.0 - b1**t)) / ((v / (1.0 - b2**t)).sqrt().add_(g_eps))
                    mask = (u * g > 0).to(g.dtype)
                    u = u * mask / mask.mean().clamp(min=1e-6)
                    if wd > 0.0:
                        p.mul_(1.0 - g_lr * wd)
                    p.add_(u, alpha=-g_lr)
            return loss

    return _CautiousAdamW(groups)


def build_c_optim_adamw_optimizer(
    model_or_params: Any,
    *,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    betas: tuple[float, float] | list[float] = (0.9, 0.999),
    eps: float = 1e-8,
    correct_bias: bool = True,
    no_deprecation_warning: bool = True,
    foreach: bool = False,
    fused: bool = False,
) -> Any:
    """
    Purpose: Build upstream C-Optim Cautious AdamW without reimplementing from scratch.
    Logic: Split parameters into decay/no-decay groups and pass them to the vendored
        ``kyleliang919/C-Optim`` ``AdamW`` class (``kalibrium.vendor.c_optim.c_adamw``).

    Args:
        model_or_params (Any): PyTorch ``nn.Module``, named parameter pairs, or tensors.
        lr (float): Base learning rate.
        weight_decay (float): Decoupled weight decay applied to 2D+ non-norm/non-bias weights.
        betas (tuple[float, float] | list[float]): Exponential decay coefficients ``(b1, b2)``.
        eps (float): Numerical stability denominator epsilon.
        correct_bias (bool): Whether to apply Adam bias correction.
        no_deprecation_warning (bool): Suppress upstream ``AdamW`` FutureWarning.
        foreach (bool): Enable upstream compiled async multi-tensor foreach updates.
        fused (bool): Forwarded upstream ``fused`` constructor option.

    Returns:
        Any: Configured ``kalibrium.vendor.c_optim.c_adamw.AdamW`` optimizer instance.
    """
    from kalibrium.vendor.c_optim.c_adamw import AdamW as COptimAdamW

    groups = split_named_parameters(model_or_params, weight_decay=weight_decay)
    beta_pair = (float(betas[0]), float(betas[1]))
    return COptimAdamW(
        groups,
        lr=lr,
        betas=beta_pair,
        eps=eps,
        weight_decay=weight_decay,
        correct_bias=correct_bias,
        no_deprecation_warning=no_deprecation_warning,
        foreach=foreach,
        fused=fused,
    )


def build_ademamix_optimizer(
    model_or_params: Any,
    *,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    betas: tuple[float, float, float] = (0.9, 0.999, 0.9999),
    alpha: float = 5.0,
    t_alpha_beta3: int = 0,
    eps: float = 1e-8,
) -> Any:
    """AdEMAMix (Pagliardini et al. 2024, arXiv:2409.03137 Algorithm 1; apple/ml-ademamix)."""
    import torch
    from torch.optim import Optimizer

    groups = split_named_parameters(model_or_params, weight_decay=weight_decay)

    class _AdEMAMix(Optimizer):
        def __init__(self, param_groups: list[dict[str, Any]]) -> None:
            super().__init__(
                param_groups,
                {
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "betas": betas,
                    "alpha": alpha,
                    "t_alpha_beta3": t_alpha_beta3,
                    "eps": eps,
                },
            )

        @torch.no_grad()
        def step(self, closure: Any = None) -> Any:
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                g_lr = float(group["lr"])
                wd = float(group["weight_decay"])
                b1, b2, b3 = group["betas"]
                a_target = float(group["alpha"])
                warmup = int(group["t_alpha_beta3"])
                g_eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["m1"] = torch.zeros_like(p)
                        state["m2"] = torch.zeros_like(p)
                        state["nu"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    if warmup > 0 and t < warmup:
                        frac = t / float(warmup)
                        a_t = frac * a_target
                        # Log-linear interpolation between b1 and b3 per Sec. 3.
                        ln_b1 = math.log(max(1.0 - b1, 1e-8))
                        ln_b3 = math.log(max(1.0 - b3, 1e-8))
                        b3_t = 1.0 - math.exp((1.0 - frac) * ln_b1 + frac * ln_b3)
                    else:
                        a_t = a_target
                        b3_t = b3
                    m1, m2, nu = state["m1"], state["m2"], state["nu"]
                    m1.mul_(b1).add_(g, alpha=1.0 - b1)
                    m2.mul_(b3_t).add_(g, alpha=1.0 - b3_t)
                    nu.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    m1_hat = m1 / (1.0 - b1**t)
                    nu_hat = nu / (1.0 - b2**t)
                    upd = (m1_hat + a_t * m2) / (nu_hat.sqrt().add_(g_eps))
                    if wd > 0.0:
                        p.mul_(1.0 - g_lr * wd)
                    p.add_(upd, alpha=-g_lr)
            return loss

    return _AdEMAMix(groups)


def build_schedule_free_adamw_optimizer(
    model_or_params: Any,
    *,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_lr_power: float = 2.0,
) -> Any:
    """Schedule-Free AdamW (Defazio et al. 2024, arXiv:2405.15682 Eq. 3-5; facebookresearch/schedule_free)."""
    import torch
    from torch.optim import Optimizer

    groups = split_named_parameters(model_or_params, weight_decay=weight_decay)

    class _ScheduleFreeAdamW(Optimizer):
        def __init__(self, param_groups: list[dict[str, Any]]) -> None:
            super().__init__(
                param_groups,
                {
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "betas": betas,
                    "eps": eps,
                    "weight_lr_power": weight_lr_power,
                    "weight_sum": 0.0,
                    "k": 0,
                    "train_mode": True,
                },
            )

        @torch.no_grad()
        def eval(self) -> None:
            for group in self.param_groups:
                if not group["train_mode"]:
                    continue
                b1 = group["betas"][0]
                for p in group["params"]:
                    state = self.state.get(p)
                    if state and "z" in state:
                        # y = (1 - b1) * z + b1 * x  -> x = (y - (1 - b1) * z) / b1
                        p.lerp_(end=state["z"], weight=1.0 - 1.0 / max(b1, 1e-8))
                group["train_mode"] = False

        @torch.no_grad()
        def train(self) -> None:
            for group in self.param_groups:
                if group["train_mode"]:
                    continue
                b1 = group["betas"][0]
                for p in group["params"]:
                    state = self.state.get(p)
                    if state and "z" in state:
                        p.lerp_(end=state["z"], weight=1.0 - b1)
                group["train_mode"] = True

        @torch.no_grad()
        def step(self, closure: Any = None) -> Any:
            if any(not g["train_mode"] for g in self.param_groups):
                self.train()
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                g_lr = float(group["lr"])
                wd = float(group["weight_decay"])
                b1, b2 = group["betas"]
                g_eps = float(group["eps"])
                k = group["k"] + 1
                group["k"] = k
                weight = g_lr ** float(group["weight_lr_power"])
                group["weight_sum"] += weight
                ckp1 = weight / max(group["weight_sum"], 1e-12)
                bc2 = 1.0 - b2**k

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["z"] = p.detach().clone()
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    z, v = state["z"], state["exp_avg_sq"]
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    denom = (v / bc2).sqrt().add_(g_eps)
                    y = p
                    # Extract x from y = (1 - b1)*z + b1*x, update x and z, then set p = y_next.
                    x = (y - (1.0 - b1) * z) / max(b1, 1e-8)
                    z_step = g / denom + (wd * y if wd > 0.0 else 0.0)
                    z.add_(z_step, alpha=-g_lr)
                    x.mul_(1.0 - ckp1).add_(z, alpha=ckp1)
                    y_next = (1.0 - b1) * z + b1 * x
                    p.copy_(y_next)
            return loss

    return _ScheduleFreeAdamW(groups)


def build_soap_optimizer(
    model_or_params: Any,
    *,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.95, 0.999),
    eps: float = 1e-8,
    precondition_frequency: int = 10,
    max_precond_dim: int = 2048,
) -> Any:
    """SOAP: Adam in Shampoo's Kronecker eigenbasis (Vyas et al. 2024, arXiv:2409.11321)."""
    import torch
    from torch.optim import Optimizer

    groups = split_named_parameters(model_or_params, weight_decay=weight_decay)

    class _SOAP(Optimizer):
        def __init__(self, param_groups: list[dict[str, Any]]) -> None:
            super().__init__(
                param_groups,
                {
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "betas": betas,
                    "eps": eps,
                    "precondition_frequency": precondition_frequency,
                    "max_precond_dim": max_precond_dim,
                },
            )

        @staticmethod
        def _eigh_q(mat: Any) -> Any:
            reg = mat.float() + 1e-6 * torch.eye(
                mat.size(0), device=mat.device, dtype=torch.float32
            )
            vals, vecs = torch.linalg.eigh(reg)
            idx = vals.argsort(descending=True)
            return vecs[:, idx].to(mat.dtype)

        @torch.no_grad()
        def step(self, closure: Any = None) -> Any:
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                g_lr = float(group["lr"])
                wd = float(group["weight_decay"])
                b1, b2 = group["betas"]
                g_eps = float(group["eps"])
                freq = int(group["precondition_frequency"])
                max_dim = int(group["max_precond_dim"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    use_shampoo = (
                        p.ndim == 2 and p.size(0) <= max_dim and p.size(1) <= max_dim
                    )
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                        if use_shampoo:
                            state["L"] = torch.zeros(
                                p.size(0),
                                p.size(0),
                                device=p.device,
                                dtype=torch.float32,
                            )
                            state["R"] = torch.zeros(
                                p.size(1),
                                p.size(1),
                                device=p.device,
                                dtype=torch.float32,
                            )
                            state["Q_L"] = torch.eye(
                                p.size(0), device=p.device, dtype=p.dtype
                            )
                            state["Q_R"] = torch.eye(
                                p.size(1), device=p.device, dtype=p.dtype
                            )

                    state["step"] += 1
                    t = state["step"]
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    if use_shampoo:
                        gf = g.float()
                        state["L"].mul_(b2).add_(gf @ gf.mT, alpha=1.0 - b2)
                        state["R"].mul_(b2).add_(gf.mT @ gf, alpha=1.0 - b2)
                        if t == 1 or t % freq == 0:
                            state["Q_L"] = self._eigh_q(state["L"]).to(p.dtype)
                            state["Q_R"] = self._eigh_q(state["R"]).to(p.dtype)
                        q_l, q_r = state["Q_L"], state["Q_R"]
                        g_rot = q_l.mT @ g @ q_r
                        m.mul_(b1).add_(g_rot, alpha=1.0 - b1)
                        v.mul_(b2).addcmul_(g_rot, g_rot, value=1.0 - b2)
                        bc1, bc2 = 1.0 - b1**t, 1.0 - b2**t
                        upd_rot = (m / bc1) / ((v / bc2).sqrt().add_(g_eps))
                        upd = q_l @ upd_rot @ q_r.mT
                    else:
                        m.mul_(b1).add_(g, alpha=1.0 - b1)
                        v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                        bc1, bc2 = 1.0 - b1**t, 1.0 - b2**t
                        upd = (m / bc1) / ((v / bc2).sqrt().add_(g_eps))

                    if wd > 0.0:
                        p.mul_(1.0 - g_lr * wd)
                    p.add_(upd, alpha=-g_lr)
            return loss

    return _SOAP(groups)


def build_optimizer(slug: str, model_or_params: Any, **params: Any) -> Any:
    """Build a SOTA PyTorch optimizer for ``slug`` with proper decay parameter grouping."""
    import torch

    if slug == "adamw":
        groups = split_named_parameters(
            model_or_params, weight_decay=float(params.get("weight_decay", 0.01))
        )
        return torch.optim.AdamW(
            groups,
            lr=float(params.get("lr", 2e-5)),
            betas=tuple(params.get("betas", (0.9, 0.999))),  # type: ignore[arg-type]
            eps=float(params.get("eps", 1e-8)),
        )
    if slug == "muon":
        return build_muon_optimizer(model_or_params, **params)
    if slug == "cautious-adamw":
        return build_cautious_adamw_optimizer(model_or_params, **params)
    if slug == "c-adamw":
        return build_c_optim_adamw_optimizer(model_or_params, **params)
    if slug == "ademamix":
        return build_ademamix_optimizer(model_or_params, **params)
    if slug == "schedule-free-adamw":
        return build_schedule_free_adamw_optimizer(model_or_params, **params)
    if slug == "soap":
        return build_soap_optimizer(model_or_params, **params)
    raise ValueError(f"optimizer {slug!r} has no factory")
