"""PyTorch classification, ordinal & regression heads, PEFT LoRA wrappers and regularisers.

Kept torch-lazy so importing ``kalibrium.techniques`` works without torch/peft.
References and verified arXiv IDs:

* Multi-Sample Dropout Head (``msd-head``) — Inoue, "Multi-Sample Dropout for
  Accelerated Training and Better Generalization" (arXiv:1905.09788).
* Cosine Classifier Head (``cosine-head``) — L2-normalised feature & weight
  classification with temperature scaling (arXiv:2404.08720 / arXiv:2510.11160).
* CORAL Head (``coral-head``) — Cao et al., "Rank Consistent Ordinal Regression
  for Neural Networks" (arXiv:1901.07884).
* CORN Head (``corn-head``) — Shi et al., "Deep Neural Networks for Rank-Consistent
  Ordinal Regression Based On Conditional Probabilities" (arXiv:2111.08851).
* HL-Gauss Histogram Head (``hl-gauss-head``) — Farebrother et al., "Stop
  Regressing: Training Value Functions via Classification for Scalable Deep RL"
  (arXiv:2403.03950).
* R-Drop Consistency (``r-drop``) — Wu et al., "R-Drop: Regularized Dropout for
  Neural Networks" (arXiv:2106.14448), https://github.com/dropreg/R-Drop (MIT).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

#: Config attribute a checkpoint uses to declare a non-default head.
HEAD_CONFIG_KEY = "arc_head"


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
    """Wrap a sequence-classification model in LoRA adapters.

    Forces the classification head into ``modules_to_save`` so PEFT does not
    freeze it at random initialisation.
    """
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise ValueError("peft is not installed: pip install peft") from exc

    heads = modules_to_save or ([detect_head(model)] if detect_head(model) else [])
    if not heads:
        raise ValueError(
            "no classification head found on the model: pass modules_to_save "
            "explicitly, e.g. ['classifier'] or ['score']"
        )
    config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        inference_mode=False,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        modules_to_save=list(heads),
        bias=bias,
    )
    return get_peft_model(model, config)


def detect_head(model: Any) -> str | None:
    """Name of the classification head of a transformers model, or None."""
    for name in ("classifier", "score", "classification_head", "head"):
        head = getattr(model, name, None)
        if head is None:
            continue
        if hasattr(head, "out_features"):
            return name
        children = getattr(head, "modules", None)
        if callable(children) and any(
            hasattr(child, "out_features") for child in children()
        ):
            return name
    return None


def head_linear(model: Any) -> Any:
    """Return the final ``nn.Linear`` inside the classification head of ``model``."""
    name = detect_head(model)
    if name is None:
        return None
    head = getattr(model, name)
    if hasattr(head, "out_features"):
        return head
    linears = [child for child in head.modules() if hasattr(child, "out_features")]
    return linears[-1] if linears else None


def build_msd_head(
    in_features: int, num_labels: int, *, num_samples: int = 5, dropout: float = 0.5
) -> Any:
    """Multi-Sample Dropout classification head (Inoue 2019, arXiv:1905.09788).

    Applies ``num_samples`` independent dropout masks before one shared linear
    classifier and averages the logits during training; identical to one linear
    layer at ``eval()``.
    """
    from torch import nn

    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")

    class _MultiSampleDropoutHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dropouts = nn.ModuleList(
                [nn.Dropout(float(dropout)) for _ in range(int(num_samples))]
            )
            self.fc = nn.Linear(in_features, num_labels)

        def forward(self, x: Any) -> Any:
            total = self.fc(self.dropouts[0](x))
            for drop in self.dropouts[1:]:
                total = total + self.fc(drop(x))
            return total / len(self.dropouts)

    return _MultiSampleDropoutHead()


def build_cosine_head(
    in_features: int,
    num_labels: int,
    *,
    scale: float = 16.0,
    learnable_scale: bool = True,
    dropout: float = 0.1,
) -> Any:
    """L2-normalised cosine similarity classifier head with temperature scaling.

    Bounding feature and class prototype norms prevents logit blow-up and
    stabilises tail-class calibration (arXiv:2404.08720 / arXiv:2510.11160).
    """
    import torch
    import torch.nn.functional as F
    from torch import nn

    class _CosineClassifierHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.drop = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()
            self.fc = nn.Linear(in_features, num_labels, bias=False)
            if learnable_scale:
                self.scale = nn.Parameter(
                    torch.tensor(float(scale), dtype=torch.float32)
                )
            else:
                self.register_buffer(
                    "scale", torch.tensor(float(scale), dtype=torch.float32)
                )

        def forward(self, x: Any) -> Any:
            norm_x = F.normalize(self.drop(x), dim=-1)
            norm_w = F.normalize(self.fc.weight, dim=-1)
            return self.scale * F.linear(norm_x, norm_w)

    return _CosineClassifierHead()


def build_reg_linear_head(
    in_features: int,
    *,
    dropout: float = 0.1,
    out_bounds: tuple[float, float] | Sequence[float] | None = None,
) -> Any:
    """Linear scalar regression head with optional sigmoid range bounding."""
    import torch
    from torch import nn

    bounds = (
        (float(out_bounds[0]), float(out_bounds[1])) if out_bounds is not None else None
    )
    if bounds is not None and bounds[1] <= bounds[0]:
        raise ValueError(f"out_bounds must satisfy low < high, got {bounds}")

    class _LinearRegressionHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_features = int(in_features)
            self.out_features = 1
            self.out_bounds = bounds
            self.drop = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()
            self.fc = nn.Linear(int(in_features), 1)

        def forward(self, x: Any) -> Any:
            out = self.fc(self.drop(x))
            if self.out_bounds is None:
                return out
            lo, hi = self.out_bounds
            return lo + (hi - lo) * torch.sigmoid(out)

    return _LinearRegressionHead()


def build_reg_mlp_head(
    in_features: int,
    *,
    hidden_dims: Sequence[int] = (256,),
    dropout: float = 0.2,
    out_bounds: tuple[float, float] | Sequence[float] | None = None,
) -> Any:
    """Two-layer (or configurable) GELU MLP scalar regression head."""
    import torch
    from torch import nn

    dims = [int(d) for d in (hidden_dims or (256,))]
    bounds = (
        (float(out_bounds[0]), float(out_bounds[1])) if out_bounds is not None else None
    )
    if bounds is not None and bounds[1] <= bounds[0]:
        raise ValueError(f"out_bounds must satisfy low < high, got {bounds}")

    class _MLPRegressionHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_features = int(in_features)
            self.out_features = 1
            self.out_bounds = bounds
            layers: list[Any] = []
            width = int(in_features)
            for size in dims:
                layers += [
                    nn.Linear(width, size),
                    nn.GELU(),
                    nn.Dropout(float(dropout)),
                ]
                width = size
            layers.append(nn.Linear(width, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x: Any) -> Any:
            out = self.net(x)
            if self.out_bounds is None:
                return out
            lo, hi = self.out_bounds
            return lo + (hi - lo) * torch.sigmoid(out)

    return _MLPRegressionHead()


def build_coral_head(
    in_features: int,
    num_classes: int = 4,
    *,
    dropout: float = 0.1,
) -> Any:
    """CORAL shared-weight rank-consistent ordinal head (arXiv:1901.07884)."""
    import torch
    from torch import nn

    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    class _CORALHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_features = int(in_features)
            self.num_classes = int(num_classes)
            self.out_features = int(num_classes) - 1
            self.drop = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()
            self.fc = nn.Linear(int(in_features), 1, bias=False)
            self.biases = nn.Parameter(torch.zeros(self.out_features))

        def forward(self, x: Any) -> Any:
            return self.fc(self.drop(x)) + self.biases.unsqueeze(0)

    return _CORALHead()


def build_corn_head(
    in_features: int,
    num_classes: int = 4,
    *,
    dropout: float = 0.1,
) -> Any:
    """CORN conditional ordinal regression head (arXiv:2111.08851)."""
    from torch import nn

    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    class _CORNHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_features = int(in_features)
            self.num_classes = int(num_classes)
            self.out_features = int(num_classes) - 1
            self.drop = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()
            self.fc = nn.Linear(int(in_features), self.out_features)

        def forward(self, x: Any) -> Any:
            return self.fc(self.drop(x))

    return _CORNHead()


def build_hl_gauss_head(
    in_features: int,
    num_bins: int = 32,
    *,
    v_min: float = 1.0,
    v_max: float = 4.0,
    sigma: float | None = None,
    dropout: float = 0.1,
) -> Any:
    """HL-Gauss distributional histogram regression head (arXiv:2403.03950)."""
    import torch
    from torch import nn

    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}")
    if v_max <= v_min:
        raise ValueError(f"v_max must be > v_min, got {v_min}..{v_max}")
    bin_width = (float(v_max) - float(v_min)) / int(num_bins)
    resolved_sigma = float(sigma) if sigma is not None else 0.75 * bin_width

    class _HLGaussHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_features = int(in_features)
            self.out_features = int(num_bins)
            self.num_bins = int(num_bins)
            self.v_min = float(v_min)
            self.v_max = float(v_max)
            self.sigma = resolved_sigma
            edges = torch.linspace(self.v_min, self.v_max, self.num_bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.register_buffer("bin_edges", edges)
            self.register_buffer("bin_centers", centers)
            self.drop = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()
            self.fc = nn.Linear(int(in_features), self.num_bins)

        def forward(self, x: Any) -> Any:
            return self.fc(self.drop(x))

    return _HLGaussHead()


def build_quantile_head(
    in_features: int,
    *,
    quantiles: Sequence[float] = (0.05, 0.5, 0.95),
    dropout: float = 0.1,
    monotonic: bool = False,
) -> Any:
    """Multi-quantile regression head with optional non-crossing parametrisation."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    q_tuple = tuple(float(q) for q in quantiles)
    if not q_tuple or any(q <= 0.0 or q >= 1.0 for q in q_tuple):
        raise ValueError(f"quantiles must lie in (0, 1), got {q_tuple}")
    if any(q_tuple[i] >= q_tuple[i + 1] for i in range(len(q_tuple) - 1)):
        raise ValueError(f"quantiles must be strictly increasing, got {q_tuple}")

    class _QuantileRegressionHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_features = int(in_features)
            self.out_features = len(q_tuple)
            self.quantiles = q_tuple
            self.monotonic = bool(monotonic)
            self.drop = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()
            self.fc = nn.Linear(int(in_features), len(q_tuple))

        def forward(self, x: Any) -> Any:
            raw = self.fc(self.drop(x))
            if not self.monotonic or raw.shape[-1] == 1:
                return raw
            first = raw[..., :1]
            deltas = F.softplus(raw[..., 1:])
            return torch.cat([first, first + torch.cumsum(deltas, dim=-1)], dim=-1)

    return _QuantileRegressionHead()


def _sigmoid_np(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    arr = np.asarray(logits, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -40.0, 40.0)))


def _cumprob_to_class_probs(exceed_probs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert cumulative ``P(y > k)`` matrix ``(n, K-1)`` to class probabilities ``(n, K)``."""
    p = np.clip(np.asarray(exceed_probs, dtype=np.float64), 0.0, 1.0)
    if p.ndim != 2:
        raise ValueError(f"expected 2D exceedance matrix, got shape {p.shape}")
    n, km1 = p.shape
    probs = np.empty((n, km1 + 1), dtype=np.float64)
    probs[:, 0] = 1.0 - p[:, 0]
    for idx in range(1, km1):
        probs[:, idx] = np.maximum(0.0, p[:, idx - 1] - p[:, idx])
    probs[:, km1] = p[:, km1 - 1]
    row_sum = np.sum(probs, axis=1, keepdims=True)
    return probs / np.where(row_sum > 0.0, row_sum, 1.0)


def coral_logits_to_probs(logits: Any) -> NDArray[np.float64]:
    """Decode CORAL logits ``(n, K-1)`` into normalised class probabilities ``(n, K)``."""
    return _cumprob_to_class_probs(_sigmoid_np(np.asarray(logits, dtype=np.float64)))


def corn_logits_to_probs(logits: Any) -> NDArray[np.float64]:
    """Decode CORN conditional logits ``(n, K-1)`` into class probabilities ``(n, K)``."""
    cond = _sigmoid_np(np.asarray(logits, dtype=np.float64))
    exceed = np.cumprod(cond, axis=1)
    return _cumprob_to_class_probs(exceed)


def hl_gauss_logits_to_probs(
    logits: Any,
    *,
    v_min: float = 1.0,
    v_max: float = 4.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Decode HL-Gauss logits ``(n, B)`` into ``(bin_probs, expected_values)``."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exp = np.exp(shifted)
    bin_probs = exp / np.sum(exp, axis=1, keepdims=True)
    edges = np.linspace(float(v_min), float(v_max), arr.shape[1] + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    expected = bin_probs @ centers
    return bin_probs, expected


def hl_gauss_bin_probs_to_class_probs(
    bin_probs: Any,
    classes: Sequence[float] | NDArray[np.floating[Any]],
    *,
    v_min: float = 1.0,
    v_max: float = 4.0,
) -> NDArray[np.float64]:
    """Project HL-Gauss bin mass ``(n, B)`` onto discrete ordered classes via Voronoi intervals."""
    probs = np.asarray(bin_probs, dtype=np.float64)
    ordered = np.asarray([float(c) for c in classes], dtype=np.float64)
    if ordered.ndim != 1 or ordered.size < 2:
        raise ValueError("classes must have at least 2 ordered numeric values")
    mids = 0.5 * (ordered[:-1] + ordered[1:])
    class_lo = np.concatenate([[-np.inf], mids])
    class_hi = np.concatenate([mids, [np.inf]])

    edges = np.linspace(float(v_min), float(v_max), probs.shape[1] + 1)
    bin_lo = edges[:-1]
    bin_hi = edges[1:]
    bin_width = bin_hi - bin_lo
    overlap = np.maximum(
        0.0,
        np.minimum(bin_hi[:, None], class_hi[None, :])
        - np.maximum(bin_lo[:, None], class_lo[None, :]),
    )
    weights = overlap / bin_width[:, None]
    class_probs = probs @ weights
    row_sum = np.sum(class_probs, axis=1, keepdims=True)
    return class_probs / np.where(row_sum > 0.0, row_sum, 1.0)


def build_head(slug: str, in_features: int, num_labels: int, **params: Any) -> Any:
    """Instantiate the classification, ordinal or regression head module for ``slug``."""
    from torch import nn

    if slug == "linear-head":
        dropout = float(params.get("dropout", 0.0))
        return nn.Sequential(
            nn.Dropout(dropout) if dropout else nn.Identity(),
            nn.Linear(in_features, num_labels),
        )
    if slug == "mlp-head":
        hidden = [int(d) for d in (params.get("hidden_dims") or [256])]
        dropout = float(params.get("dropout", 0.3))
        layers: list[Any] = []
        width = in_features
        for size in hidden:
            layers += [nn.Linear(width, size), nn.GELU(), nn.Dropout(dropout)]
            width = size
        layers.append(nn.Linear(width, num_labels))
        return nn.Sequential(*layers)
    if slug == "msd-head":
        return build_msd_head(
            in_features,
            num_labels,
            num_samples=int(params.get("num_samples", 5)),
            dropout=float(params.get("dropout", 0.5)),
        )
    if slug == "cosine-head":
        return build_cosine_head(
            in_features,
            num_labels,
            scale=float(params.get("scale", 16.0)),
            learnable_scale=bool(params.get("learnable_scale", True)),
            dropout=float(params.get("dropout", 0.1)),
        )
    if slug == "reg-linear-head":
        return build_reg_linear_head(
            in_features,
            dropout=float(params.get("dropout", 0.1)),
            out_bounds=params.get("out_bounds"),
        )
    if slug == "reg-mlp-head":
        return build_reg_mlp_head(
            in_features,
            hidden_dims=params.get("hidden_dims") or (256,),
            dropout=float(params.get("dropout", 0.2)),
            out_bounds=params.get("out_bounds"),
        )
    if slug == "coral-head":
        return build_coral_head(
            in_features,
            num_classes=int(params.get("num_classes") or num_labels),
            dropout=float(params.get("dropout", 0.1)),
        )
    if slug == "corn-head":
        return build_corn_head(
            in_features,
            num_classes=int(params.get("num_classes") or num_labels),
            dropout=float(params.get("dropout", 0.1)),
        )
    if slug == "hl-gauss-head":
        return build_hl_gauss_head(
            in_features,
            num_bins=int(params.get("num_bins", 32)),
            v_min=float(params.get("v_min", 1.0)),
            v_max=float(params.get("v_max", 4.0)),
            sigma=float(params["sigma"]) if params.get("sigma") is not None else None,
            dropout=float(params.get("dropout", 0.1)),
        )
    if slug == "quantile-head":
        return build_quantile_head(
            in_features,
            quantiles=tuple(
                float(q) for q in (params.get("quantiles") or (0.05, 0.5, 0.95))
            ),
            dropout=float(params.get("dropout", 0.1)),
            monotonic=bool(params.get("monotonic", False)),
        )
    raise ValueError(f"head {slug!r} has no factory")


def replace_head(model: Any, slug: str, params: dict[str, Any]) -> Any:
    """Swap the head of ``model`` and declare it in ``config.arc_head``."""
    name = detect_head(model)
    old = head_linear(model) if name else None
    if name is None or old is None:
        raise ValueError("no classification head found on the model")
    head = build_head(slug, int(old.in_features), int(old.out_features), **params)
    setattr(model, name, head)
    if hasattr(head, "out_features"):
        model.config.num_labels = int(head.out_features)
    setattr(model.config, HEAD_CONFIG_KEY, {"technique": slug, **params})
    return model


def apply_declared_head(model: Any) -> Any:
    """Rebuild the head declared in ``model.config.arc_head``, if any."""
    spec = getattr(model.config, HEAD_CONFIG_KEY, None)
    if not spec:
        return model
    copied = dict(spec)
    slug = str(copied.pop("technique"))
    return replace_head(model, slug, copied)


def rdrop_kl_loss(logits_a: Any, logits_b: Any, *, mode: str = "multilabel") -> Any:
    """Symmetric KL divergence between two dropout passes (Wu et al. 2021, arXiv:2106.14448 Eq. 2 & 4).

    Reference repo: https://github.com/dropreg/R-Drop. For independent multi-label
    Bernoulli logits ``z_1, z_2``, ``KL(p1||p2) + KL(p2||p1)`` equals
    ``(sigmoid(z1) - sigmoid(z2)) * (z1 - z2)`` identically without log(0) overflow.
    Multiplies by ``0.5`` and averages over batch items.
    """
    import torch
    import torch.nn.functional as F

    if mode == "multilabel":
        pa = torch.sigmoid(logits_a.float())
        pb = torch.sigmoid(logits_b.float())
        sym_kl = ((pa - pb) * (logits_a.float() - logits_b.float())).sum(dim=-1)
        return 0.5 * sym_kl.mean()
    if mode == "multiclass":
        lp1 = F.log_softmax(logits_a.float(), dim=-1)
        lp2 = F.log_softmax(logits_b.float(), dim=-1)
        p1 = lp1.exp()
        p2 = lp2.exp()
        kl12 = F.kl_div(lp2, p1, reduction="batchmean")
        kl21 = F.kl_div(lp1, p2, reduction="batchmean")
        return 0.5 * (kl12 + kl21)
    raise ValueError(f"unknown mode {mode!r}: expected multilabel or multiclass")


def build_regularizer(slug: str, **params: Any) -> Any:
    """Return a callable regulariser object for ``slug``."""
    from torch import nn

    if slug == "r-drop":
        alpha = float(params.get("alpha", 0.5))
        mode = str(params.get("mode", "multilabel"))

        class _RDropRegularizer(nn.Module):
            """Combines supervised losses across two passes with symmetric KL consistency (arXiv:2106.14448)."""

            def __init__(self) -> None:
                super().__init__()
                self.alpha = alpha
                self.mode = mode

            def forward(
                self,
                base_criterion: Any,
                logits_a: Any,
                logits_b: Any,
                targets: Any,
            ) -> Any:
                sup = 0.5 * (
                    base_criterion(logits_a, targets)
                    + base_criterion(logits_b, targets)
                )
                return sup + self.alpha * rdrop_kl_loss(
                    logits_a, logits_b, mode=self.mode
                )

        return _RDropRegularizer()
    raise ValueError(f"regularisation {slug!r} has no factory")
