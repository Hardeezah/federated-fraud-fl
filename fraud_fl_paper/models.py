from typing import Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


class FraudMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (128, 64, 32),
        dropout: float = 0.2,
        use_batchnorm: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout
        self.use_batchnorm = use_batchnorm

        layers = []
        in_features = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_features, hidden_dim))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_features = hidden_dim
        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def fp32_size_kb(self) -> float:
        return (self.parameter_count() * 4.0) / 1024.0


class SmoothedFocalLoss(nn.Module):
    def __init__(
        self,
        pos_count: int,
        total_count: int,
        gamma: float = 2.0,
        smoothing_lambda: float = 1.0,
        min_alpha: float = 0.5,
        max_alpha: float = 0.95,
        use_focal: bool = True,
        amount_weighted: bool = False,
        normalized_alpha: bool = False,
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.use_focal = bool(use_focal)
        self.amount_weighted = bool(amount_weighted)
        self.normalized_alpha = bool(normalized_alpha)

        if normalized_alpha:
            neg_count = max(float(total_count) - float(pos_count), 0.0)
            raw_alpha = (neg_count + smoothing_lambda) / (float(total_count) + 2.0 * smoothing_lambda)
        else:
            raw_alpha = (float(total_count) + 2.0 * smoothing_lambda) / (
                2.0 * (float(pos_count) + smoothing_lambda)
            )
        self.alpha_pos = float(max(min_alpha, min(max_alpha, raw_alpha)))
        self.alpha_neg = 1.0 - self.alpha_pos

    def per_sample_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        amounts: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        targets_float = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets_float, reduction="none")
        if not self.use_focal:
            loss = bce
        else:
            probs = torch.sigmoid(logits)
            p_t = probs * targets_float + (1.0 - probs) * (1.0 - targets_float)
            alpha_t = self.alpha_pos * targets_float + self.alpha_neg * (1.0 - targets_float)
            modulating = (1.0 - p_t).clamp(min=1e-6).pow(self.gamma)
            loss = alpha_t * modulating * bce

        if self.amount_weighted and amounts is not None:
            norm_weights = 1.0 + torch.log1p(amounts.float().clamp(min=0.0))
            norm_weights = norm_weights / norm_weights.mean().clamp(min=1e-6)
            loss = loss * norm_weights

        return loss

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        amounts: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.per_sample_loss(logits, targets, amounts).mean()
