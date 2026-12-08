"""Stage 4 (Modelling): Modular PyTorch Deep Learning Architectures.

Implements four progressively expressive neural architectures for hourly urban mobility
demand forecasting, adhering to PROJECT_RULES.md:
1. DeepMLP           - Multi-layer feedforward network with BatchNorm, GELU, and Dropout.
2. TabularResNet     - Pre-activation skip-connection residual network for tabular data
                       (inspired by Gorishniy et al., NeurIPS 2021).
3. StackedLSTM       - 2-layer recurrent sequence network over 24-hour causal lookback windows.
4. CNNLSTMAttention  - Hybrid 1D-Convolutional + BiLSTM + Bahdanau Temporal Self-Attention
                       network with interpretable lag-attribution weights.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


class DeepMLP(nn.Module):
    """Feedforward Deep Neural Network for 2D point-in-time tabular features."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Tuple[int, int, int] = (128, 64, 32),
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        h1, h2, h3 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
            nn.Linear(h2, h3),
            nn.BatchNorm1d(h3),
            nn.GELU(),
            nn.Linear(h3, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ResidualTabularBlock(nn.Module):
    """Pre-activation residual block with near-zero output scaling for stable optimization."""

    def __init__(self, dim: int, dropout: float = 0.20) -> None:
        super().__init__()
        fc1 = nn.Linear(dim, dim)
        fc2 = nn.Linear(dim, dim)
        nn.init.xavier_uniform_(fc2.weight, gain=0.2)
        nn.init.zeros_(fc2.bias)
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            fc1,
            nn.GELU(),
            nn.Dropout(dropout),
            fc2,
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResNet(nn.Module):
    """Deep Residual Network tailored for heterogeneous tabular weather & calendar features."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_blocks: int = 2,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [ResidualTabularBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


class StackedLSTM(nn.Module):
    """2-Layer Stacked LSTM capturing 24-hour diurnal momentum across causal sequences."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 96,
        num_layers: int = 2,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
            nn.Linear(hidden_dim, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, T=24, D)
        out, _ = self.lstm(x_seq)
        terminal_state = out[:, -1, :]
        return self.head(terminal_state).squeeze(-1)


class BahdanauTemporalAttention(nn.Module):
    """Additive temporal attention pooling over sequence hidden states (B, T, H)."""

    def __init__(self, hidden_dim: int, attn_dim: int = 64) -> None:
        super().__init__()
        self.score_net = nn.Sequential(
            nn.Linear(hidden_dim, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1, bias=False),
        )

    def forward(self, h_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # h_seq: (B, T, H)
        scores = self.score_net(h_seq).squeeze(-1)  # (B, T)
        weights = torch.softmax(scores, dim=1)  # (B, T)
        context = torch.bmm(weights.unsqueeze(1), h_seq).squeeze(1)  # (B, H)
        return context, weights


class CNNLSTMAttention(nn.Module):
    """Hybrid 1D-CNN + BiLSTM + Temporal Attention network over causal 24h windows.

    Note on causality: Every input window x_seq = [x_{t-23}, ..., x_t] contains strictly
    historical and current exogenous observations up to target hour t. Applying Conv1d and
    BiLSTM within this closed historical window extracts multi-scale past weather transitions
    (e.g., antecedent rainfall 2-4 hours earlier) with zero future data leakage.
    """

    def __init__(
        self,
        input_dim: int,
        conv_channels: int = 48,
        lstm_hidden: int = 48,
        num_layers: int = 2,
        dropout: float = 0.22,
    ) -> None:
        super().__init__()
        self.conv_branch = nn.Sequential(
            nn.Conv1d(input_dim, conv_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_channels),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_channels),
            nn.GELU(),
        )
        self.shortcut = nn.Conv1d(input_dim, conv_channels, kernel_size=1)

        self.bilstm = nn.LSTM(
            input_size=conv_channels,
            hidden_size=lstm_hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        enc_dim = lstm_hidden * 2
        self.attention = BahdanauTemporalAttention(enc_dim, attn_dim=64)

        # Concatenate attention context + terminal hour representation (t)
        self.head = nn.Sequential(
            nn.LayerNorm(enc_dim * 2),
            nn.Linear(enc_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
            nn.Linear(64, 1),
        )

    def forward_with_attention(
        self, x_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Permute (B, T, D) -> (B, D, T) for temporal 1D convolution
        x_t = x_seq.transpose(1, 2)
        conv_feat = self.conv_branch(x_t) + self.shortcut(x_t)
        conv_seq = conv_feat.transpose(1, 2)  # (B, T, C)

        lstm_out, _ = self.bilstm(conv_seq)  # (B, T, 2*H)
        context, attn_weights = self.attention(lstm_out)
        terminal = lstm_out[:, -1, :]
        combined = torch.cat([context, terminal], dim=-1)
        pred = self.head(combined).squeeze(-1)
        return pred, attn_weights

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        pred, _ = self.forward_with_attention(x_seq)
        return pred


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model_by_name(
    model_name: str, input_dim: int, dropout: float = 0.20
) -> nn.Module:
    """Factory function instantiating any registered PyTorch architecture."""
    registry: Dict[str, callable] = {
        "DeepMLP": lambda: DeepMLP(input_dim=input_dim, dropout=dropout),
        "TabularResNet": lambda: TabularResNet(input_dim=input_dim, dropout=min(dropout, 0.15)),
        "StackedLSTM": lambda: StackedLSTM(input_dim=input_dim, dropout=dropout),
        "CNNLSTMAttention": lambda: CNNLSTMAttention(input_dim=input_dim, dropout=dropout),
    }
    if model_name not in registry:
        raise ValueError(f"Unknown model_name '{model_name}'. Expected one of {list(registry)}")
    return registry[model_name]()
