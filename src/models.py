"""Архитектуры нейросетей: LSTM и TCN (выразительные, без жёсткого lag-56 residual).

Исправление относительно v1: раньше pred = lag56 + 0.42*tanh(corr) почти не давал
модели учиться. Теперь pred = last_value + free_correction.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class LSTMBase(nn.Module):
    """LSTM-прогнозист.

    Вход:
      h        — история в масштабе (x - mean) / std, shape (B, SEQ)
      cal      — календарные признаки целевого дня (B, 6)
      material — индекс материала (B,)

    Выход: прогноз в том же нормализованном масштабе.
    """

    def __init__(self, n_materials: int = 9, hidden: int = 64, emb_dim: int = 8, cal_dim: int = 6):
        super().__init__()
        self.emb = nn.Embedding(n_materials, emb_dim)
        self.rnn = nn.LSTM(1, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(
            nn.Linear(hidden + emb_dim + cal_dim, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, h: torch.Tensor, cal: torch.Tensor, material: torch.Tensor) -> torch.Tensor:
        _, (hn, _) = self.rnn(h.unsqueeze(-1))
        base = h[:, -1]
        corr = self.head(torch.cat([hn[-1], self.emb(material), cal], dim=-1)).squeeze(-1)
        return base + corr


class ResidualTCN(nn.Module):
    """TCN с dilation и свободной residual-поправкой к последнему значению."""

    def __init__(
        self,
        n_materials: int = 9,
        channels: int = 48,
        dilations: tuple = (1, 2, 4, 8),
        emb_dim: int = 8,
        cal_dim: int = 6,
    ):
        super().__init__()
        self.emb = nn.Embedding(n_materials, emb_dim)
        self.start = nn.Conv1d(1, channels, kernel_size=1)
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(channels, channels, kernel_size=3, padding=d, dilation=d),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Conv1d(channels, channels, kernel_size=1),
                )
                for d in dilations
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(channels + emb_dim + cal_dim + 3, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, h: torch.Tensor, cal: torch.Tensor, material: torch.Tensor) -> torch.Tensor:
        z = self.start(h.unsqueeze(1))
        for layer in self.layers:
            z = F.gelu(z + layer(z))

        def lag(k: int) -> torch.Tensor:
            return h[:, -k] if h.size(1) > k else h[:, -1]

        summary = torch.stack([lag(1), lag(7), lag(14)], dim=-1)
        feat = torch.cat([z[:, :, -1], self.emb(material), cal, summary], dim=-1)
        corr = self.head(feat).squeeze(-1)
        return h[:, -1] + corr


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)