"""
Bidirectional LSTM with attention for demand forecasting.
Input:  (batch, seq_len, n_features)
Output: (batch, forecast_horizon)
"""
import torch
import torch.nn as nn


class TemporalAttention(nn.Module):
    """Additive attention over time steps."""
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, H) → context: (B, H)
        scores = self.attn(x).squeeze(-1)            # (B, T)
        weights = torch.softmax(scores, dim=1)        # (B, T)
        context = (x * weights.unsqueeze(-1)).sum(1)  # (B, H)
        return context


class DemandLSTM(nn.Module):
    def __init__(self, input_size: int = 6, hidden_size: int = 128,
                 num_layers: int = 2, dropout: float = 0.3,
                 forecast_horizon: int = 12, bidirectional: bool = True):
        super().__init__()
        self.forecast_horizon = forecast_horizon
        self.bidirectional = bidirectional
        directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.attn = TemporalAttention(hidden_size * directions)

        self.head = nn.Sequential(
            nn.Linear(hidden_size * directions, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, forecast_horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)            # (B, T, H*dir)
        ctx = self.attn(out)              # (B, H*dir)
        return self.head(ctx)
