"""
models.py — Five forecasting architectures for RUL prediction, edge-graded.

We deliberately compare models across the "edge friendliness" spectrum:

    MLP/Linear   -> tiniest, no temporal memory, the baseline to beat
    1D-CNN/TCN   -> small + fast, great edge fit (no recurrence)
    GRU          -> light RNN, the usual edge RNN choice
    LSTM         -> heavier RNN, more gates
    Transformer  -> heaviest, attention; shown to illustrate edge cost

Each model takes input (batch, seq_len, n_features) and outputs (batch,) RUL.
Keep them small on purpose — this is an edge study, not a Kaggle leaderboard.
"""

import torch
import torch.nn as nn


class MLPBaseline(nn.Module):
    """Flatten the window and regress. No temporal structure — the honest baseline.
    Often shockingly competitive, which is itself the lesson."""
    def __init__(self, seq_len, n_features, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class CNN1D(nn.Module):
    """Temporal Convolutional style: 1D convs over time. No recurrence => fast,
    parallel, and quantization-friendly. Strong default for microcontrollers."""
    def __init__(self, seq_len, n_features, channels=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # global pool over time
        )
        self.head = nn.Linear(channels, 1)

    def forward(self, x):
        x = x.transpose(1, 2)          # (B, F, T) for Conv1d
        x = self.net(x).squeeze(-1)    # (B, C)
        return self.head(x).squeeze(-1)


class GRUNet(nn.Module):
    """Gated Recurrent Unit. Fewer gates than LSTM => fewer params, the standard
    light recurrent choice for edge time-series."""
    def __init__(self, n_features, hidden=32, layers=1):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)   # last timestep


class LSTMNet(nn.Module):
    """Long Short-Term Memory. Three gates + cell state => more capacity, more
    params and compute than GRU. The classic RNN for sequences."""
    def __init__(self, n_features, hidden=32, layers=1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class TransformerNet(nn.Module):
    """Encoder-only Transformer. Self-attention sees all timesteps at once.
    Most accurate ceiling, but heaviest — included to show why attention is
    hard to fit on a microcontroller."""
    def __init__(self, n_features, d_model=64, nhead=4, layers=2, seq_len=30):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            batch_first=True, dropout=0.1,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.proj(x) + self.pos
        x = self.encoder(x)
        return self.head(x.mean(dim=1)).squeeze(-1)   # mean-pool over time


def build_model(name, seq_len, n_features):
    name = name.lower()
    if name == "mlp":
        return MLPBaseline(seq_len, n_features)
    if name == "cnn":
        return CNN1D(seq_len, n_features)
    if name == "gru":
        return GRUNet(n_features)
    if name == "lstm":
        return LSTMNet(n_features)
    if name == "transformer":
        return TransformerNet(n_features, seq_len=seq_len)
    raise ValueError(f"unknown model: {name}")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


MODEL_NAMES = ["mlp", "cnn", "gru", "lstm", "transformer"]
