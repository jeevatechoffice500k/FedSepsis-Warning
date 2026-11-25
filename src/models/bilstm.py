"""BiLSTM early-warning model over a 48-hour window ending at the prediction hour.

dp=True swaps torch's fused LSTM for Opacus' DPLSTM (same maths, built from linear
layers) so per-sample gradients can be computed for differentially private training.
All clients and the server must use the same setting, since parameter names differ.
"""
import torch
from torch import nn


class BiLSTM(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 1,
                 dropout: float = 0.2, dp: bool = False):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_features + 1, hidden), nn.ReLU(), nn.Dropout(dropout))
        if dp:
            from opacus.layers import DPLSTM
            lstm_cls = DPLSTM
        else:
            lstm_cls = nn.LSTM
        self.lstm = lstm_cls(hidden, hidden, num_layers=layers, batch_first=True,
                             bidirectional=True, dropout=dropout if layers > 1 else 0)
        self.head = nn.Sequential(nn.Linear(4 * hidden, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x, valid):
        v = valid.unsqueeze(-1).float()
        h, _ = self.lstm(self.inp(torch.cat([x, v], -1)))     # padding flagged as input
        last = h[:, -1]                                         # the prediction hour
        mean = (h * v).sum(1) / v.sum(1).clamp(min=1)           # average over real hours
        return self.head(torch.cat([last, mean], -1)).squeeze(-1)
