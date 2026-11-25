"""Fast, vectorised 48-hour window batches (CPU friendly).

All patient-hours are kept in one contiguous float32 array (~0.7 GB for CinC 2019).
A batch of windows is gathered with index arithmetic instead of a Python loop:
for a sample at global row r of a patient whose rows start at s, the window rows are
r-L+1 .. r; rows before s belong to another patient and are zeroed (padding).
Only the past and present hours are ever used.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

META = ["patient_id", "hospital", "split", "hour", "SepsisLabel",
        "target", "pre_onset", "hours_to_onset"]


class WindowStore:
    def __init__(self, parquet: str | Path, hospitals=None, splits=None, drop_features=()):
        # Filter while reading, so a client process only ever loads its own hospital's
        # rows (lower memory, and closer to a real deployment).
        filters = []
        if hospitals is not None:
            filters.append(("hospital", "in", list(hospitals)))
        if splits is not None:
            filters.append(("split", "in", [splits] if isinstance(splits, str) else list(splits)))
        df = pd.read_parquet(parquet, filters=filters or None).drop(columns=list(drop_features))
        df = df.sort_values(["patient_id", "hour"]).reset_index(drop=True)
        self.feature_cols = [c for c in df.columns if c not in META]
        self.X = torch.from_numpy(df[self.feature_cols].to_numpy(np.float32, copy=True))
        self.meta = df[META].copy()
        start = df.groupby("patient_id", sort=False).cumcount().to_numpy()
        self.start = torch.from_numpy(np.arange(len(df)) - start)  # first row of each row's patient
        self.y = torch.from_numpy(df["target"].to_numpy(np.float32, copy=True))

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    def rows(self, mask: np.ndarray | pd.Series) -> np.ndarray:
        return np.flatnonzero(np.asarray(mask))

    def batch(self, rows: np.ndarray, window: int = 48):
        r = torch.as_tensor(rows, dtype=torch.long)
        offs = torch.arange(window - 1, -1, -1)                  # L-1 .. 0
        idx = r[:, None] - offs[None, :]                         # (B, L)
        valid = idx >= self.start[r][:, None]
        x = self.X[idx.clamp(min=0)] * valid[..., None]
        return x, valid, self.y[r]
