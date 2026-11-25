"""PyTorch dataset of sliding windows built on the fly.

Materialising every 48-hour window would need ~25 GB, so each patient is stored once
as an array and windows are cut when requested. A sample at hour t uses hours
max(0, t-L+1)..t only (strictly the past and present), left-padded with zeros, plus a
padding mask so the model can tell real hours from padding.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SepsisWindows(Dataset):
    def __init__(self, parquet: str | Path, hospitals=None, split=None, window: int = 48,
                 label: str = "target", only_pre_onset: bool = False):
        cols = None  # read all; file is per-hospital normalised already
        df = pd.read_parquet(parquet, columns=cols)
        if hospitals is not None:
            df = df[df["hospital"].isin(list(hospitals))]
        if split is not None:
            splits = [split] if isinstance(split, str) else list(split)
            df = df[df["split"].isin(splits)]
        meta_cols = ["patient_id", "hospital", "split", "hour", "SepsisLabel",
                     "target", "pre_onset", "hours_to_onset"]
        self.feature_cols = [c for c in df.columns if c not in meta_cols]
        self.window = window
        self.label = label

        self.X, self.Y, self.index, self.meta = [], [], [], []
        for p_idx, (pid, g) in enumerate(df.groupby("patient_id", sort=True)):
            self.X.append(torch.from_numpy(g[self.feature_cols].to_numpy(np.float32, copy=True)))
            self.Y.append(torch.from_numpy(g[label].to_numpy(np.float32, copy=True)))
            keep = g["pre_onset"].to_numpy().astype(bool) if only_pre_onset else np.ones(len(g), bool)
            self.index += [(p_idx, t) for t in np.flatnonzero(keep)]
            # One meta row per sample, in the same order as self.index.
            self.meta.append(g[["patient_id", "hospital", "hour", "pre_onset",
                                "hours_to_onset", "SepsisLabel"]].iloc[np.flatnonzero(keep)])
        self.meta = pd.concat(self.meta, ignore_index=True) if self.meta else pd.DataFrame()

    @property
    def n_features(self) -> int:
        return len(self.feature_cols)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i):
        p, t = self.index[i]
        x = self.X[p][max(0, t - self.window + 1): t + 1]
        pad = self.window - len(x)
        valid = torch.ones(self.window, dtype=torch.bool)
        if pad:
            x = torch.cat([x.new_zeros(pad, x.shape[1]), x])
            valid[:pad] = False
        return x, valid, self.Y[p][t]
