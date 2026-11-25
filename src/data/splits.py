"""Leakage-safe patient-level splits and per-hospital normalisation.

* Every split is by patient: no patient's hours appear in two splits.
* Each hospital (federated client) is split on its own into train / calibration / test,
  stratified by sepsis so each split keeps the same sepsis rate.
* The calibration split is reserved for conformal calibration and threshold setting and
  is never used for training or early stopping (use a slice of train for that).
* Normalisation statistics come from that hospital's training patients only, which is
  also what a real federated client could compute locally.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def make_splits(pt: pd.DataFrame, fractions=(0.6, 0.2, 0.2), seed: int = 2019) -> pd.Series:
    """Return a Series patient_id -> 'train' | 'cal' | 'test'."""
    f_train, f_cal, f_test = fractions
    assert abs(f_train + f_cal + f_test - 1) < 1e-9
    parts = []
    for hosp, grp in pt.groupby("hospital"):
        ids, y = grp.index.to_numpy(), grp["sepsis"].to_numpy()
        tr, rest, _, y_rest = train_test_split(
            ids, y, train_size=f_train, stratify=y, random_state=seed)
        cal, te = train_test_split(
            rest, train_size=f_cal / (f_cal + f_test), stratify=y_rest, random_state=seed)
        parts += [pd.Series("train", index=tr), pd.Series("cal", index=cal),
                  pd.Series("test", index=te)]
    split = pd.concat(parts).rename("split")
    assert split.index.is_unique
    return split.reindex(pt.index)


def fit_normaliser(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mean and std per column, computed from the rows given (training rows only)."""
    stats = pd.DataFrame({"mean": df[cols].mean(), "std": df[cols].std()})
    stats["std"] = stats["std"].replace(0, 1).fillna(1)
    stats["mean"] = stats["mean"].fillna(0)
    return stats


def apply_normaliser(df: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols = list(stats.index)
    df[cols] = (df[cols] - stats["mean"]) / stats["std"]
    # Values never measured so far become 0 = the training mean; the mask says so.
    df[cols] = df[cols].fillna(0)
    return df


def make_targets(df: pd.DataFrame, pt: pd.DataFrame, horizon_h: int = 6) -> pd.DataFrame:
    """Early-warning target and evaluation flags per patient-hour.

    target = 1 if onset happens within the next `horizon_h` hours (onset - horizon <= t < onset)
    eval   = hour counts for early-warning metrics: before onset, or any hour of a non-septic stay.
    Hours at or after onset are kept in the data (the challenge label covers them) but should
    be excluded when measuring early warning, since the patient is already septic.
    """
    onset = df["patient_id"].map(pt["onset_hour"])
    t = df["hour"]
    out = pd.DataFrame(index=df.index)
    out["target"] = ((onset.notna()) & (t >= onset - horizon_h) & (t < onset)).astype("int8")
    out["pre_onset"] = (onset.isna() | (t < onset)).astype("int8")
    out["hours_to_onset"] = (onset - t).astype("float32")
    return out
