"""Causal trend features (shared by the GBM reference and the BiLSTM --trend option)."""
import numpy as np

from src.data.fast_windows import WindowStore

KEY = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "Lactate", "WBC", "Creatinine",
       "Platelets", "Bilirubin_total", "BUN", "pH", "HCO3", "Glucose"]


def trend_features(store: WindowStore) -> np.ndarray:
    """Causal rolling means (6 h, 24 h) and 6 h change, computed with cumulative sums."""
    X, start = store.X.numpy(), store.start.numpy()
    n = len(X)
    i = np.arange(n)
    out = []
    for name in KEY:
        x = X[:, store.feature_cols.index(name)].astype(np.float64)
        cs = np.concatenate([[0.0], np.cumsum(x)])
        for w in (6, 24):
            lo = np.maximum(i - w + 1, start)
            out.append(((cs[i + 1] - cs[lo]) / (i + 1 - lo)).astype(np.float32))
        prev = np.maximum(i - 6, start)
        out.append((x - x[prev]).astype(np.float32))
    return np.stack(out, 1)


def add_trend_features(store: WindowStore) -> None:
    """Append the trend columns to store.X in place (normalised to unit scale)."""
    import torch
    T = trend_features(store)
    tr = (store.meta["split"] == "train").to_numpy()      # scale fitted on train hours only
    mu, sd = T[tr].mean(0), T[tr].std(0) + 1e-6
    store.X = torch.cat([store.X, torch.from_numpy((T - mu) / sd)], 1)
    store.feature_cols = store.feature_cols + [f"{k}_{s}" for k in KEY for s in ("mean6", "mean24", "diff6")]
