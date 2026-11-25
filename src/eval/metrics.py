"""Early-warning metrics under a fixed alert-rate protocol.

All metrics use pre-onset hours only (hours before onset, plus every hour of non-septic
stays), because once a patient is septic a warning is no longer early.

Fixed alert rate: the score threshold is chosen on the calibration split so that a set
fraction of pre-onset hours raise an alarm; the same threshold is then applied to test.
This makes methods comparable at equal alarm burden.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def threshold_for_alert_rate(scores: np.ndarray, rate: float) -> float:
    return float(np.quantile(scores, 1 - rate))


def restrict_hours(meta: pd.DataFrame, max_hour: int | None) -> pd.Series:
    """Rows inside the evaluation window: pre-onset hours with stay hour < max_hour.

    CinC 2019 artifact: stays longer than ~72 h are ~80% septic, so stay length is a
    shortcut. With max_hour set, only the first max_hour hours are evaluated, and septic
    patients whose onset falls at or after max_hour are excluded entirely (their target
    window lies outside the evaluation window). None keeps the full stay.
    """
    keep = meta["pre_onset"] == 1
    if max_hour is not None:
        onset = meta["hour"] + meta["hours_to_onset"]
        keep &= (meta["hour"] < max_hour) & (onset.isna() | (onset < max_hour))
    return keep


def evaluate(meta: pd.DataFrame, scores: np.ndarray, threshold: float,
             max_lead_h: float = 48.0, max_hour: int | None = None) -> dict:
    """meta: rows aligned with scores, columns patient_id, hour, target, hours_to_onset, pre_onset."""
    m = meta.assign(score=scores, alarm=scores >= threshold)
    m = m[restrict_hours(m, max_hour)]
    y = m["target"].to_numpy()
    out = {
        "auroc": roc_auc_score(y, m["score"]),
        "auprc": average_precision_score(y, m["score"]),
        "prevalence": float(y.mean()),
        "hour_alarm_rate": float(m["alarm"].mean()),
        "hour_ppv": float(y[m["alarm"].to_numpy()].mean()) if m["alarm"].any() else 0.0,
        "hour_sensitivity": float(m.loc[y == 1, "alarm"].mean()),
    }
    # Patient level.
    septic = m["hours_to_onset"].notna()
    out["alarms_per_patient_day"] = float(m["alarm"].sum() / (len(m) / 24))
    s = m[septic & (m["hours_to_onset"] <= max_lead_h)]
    first = s[s["alarm"]].groupby("patient_id")["hours_to_onset"].max()   # earliest alarm
    n_septic = s["patient_id"].nunique()
    out["septic_patients"] = int(n_septic)
    out["patient_sensitivity"] = float(len(first) / n_septic) if n_septic else float("nan")
    out["median_lead_h"] = float(first.median()) if len(first) else float("nan")
    ns = m[~septic]
    out["nonseptic_patients_alarmed"] = float(ns.groupby("patient_id")["alarm"].any().mean())
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def alarm_rate_by_stay_hour(meta: pd.DataFrame, scores: np.ndarray, threshold: float) -> pd.DataFrame:
    """Shortcut check: alarm rate and sepsis share per stay-hour bucket (pre-onset hours)."""
    m = meta.assign(alarm=scores >= threshold)
    m = m[m["pre_onset"] == 1]
    bucket = pd.cut(m["hour"], [-1, 23, 47, 71, 119, 199, 400],
                    labels=["0-23", "24-47", "48-71", "72-119", "120-199", "200+"])
    return (m.assign(bucket=bucket, septic_pt=m["hours_to_onset"].notna())
              .groupby("bucket", observed=True)
              .agg(hours=("alarm", "size"), alarm_rate=("alarm", "mean"),
                   septic_patient_share=("septic_pt", "mean"), target_rate=("target", "mean"))
              .round(4))
