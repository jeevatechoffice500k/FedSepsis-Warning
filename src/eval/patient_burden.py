"""Patient-level alarm burden at a fixed patient-level sensitivity (model comparison).

For each hospital, the threshold is set so that a given share of septic patients get an
alert in the 48 h before onset (first 72 h of stay, same rules as the conformal study).
At that threshold we report how many non-septic patients get at least one alert and the
alarm episodes per patient-day. The threshold is in-sample (an oracle), so this is only
for comparing models' separation at the patient level, not a deployable threshold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.conformal.patient import HospitalScores


def burden(scores: pd.DataFrame, col: str = "hospital", sens=(0.8, 0.9),
           smooth: str = "min2") -> pd.DataFrame:
    rows = []
    for g in sorted(scores[col].unique()):
        H = HospitalScores(scores, g, col=col, smooth=smooth)
        allp = np.ones(len(H.patients), bool)
        ws = H.warn_score[H.septic]
        for s in sens:
            t = float(np.quantile(ws, 1 - s, method="lower"))
            ev = H.evaluate(t, allp)
            rows.append({col: g, "sensitivity_target": s, "n_septic": int(H.septic.sum()),
                         "n_nonseptic": int(H.nonseptic.sum()),
                         "sensitivity": ev["coverage"],
                         "nonseptic_alarmed": ev["nonseptic_alarmed"],
                         "episodes_per_patient_day": ev["episodes_per_patient_day"]})
    return pd.DataFrame(rows)


def burden_score(scores: pd.DataFrame, col: str = "hospital", sens: float = 0.8) -> float:
    """Single number for model selection: mean non-septic alarmed share (lower is better)."""
    b = burden(scores, col, sens=(sens,))
    return float(b["nonseptic_alarmed"].mean())
