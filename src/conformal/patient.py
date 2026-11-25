"""Patient-level conformal alert thresholds with a sensitivity guarantee.

Guarantee. Each septic patient gets one score: the highest model score over the hours
before onset that count as early warning (up to `max_lead_h` hours before onset). With n
calibration septic patients and k = floor(alpha * (n + 1)), the threshold t is the k-th
smallest calibration score. If a new septic patient is exchangeable with the calibration
patients, P(new patient gets an alert before onset) = P(score >= t) >= 1 - alpha.
The unit is the patient, so correlated hours inside one stay do not break exchangeability.

Federated version. Each hospital sends only a histogram of its septic patients' scores on
fixed bins (no scores, no patients). The server adds the histograms and takes the lower
edge of the bin that holds the k-th smallest score. That edge is <= the exact threshold,
so it alarms at least as often and the guarantee still holds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.metrics import restrict_hours

BINS = np.linspace(0.0, 1.0, 2001)   # scores are sigmoid outputs in [0, 1]


def conformal_rank(n: int, alpha: float) -> int:
    """Rank k of the calibration score used as threshold; 0 means 'alert on everyone'."""
    return int(np.floor(alpha * (n + 1)))


def exact_threshold(cal_scores: np.ndarray, alpha: float) -> float:
    k = conformal_rank(len(cal_scores), alpha)
    return -np.inf if k < 1 else float(np.sort(cal_scores)[k - 1])


def client_histogram(cal_scores: np.ndarray) -> np.ndarray:
    """What one hospital sends to the server."""
    return np.histogram(np.clip(cal_scores, 0.0, 1.0), BINS)[0]


def federated_threshold(histograms: list[np.ndarray], alpha: float) -> float:
    """Server side: sum the hospitals' histograms and take a conservative quantile."""
    h = np.sum(histograms, axis=0)
    k = conformal_rank(int(h.sum()), alpha)
    if k < 1:
        return -np.inf
    j = int(np.searchsorted(np.cumsum(h), k))   # first bin whose cumulative count reaches k
    return float(BINS[j])


class HospitalScores:
    """One model's scores at one hospital, arranged for fast repeated evaluation.

    Hours and patients follow the main evaluation: pre-onset hours in the first
    `max_hour` hours of the stay, septic patients with onset inside that window.
    """

    def __init__(self, scores: pd.DataFrame, hospital: str, max_hour: int = 72,
                 max_lead_h: float = 48.0, col: str = "hospital", smooth: str = "raw",
                 suppress_h: int = 6):
        """smooth: alert score per hour. 'raw' = model score; 'min2' = min of this and the
        previous hour (alert needs 2 consecutive high hours); 'min3' = 3 consecutive hours.
        The conformal guarantee holds for any such score, because the threshold is
        calibrated on the same score.
        suppress_h: an alarm *episode* starts at an above-threshold hour with no
        above-threshold hour in the previous suppress_h hours (repeat alerts silenced)."""
        m = scores[(scores[col] == hospital)]    # col="site" groups by hospital x unit
        m = m[restrict_hours(m, max_hour)].sort_values(["patient_id", "hour"])
        self.patients = np.array(sorted(m["patient_id"].unique()))
        pidx = pd.Index(self.patients)
        self.hour_patient = pidx.get_indexer(m["patient_id"])
        sc = m["score"]
        g = sc.groupby(m["patient_id"].to_numpy())
        if smooth == "min2":
            sc = np.minimum(sc, g.shift(1).fillna(0.0))
        elif smooth == "min3":
            sc = np.minimum(np.minimum(sc, g.shift(1).fillna(0.0)), g.shift(2).fillna(0.0))
        elif smooth != "raw":
            raise ValueError(smooth)
        self.hour_score = np.asarray(sc, float)
        self.pos = m.groupby("patient_id").cumcount().to_numpy()   # hour index inside the stay
        self.suppress_h = suppress_h
        self.n_hours = np.bincount(self.hour_patient, minlength=len(self.patients))
        self.max_score = np.full(len(self.patients), -np.inf)
        np.maximum.at(self.max_score, self.hour_patient, self.hour_score)
        sep_rows = m["hours_to_onset"].notna().to_numpy()
        self.septic = np.zeros(len(self.patients), bool)
        self.septic[self.hour_patient[sep_rows]] = True
        self.nonseptic = ~self.septic
        early = sep_rows & (m["hours_to_onset"].to_numpy() <= max_lead_h)
        self.warn_score = np.full(len(self.patients), np.nan)   # septic patients only
        ws = np.full(len(self.patients), -np.inf)
        np.maximum.at(ws, self.hour_patient[early], self.hour_score[early])
        has = np.isfinite(ws)
        self.warn_score[has] = ws[has]
        self.septic &= has          # septic with at least one early-warning hour

    def split(self, rng: np.random.Generator, cal_frac: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        """Random patient-level cal/test masks."""
        cal = rng.random(len(self.patients)) < cal_frac
        return cal, ~cal

    def septic_scores(self, mask: np.ndarray) -> np.ndarray:
        return self.warn_score[mask & self.septic]

    def evaluate(self, t: float, mask: np.ndarray) -> dict:
        """Coverage (= septic patients alerted in time) and alarm burden on `mask` patients."""
        sep = mask & self.septic
        hour_in = mask[self.hour_patient]
        above = self.hour_score >= t
        alarms = np.count_nonzero(hour_in & above)
        # episodes: above now, and none of the previous suppress_h hours of the same stay
        cs = np.concatenate([[0], np.cumsum(above)])
        i = np.arange(len(above))
        start = i - np.minimum(self.pos, self.suppress_h)
        recent = cs[i] - cs[start]
        episodes = np.count_nonzero(hour_in & above & (recent == 0))
        days = self.n_hours[mask].sum() / 24
        return {
            "coverage": float(np.mean(self.warn_score[sep] >= t)),
            "alarms_per_patient_day": alarms / days,
            "episodes_per_patient_day": episodes / days,
            "nonseptic_alarmed": float(np.mean(self.max_score[mask & self.nonseptic] >= t)),
            "n_septic_test": int(sep.sum()),
        }
