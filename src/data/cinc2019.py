"""PhysioNet/CinC 2019 loading, label timing and causal cleaning.

Label timing (from the challenge definition):
  * t_sepsis is the Sepsis-3 onset hour.
  * SepsisLabel = 1 from (t_sepsis - 6) onward, so t_sepsis = first labelled hour + 6.
  * Records of septic patients end at most 3 h after onset (checked on the data:
    median 3 h), so record length itself must never be used as a feature, and any
    "hours remaining" signal leaks the label.

Leakage rules followed here:
  * Imputation is causal: forward fill within a patient only, never backward fill.
  * Outlier clipping uses fixed physiological ranges, not ranges learned from the data.
  * Normalisation statistics are computed elsewhere, from training patients only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LABEL_SHIFT_H = 6  # SepsisLabel turns on 6 h before onset

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]
DYNAMIC = VITALS + LABS                       # 34 time-varying variables
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
TIME = "ICULOS"
LABEL = "SepsisLabel"

# Fixed plausible ranges (set a priori, not from the data) used to clip entry errors.
CLIP = {
    "HR": (20, 250), "O2Sat": (50, 100), "Temp": (25, 45), "SBP": (40, 300),
    "MAP": (20, 250), "DBP": (10, 200), "Resp": (2, 80), "EtCO2": (5, 100),
    "BaseExcess": (-40, 40), "HCO3": (2, 60), "FiO2": (0.21, 1.0), "pH": (6.5, 8.0),
    "PaCO2": (5, 150), "SaO2": (20, 100), "AST": (1, 15000), "BUN": (1, 300),
    "Alkalinephos": (5, 3000), "Calcium": (2, 20), "Chloride": (60, 150),
    "Creatinine": (0.1, 25), "Bilirubin_direct": (0, 40), "Glucose": (10, 1500),
    "Lactate": (0.1, 30), "Magnesium": (0.3, 10), "Phosphate": (0.3, 20),
    "Potassium": (1, 12), "Bilirubin_total": (0.1, 60), "TroponinI": (0, 500),
    "Hct": (5, 75), "Hgb": (2, 25), "PTT": (10, 250), "WBC": (0.1, 200),
    "Fibrinogen": (20, 1500), "Platelets": (1, 2000),
}

HOSPITALS = {"training_setA": "A", "training_setB": "B"}


def load_raw(raw_dir: str | Path) -> pd.DataFrame:
    """Read every patient .psv file into one long table (one row per patient-hour)."""
    raw_dir = Path(raw_dir)
    frames = []
    for set_name, hosp in HOSPITALS.items():
        files = sorted((raw_dir / set_name).glob("p*.psv"))
        if not files:
            raise FileNotFoundError(f"No .psv files in {raw_dir / set_name}")
        for f in files:
            df = pd.read_csv(f, sep="|")
            df.insert(0, "hour", np.arange(len(df), dtype=np.int32))
            df.insert(0, "hospital", hosp)
            df.insert(0, "patient_id", f.stem)
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["Gender"] = out["Gender"].astype("float32")
    return out


def patient_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patient: hospital, length, sepsis flag and onset hour."""
    g = df.groupby("patient_id", sort=True)
    first_pos = df[df[LABEL] == 1].groupby("patient_id")["hour"].min()
    pt = pd.DataFrame({
        "hospital": g["hospital"].first(),
        "n_hours": g.size(),
        "age": g["Age"].first(),
        "gender": g["Gender"].first(),
        "unit": np.select(
            [g["Unit1"].max() == 1, g["Unit2"].max() == 1], ["MICU", "SICU"], "unknown"),
    })
    pt["sepsis"] = pt.index.isin(first_pos.index)
    pt["first_label_hour"] = first_pos.reindex(pt.index)
    # Onset hour; can exceed the record for patients who were labelled from hour 0.
    pt["onset_hour"] = pt["first_label_hour"] + LABEL_SHIFT_H
    pt["septic_on_arrival"] = pt["sepsis"] & (pt["first_label_hour"] == 0)
    return pt


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Causal cleaning: clip, add masks and time-since-measured, forward fill per patient."""
    df = df.sort_values(["patient_id", "hour"]).reset_index(drop=True)
    for col, (lo, hi) in CLIP.items():
        df[col] = df[col].clip(lo, hi)

    measured = df[DYNAMIC].notna()
    masks = measured.astype("float32").add_suffix("_m")

    # Hours since the variable was last measured (capped; large value if never).
    hour = df["hour"].to_numpy()
    last_seen = measured.mul(hour, axis=0).where(measured)
    last_seen["patient_id"] = df["patient_id"]
    last_seen = last_seen.groupby("patient_id")[DYNAMIC].ffill()
    delta = (hour[:, None] - last_seen.to_numpy()).astype("float32")
    delta = np.where(np.isnan(delta), 48.0, np.minimum(delta, 48.0))
    deltas = pd.DataFrame(delta, columns=[f"{c}_dt" for c in DYNAMIC], index=df.index)

    filled = df.groupby("patient_id")[DYNAMIC + STATIC].ffill()  # past values only
    out = pd.concat(
        [df[["patient_id", "hospital", "hour", TIME, LABEL]], filled, masks, deltas], axis=1)
    out["Unit_unknown"] = (out["Unit1"].isna() & out["Unit2"].isna()).astype("float32")
    out[["Unit1", "Unit2"]] = out[["Unit1", "Unit2"]].fillna(0)
    return out


FEATURES = (
    DYNAMIC
    + [f"{c}_m" for c in DYNAMIC]
    + [f"{c}_dt" for c in DYNAMIC]
    + STATIC + ["Unit_unknown", TIME]
)
# Columns that get z-scored (masks and binary flags are left as 0/1).
NORMALISE = DYNAMIC + [f"{c}_dt" for c in DYNAMIC] + ["Age", "HospAdmTime", TIME]
