"""Sites = hospital x ICU unit, used to simulate more than two federation members.

CinC 2019 records the unit as MICU, SICU or missing; missing is kept as its own site
("unknown"), since those patients also differ from the others. Six sites in total.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PATIENTS = ROOT / "data" / "processed" / "cinc2019" / "patients.csv"
SITES = ["A-MICU", "A-SICU", "A-unknown", "B-MICU", "B-SICU", "B-unknown"]


def patient_sites(path: Path = PATIENTS) -> pd.Series:
    """patient_id -> site name."""
    p = pd.read_csv(path, usecols=["patient_id", "hospital", "unit"])
    return pd.Series((p["hospital"] + "-" + p["unit"]).to_numpy(), index=p["patient_id"], name="site")
