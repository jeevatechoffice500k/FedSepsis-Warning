"""Average two models' scores per patient-hour (BiLSTM + federated XGBoost ensemble).

Usage: python scripts/make_ensemble.py --a loso_s1_ --b loso_xgb_s1_ --out loso_ens_s1_
Reads experiments/<a><site>/scores_cal_test.parquet and experiments/<b><site>/..., writes
experiments/<out><site>/scores_cal_test.parquet with score = mean of the two probabilities.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.sites import SITES  # noqa: E402

KEY = ["patient_id", "hour"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sites", nargs="+", default=SITES)
    args = ap.parse_args()
    for s in args.sites:
        a = pd.read_parquet(ROOT / "experiments" / f"{args.a}{s}" / "scores_cal_test.parquet").sort_values(KEY).reset_index(drop=True)
        b = pd.read_parquet(ROOT / "experiments" / f"{args.b}{s}" / "scores_cal_test.parquet").sort_values(KEY).reset_index(drop=True)
        assert (a[KEY].to_numpy() == b[KEY].to_numpy()).all(), s
        o = ROOT / "experiments" / f"{args.out}{s}"
        o.mkdir(parents=True, exist_ok=True)
        a.assign(score=(a["score"].to_numpy() + b["score"].to_numpy()) / 2).to_parquet(o / "scores_cal_test.parquet", index=False)
    print(f"wrote {args.out}<site> for {len(args.sites)} sites")


if __name__ == "__main__":
    main()
