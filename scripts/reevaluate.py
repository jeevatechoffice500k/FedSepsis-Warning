"""Recompute metrics for saved runs from their scores_cal_test.parquet (no retraining).

Usage:  python scripts/reevaluate.py central_withICULOS local_A_withICULOS ...
Writes experiments/<run>/results.csv in the same format as train_baseline.py.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.metrics import evaluate, restrict_hours, threshold_for_alert_rate  # noqa: E402


def main(runs, eval_hours=(72, 0), rates=(0.02, 0.05, 0.10)):
    for run in runs:
        d = ROOT / "experiments" / run
        ev = pd.read_parquet(d / "scores_cal_test.parquet")
        rows = []
        for hosp in sorted(ev.hospital.unique()):
            cal_all = ev[(ev.hospital == hosp) & (ev.split == "cal")]
            test = ev[(ev.hospital == hosp) & (ev.split == "test")]
            for h in eval_hours:
                cal = cal_all[restrict_hours(cal_all, h or None)]
                for rate in rates:
                    thr = threshold_for_alert_rate(cal["score"].to_numpy(), rate)
                    r = evaluate(test, test["score"].to_numpy(), thr, max_hour=h or None)
                    rows.append({"model": run, "test_hospital": hosp,
                                 "eval_window": f"first {h}h" if h else "full stay",
                                 "alert_rate": rate, "threshold": thr, **r})
        pd.DataFrame(rows).to_csv(d / "results.csv", index=False)
        print("re-evaluated", run)


if __name__ == "__main__":
    main(sys.argv[1:])
