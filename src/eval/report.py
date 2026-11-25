"""Score a trained model on every hospital's cal/test hours and write the standard report.

Shared by centralized, local-only and federated runs so all are evaluated identically:
threshold per hospital from its calibration scores (label-free) at a fixed alert rate,
metrics on its test split, for each evaluation window (first N hours / full stay).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.eval.metrics import (alarm_rate_by_stay_hour, evaluate, restrict_hours,
                              threshold_for_alert_rate)


@torch.no_grad()
def predict(model, store, rows, bs=4096):
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(rows), bs):
        x, v, _ = store.batch(rows[i:i + bs])
        out.append(torch.sigmoid(model(x.to(dev), v.to(dev))).cpu())
    return torch.cat(out).numpy() if out else np.array([])


def report(model, store, out_dir: Path, name: str, trained_on: str,
           alert_rates=(0.02, 0.05, 0.10), eval_hours=(72, 0)) -> pd.DataFrame:
    meta = store.meta
    ev_rows = store.rows(meta["split"].isin(["cal", "test"]))
    t = time.time()
    scores = predict(model, store, ev_rows)
    print(f"scored {len(ev_rows):,} cal/test hours in {(time.time() - t) / 60:.1f} min", flush=True)
    ev = meta.iloc[ev_rows].reset_index(drop=True).assign(score=scores)
    ev.to_parquet(out_dir / "scores_cal_test.parquet", index=False)

    results, by_hour = [], []
    for hosp in sorted(meta["hospital"].unique()):
        cal_all = ev[(ev.hospital == hosp) & (ev.split == "cal")]
        test = ev[(ev.hospital == hosp) & (ev.split == "test")]
        for h in eval_hours:
            cal = cal_all[restrict_hours(cal_all, h or None)]
            for rate in alert_rates:
                thr = threshold_for_alert_rate(cal["score"].to_numpy(), rate)
                r = evaluate(test, test["score"].to_numpy(), thr, max_hour=h or None)
                results.append({"model": name, "trained_on": trained_on, "test_hospital": hosp,
                                "eval_window": f"first {h}h" if h else "full stay",
                                "alert_rate": rate, "threshold": thr, **r})
        thr = threshold_for_alert_rate(cal_all[restrict_hours(cal_all, None)]["score"].to_numpy(), 0.05)
        by_hour.append(alarm_rate_by_stay_hour(test, test["score"].to_numpy(), thr)
                       .reset_index().assign(test_hospital=hosp))
    res = pd.DataFrame(results)
    res.to_csv(out_dir / "results.csv", index=False)
    pd.concat(by_hour).to_csv(out_dir / "alarm_rate_by_stay_hour.csv", index=False)
    cols = ["test_hospital", "eval_window", "alert_rate", "auroc", "auprc",
            "patient_sensitivity", "median_lead_h", "alarms_per_patient_day"]
    print(res[res.alert_rate == 0.05][cols].to_string(index=False))
    return res
