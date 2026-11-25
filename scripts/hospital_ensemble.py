"""Hospital-level J1 ensemble (FedAvg BiLSTM + federated XGBoost), 3 seeds, untuned vs tuned XGBoost.

Score = mean of the two probabilities per patient-hour. Test split, first 72 h.
Writes results/hospital_ensemble_3seeds.csv (per seed) and prints mean ± SD.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.metrics import restrict_hours  # noqa: E402
from src.eval.patient_burden import burden  # noqa: E402

KEY = ["patient_id", "hour"]
E = ROOT / "experiments"


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(E / name / "scores_cal_test.parquet").sort_values(KEY).reset_index(drop=True)


def main() -> None:
    rows = []
    for s, suf in [(0, ""), (1, "_s1"), (2, "_s2")]:
        a = load(f"fedavg{suf}")
        for xgb_name, label in [(f"fedxgb{suf}", "BiLSTM+XGB"), (f"fedxgb_t{suf}", "BiLSTM+XGB tuned")]:
            b = load(xgb_name)
            assert (a[KEY].to_numpy() == b[KEY].to_numpy()).all()
            sc = a.assign(score=(a["score"].to_numpy() + b["score"].to_numpy()) / 2)
            bu = burden(sc).set_index(["hospital", "sensitivity_target"])["nonseptic_alarmed"]
            for h in ("A", "B"):
                q = sc[(sc.hospital == h) & (sc.split == "test")]
                q = q[restrict_hours(q, 72)]
                rows.append({"model": label, "seed": s, "hospital": h,
                             "auroc": roc_auc_score(q.target, q.score),
                             "auprc": average_precision_score(q.target, q.score),
                             "nonseptic_alarmed_80": bu[(h, 0.8)], "nonseptic_alarmed_90": bu[(h, 0.9)]})
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "results" / "hospital_ensemble_3seeds.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.groupby(["model", "hospital"]).agg(["mean", "std"]).drop(columns="seed").round(4).to_string())


if __name__ == "__main__":
    main()
